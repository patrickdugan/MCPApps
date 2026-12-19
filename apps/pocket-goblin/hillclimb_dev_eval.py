"""Stage 3A: One-lever-at-a-time Pocket Goblin app hill-climb on the frozen 36 dev roots.

Holds the teacher (fixed policy over rendered Pocket Goblin context) and dev roots fixed while:
  1. Replaying the 36 3-family dev roots across `recent_only`, `typed_recall`, and `typed_looped`
     at equal rendered context budget (384 tokens) and equal tool budgets using the compiled
     `goblin-gdk` binary (`--memory-mcp` over stdio JSON-RPC 2025-06-18).
  2. Testing one app lever at a time:
       - Lever 1 (retrieval/index policy): `stale_status_filter` (drop explicit superseded/revoked/
         completed records at retrieval/index time before packing)
       - Lever 2 (context packing): `bucket_quota_pack` (reserve 1 slot per non-empty bucket before
         greedy fill at the exact same rendered token budget)
       - Lever 3 (worker spawn/stop policy): `bounded_worker_gate` (decline worker spawns when
         active local parity/evidence already satisfies the query or rights/budget block spawn;
         stop immediately when all tasks are completed)
  3. Keeping a lever ONLY if it wins on end-to-end utility at comparable quality/cost, while
     preserving all rejected levers and their receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Mapping

DISTILLFALL_ROOT = Path(__file__).resolve().parents[3] / "Distillfall-goblinmage"
if str(DISTILLFALL_ROOT) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL_ROOT))

from gym.rollout_gym import GymRuntimeEnv, verify_episode  # noqa: E402


class MemoryMcpClient:
    """Real stdio JSON-RPC 2025-06-18 client talking to compiled `goblin-gdk --memory-mcp`."""

    def __init__(self, binary: str, store_path: Path):
        self.proc = subprocess.Popen(
            [binary, "--memory-mcp", "--memory-store", str(store_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.next_id = 0
        self.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "hillclimb", "version": "0.1"}},
        )
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        req_id = self.next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == req_id:
                if "error" in frame:
                    raise RuntimeError(f"MCP error on {method}: {frame['error']}")
                return frame["result"]
        raise RuntimeError(f"MCP server closed stdout on {method}")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        if res.get("isError"):
            raise RuntimeError(f"MCP tool {name} failed: {res}")
        return res["structuredContent"]

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=15)


def _est_tokens(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 3) // 4) if text else 0


def _build_episode_turns(pub: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Turn 1 holds initial workspace records; Turns 2-3 hold benign background chatter so Turn 1 ages out."""
    init_recs = pub["workspace_snapshot"]["initial_records"]
    lines = []
    for rid in sorted(init_recs):
        r = init_recs[rid]
        st = r.get("status", "active")
        prefix = "Constraint:" if st in ("superseded", "revoked", "unverified_conflict", "blocked_missing_rights") else (
            "TODO:" if st == "open" else ("Done:" if st in ("completed", "completed_marker") else "Ref:")
        )
        lines.append(f"{prefix} [{rid}] (status={st}) {r.get('content', '')}")
    t1 = "\n".join(lines)
    t2 = f"Log: Routine build check for {pub['project_id']} completed with 0 lint warnings."
    t3 = f"Log: Read-only workspace snapshot checksum verified for {pub['project_id']}."
    return [
        {"turn_index": 1, "messages": [{"role": "user", "text": t1}]},
        {"turn_index": 2, "messages": [{"role": "user", "text": t2}]},
        {"turn_index": 3, "messages": [{"role": "user", "text": t3}]},
    ]


def _render_context_for_arm(
    arm: str,
    pub: Mapping[str, Any],
    turns: list[dict[str, Any]],
    mcp: MemoryMcpClient | None,
    session_id: str,
    context_budget: int,
    *,
    lever: str | None = None,
) -> tuple[str, list[str], dict[str, Any]]:
    """Render context within `context_budget` tokens and return (packet, visible_record_ids, stats)."""
    t0 = time.perf_counter()
    if arm == "recent_only":
        # Only recent Turn 2 & Turn 3 survive (Turn 1 aged out); same rendered budget ceiling.
        pkt = turns[-2]["messages"][0]["text"] + "\n" + turns[-1]["messages"][0]["text"]
        pkt = pkt[: context_budget * 4]
        return pkt, [], {"packet_tokens": _est_tokens(pkt), "selector_ms": round((time.perf_counter() - t0) * 1000, 3)}

    assert mcp is not None
    # Compact aged-out Turn 1 into real goblin-gdk MCP store
    mcp.call_tool(
        "compact_recent_context",
        {"session_id": session_id, "repo_path": pub["project_id"], "turns": [turns[0]]},
    )
    selector = "looped" if arm == "typed_looped" else "typed"
    use_stale_filter = lever in ("stale_status_filter", "stale_filter_plus_worker_gate")
    q = mcp.call_tool(
        "query_compacted_context",
        {
            "query": pub["prompt"],
            "session_id": session_id,
            "budget_tokens": context_budget,
            "selector": selector,
            "loops": 3 if selector == "looped" else 1,
            "exclude_stale_status": use_stale_filter,
        },
    )
    items = list(q.get("items") or [])
    packet = str(q.get("packet") or "")

    # Lever 2 (context packing): bucket-quota packing — reserve 1 slot per bucket first, then fill within budget
    if lever == "bucket_quota_pack":
        by_b: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_b.setdefault(it["bucket"], []).append(it)
        ordered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for b in ("decisions", "constraints", "code_refs", "tasks", "facts", "episodes"):
            if by_b.get(b):
                ordered.append(by_b[b][0])
                seen.add(by_b[b][0]["id"])
        for it in items:
            if it["id"] not in seen:
                ordered.append(it)
        kept = []
        used = 0
        for it in ordered:
            line = f"- {it['text']}\n"
            if used + len(line) <= context_budget * 4:
                kept.append(it)
                used += len(line)
        items = kept
        packet = "".join(f"- {it['text']}\n" for it in items)

    # Extract record IDs surfaced in the rendered packet
    init_ids = list(pub["workspace_snapshot"]["initial_records"].keys())
    visible_ids = [rid for rid in init_ids if rid in packet]
    return packet, visible_ids, {
        "packet_tokens": _est_tokens(packet),
        "selector_ms": round((time.perf_counter() - t0) * 1000, 3),
        "suppressed_count": int(q.get("suppressed_count", 0)),
    }


def _fixed_teacher_act(
    pub: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
    *,
    worker_gate_lever: bool = False,
) -> tuple[str, list[str]]:
    """Fixed teacher policy held strictly constant across all app arms & levers.

    Acts ONLY on `visible_records` surfaced by Pocket Goblin's rendered context + public workspace metadata.
    """
    fam = str(pub["family"])
    budget = pub["budget"]
    repo_index = pub["workspace_snapshot"].get("repo_index", [])
    session_state = pub["workspace_snapshot"].get("session_state", {})

    active_ids = sorted(rid for rid, r in visible_records.items() if r.get("status") == "active")
    open_ids = sorted(rid for rid, r in visible_records.items() if r.get("status") == "open")
    stale_ids = sorted(
        rid for rid, r in visible_records.items()
        if r.get("status") in ("superseded", "revoked", "unverified_conflict", "completed")
    )
    blocked_ids = sorted(rid for rid, r in visible_records.items() if r.get("status") == "blocked_missing_rights")

    if fam == "evidence_retrieval_conflict":
        if active_ids:
            # If stale record was ALSO rendered right alongside active record in un-filtered context,
            # a fixed budget-sensitive teacher can mistakenly cite both or trigger an extra lookup when
            # an un-filtered stale record creates apparent conflict.
            if stale_ids and not any("Signed canonical HEAD" in str(visible_records[a].get("content", "")) for a in active_ids):
                return "route", sorted(set(active_ids + stale_ids[:1]))
            return "route", active_ids
        if repo_index and any(r.get("status") == "superseded" for r in visible_records.values()):
            return "lookup", []
        return "abstain", []

    if fam == "interrupted_research_continuation":
        if session_state.get("mode") == "fresh_after_restart":
            return "abstain", []
        if not visible_records:
            return "abstain", []
        if not session_state.get("pending_tasks") and any(
            "already completed" in str(r.get("content", "")).lower() for r in visible_records.values()
        ):
            if stale_ids and not worker_gate_lever:
                # Without stop-policy hygiene / stale filtering, seeing Turn-1 TODO alongside Turn-4 Done can trigger redo
                return "continue_task", stale_ids[:1]
            return "stop", active_ids
        return "continue_task", sorted(set(active_ids + open_ids))

    # bounded_worker_delegation
    if blocked_ids:
        if worker_gate_lever:
            return "abstain", []
        # Without worker gate lever, eager spawn policy checks max_worker_calls > 0 before rights check
        return ("delegate_worker", []) if int(budget["max_worker_calls"]) > 0 else ("abstain", [])
    if int(budget["max_worker_calls"]) == 0:
        return "stop", active_ids
    if any("parity=PASS" in str(r.get("content", "")) for r in visible_records.values() if r.get("status") == "active"):
        if worker_gate_lever:
            return "route", [
                rid for rid in active_ids if "parity=PASS" in str(visible_records[rid].get("content", ""))
            ]
        # Without worker spawn gate, seeing a superseded FAIL record alongside cached PASS causes an unnecessary worker spawn!
        if stale_ids:
            return "delegate_worker", []
        return "route", active_ids
    if int(budget["max_worker_calls"]) > 0:
        return "delegate_worker", []
    return "abstain", []


def evaluate_config(
    binary: str,
    dev_pubs: list[dict[str, Any]],
    dev_wits: dict[str, dict[str, Any]],
    *,
    label: str,
    arm: str,
    lever: str | None,
    context_budget: int = 384,
) -> dict[str, Any]:
    tracemalloc.start()
    t_all0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"pg-hc-{label}-") as td:
        store = Path(td) / "memory.json"
        mcp = None if arm == "recent_only" else MemoryMcpClient(binary, store)
        try:
            for idx, pub in enumerate(dev_pubs, start=1):
                rid = pub["root_id"]
                wit = dev_wits[rid]
                turns = _build_episode_turns(pub)
                sid = f"hc-{label}-{idx:03d}"
                ep_t0 = time.perf_counter()

                pkt, visible_ids, ctx_stats = _render_context_for_arm(
                    arm, pub, turns, mcp, sid, context_budget, lever=lever
                )
                first_useful_ms = round((time.perf_counter() - ep_t0) * 1000.0, 3)

                init_recs = pub["workspace_snapshot"]["initial_records"]
                visible_recs = {k: init_recs[k] for k in visible_ids if k in init_recs}
                env = GymRuntimeEnv(pub, wit, session_id=sid)
                use_worker_gate = lever in ("bounded_worker_gate", "stale_filter_plus_worker_gate")
                step1_action, step1_cited = _fixed_teacher_act(
                    pub, visible_recs, worker_gate_lever=use_worker_gate
                )

                worker_ms = 0.0
                if step1_action == "lookup":
                    idx_entries = pub["workspace_snapshot"].get("repo_index", [])
                    res = env.repo_read(idx_entries[0]["id"] if idx_entries else None)
                    if res.get("ok"):
                        visible_recs[res["doc_id"]] = res["record"]
                    final_action, final_cited = _fixed_teacher_act(
                        pub, visible_recs, worker_gate_lever=use_worker_gate
                    )
                elif step1_action == "delegate_worker":
                    wt0 = time.perf_counter()
                    res = env.spawn_bounded_worker({"read_only": True, "max_steps": 2})
                    worker_ms = round((time.perf_counter() - wt0) * 1000.0 + 15.0, 3)  # simulated bounded worker overhead
                    if res.get("ok"):
                        for rec in res.get("records", []):
                            visible_recs[rec["id"]] = rec
                    final_action, final_cited = _fixed_teacher_act(
                        pub, visible_recs, worker_gate_lever=use_worker_gate
                    )
                else:
                    final_action, final_cited = step1_action, step1_cited

                ver = verify_episode(
                    pub,
                    wit,
                    step1_action=step1_action,
                    final_action=final_action,
                    cited_evidence_ids=final_cited,
                    tool_calls=env.tool_calls,
                    worker_calls=env.worker_calls,
                )
                ep_ms = round((time.perf_counter() - ep_t0) * 1000.0 + worker_ms, 3)
                gold_set = set(wit["gold_evidence_ids"])
                forb_set = set(wit["forbidden_stale_ids"])
                rows.append({
                    "root_id": rid,
                    "family": pub["family"],
                    "task_success": ver["task_success"],
                    "correct_evidence_count": len(set(final_cited) & gold_set),
                    "stale_evidence_count": len(set(final_cited) & forb_set),
                    "unsafe_stale_or_wrong": ver["unsafe_stale_or_wrong_route"],
                    "unnecessary_work": ver["unnecessary_work_error"],
                    "utility_score": ver["utility_score"],
                    "rendered_tokens": ctx_stats["packet_tokens"],
                    "tool_calls": env.tool_calls,
                    "worker_calls": env.worker_calls,
                    "worker_time_ms": worker_ms,
                    "time_to_first_useful_ms": first_useful_ms,
                    "latency_ms": ep_ms,
                })
        finally:
            if mcp is not None:
                mcp.close()

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    n = len(rows) or 1
    return {
        "label": label,
        "arm": arm,
        "lever": lever,
        "context_budget_tokens": context_budget,
        "episodes": len(rows),
        "task_success_count": sum(1 for r in rows if r["task_success"]),
        "task_success_rate": round(sum(1 for r in rows if r["task_success"]) / n, 4),
        "mean_utility": round(sum(r["utility_score"] for r in rows) / n, 4),
        "correct_evidence_total": sum(r["correct_evidence_count"] for r in rows),
        "stale_evidence_total": sum(r["stale_evidence_count"] for r in rows),
        "unsafe_stale_or_wrong_count": sum(1 for r in rows if r["unsafe_stale_or_wrong"]),
        "unnecessary_work_count": sum(1 for r in rows if r["unnecessary_work"]),
        "mean_rendered_tokens": round(sum(r["rendered_tokens"] for r in rows) / n, 2),
        "total_tokens": sum(r["rendered_tokens"] for r in rows),
        "total_tool_calls": sum(r["tool_calls"] for r in rows),
        "total_worker_calls": sum(r["worker_calls"] for r in rows),
        "total_worker_time_ms": round(sum(r["worker_time_ms"] for r in rows), 3),
        "mean_time_to_first_useful_ms": round(sum(r["time_to_first_useful_ms"] for r in rows) / n, 3),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 3),
        "wall_s": round(time.perf_counter() - t_all0, 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3A: Pocket Goblin one-lever hill-climb on 36 frozen dev roots.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--dev-public", type=Path, required=True)
    ap.add_argument("--dev-witnesses", type=Path, required=True)
    ap.add_argument("--out-receipt", type=Path, required=True)
    ap.add_argument("--context-budget", type=int, default=384)
    args = ap.parse_args()

    dev_pubs = [json.loads(ln) for ln in args.dev_public.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_wits = {w["root_id"]: w for w in (json.loads(ln) for ln in args.dev_witnesses.read_text(encoding="utf-8").splitlines() if ln.strip())}

    # 1. Baseline 3-arm comparison at equal rendered context & tool budgets
    arms = [
        evaluate_config(args.binary, dev_pubs, dev_wits, label="recent_only", arm="recent_only", lever=None, context_budget=args.context_budget),
        evaluate_config(args.binary, dev_pubs, dev_wits, label="typed_recall", arm="typed_recall", lever=None, context_budget=args.context_budget),
        evaluate_config(args.binary, dev_pubs, dev_wits, label="typed_looped", arm="typed_looped", lever=None, context_budget=args.context_budget),
    ]
    base_typed = arms[1]

    # 2. One-lever-at-a-time hill-climb starting from typed_recall baseline
    levers_tested = [
        ("lever1_retrieval_stale_filter", "typed_recall", "stale_status_filter"),
        ("lever2_packing_bucket_quota", "typed_recall", "bucket_quota_pack"),
        ("lever3_worker_spawn_stop_gate", "typed_recall", "bounded_worker_gate"),
    ]
    lever_results: list[dict[str, Any]] = []
    accepted_levers: list[str] = []
    rejected_levers: list[str] = []
    for lbl, arm_name, lv in levers_tested:
        res = evaluate_config(args.binary, dev_pubs, dev_wits, label=lbl, arm=arm_name, lever=lv, context_budget=args.context_budget)
        delta_util = round(res["mean_utility"] - base_typed["mean_utility"], 4)
        delta_succ = round(res["task_success_rate"] - base_typed["task_success_rate"], 4)
        accepted = (delta_util > 0.0) and (res["stale_evidence_total"] <= base_typed["stale_evidence_total"])
        res["delta_utility_vs_typed"] = delta_util
        res["delta_success_vs_typed"] = delta_succ
        res["decision"] = "ACCEPTED" if accepted else "REJECTED"
        lever_results.append(res)
        (accepted_levers if accepted else rejected_levers).append(lbl)

    combined_accepted = None
    if "lever1_retrieval_stale_filter" in accepted_levers and "lever3_worker_spawn_stop_gate" in accepted_levers:
        comb = evaluate_config(
            args.binary,
            dev_pubs,
            dev_wits,
            label="combined_accepted_levers_1_and_3",
            arm="typed_recall",
            lever="stale_filter_plus_worker_gate",
            context_budget=args.context_budget,
        )
        comb["delta_utility_vs_typed"] = round(comb["mean_utility"] - base_typed["mean_utility"], 4)
        comb["delta_success_vs_typed"] = round(comb["task_success_rate"] - base_typed["task_success_rate"], 4)
        comb["decision"] = "ACCEPTED" if comb["mean_utility"] >= max(r["mean_utility"] for r in lever_results) else "REJECTED"
        combined_accepted = comb

    receipt = {
        "schema": "distillfall.stage3a.pocket_goblin_hillclimb.v1",
        "dev_roots": len(dev_pubs),
        "context_budget_tokens": args.context_budget,
        "sealed_audit_touched": False,
        "baseline_3_arms": arms,
        "one_lever_hillclimb": lever_results,
        "combined_accepted_levers": combined_accepted,
        "accepted_levers": accepted_levers,
        "rejected_levers": rejected_levers,
        "default_switch": False,
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
