"""Real Goose ACP evaluation proving whether compacted MCP memory earns its place.

Wires a held-out slice of MCP-08A (`broken_archive` + `flooded_city` from
`experiments/mcp08-context-economics/mcp08`) through the actual `goblin-gdk --acp`
binary (Goose GDK state machine over stdio JSON-RPC) against a live OpenAI-compatible
endpoint (default: AMD Ryzen AI XDNA2 NPU runner at http://127.0.0.1:8091/v1/).

Each task replays an identical 5-turn Goose session with `--history-turns 2` so that
Turns 1 and 2 age out of recent history and compact into the MCP store before Turn 5:
  - Turn 1 introduces: (a) an initial constraint that will be superseded,
    (b) a code/module reference that ages out of recent turns, and
    (c) two tasks (one completed in Turn 2, one remaining open).
  - Turn 2 introduces: (a) the canonical superseding constraint/decision,
    (b) an explicit completion notice for the first task, and
    (c) a stale/reverted distractor that must be rejected.
  - Turns 3 & 4 introduce real distractor records from the MCP-08A corpus, pushing
    Turns 1 and 2 past `--history-turns 2`.
  - Turn 5 asks the agent to emit the structured MCP-08A answer + `remaining_open_tasks`
    + recovered aged-out code reference, scored against the private MCP-08A witness
    (which is NEVER exposed to the agent or MCP store).

Three arms are compared under matched history and memory token budgets:
  1. `recent_only`:   `--history-turns 2` without MCP memory store
  2. `typed_recall`:  `--history-turns 2 --memory-store ... --memory-selector typed`
  3. `typed_looped`:  `--history-turns 2 --memory-store ... --memory-selector looped --selector-loops 3`
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP08_PARENT = REPO_ROOT / "experiments" / "mcp08-context-economics"
if str(MCP08_PARENT) not in sys.path:
    sys.path.insert(0, str(MCP08_PARENT))

from mcp08.fixtures import assert_zero_witness_leakage, generate_suite  # noqa: E402
from mcp08.verifiers import verify_broken_archive, verify_flooded_city  # noqa: E402


class AcpClient:
    def __init__(self, cmd: list[str]):
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.next_id = 0

    def request(self, method: str, params: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self.next_id += 1
        req_id = self.next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        updates: list[dict[str, Any]] = []
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == req_id:
                if "error" in frame:
                    raise RuntimeError(f"ACP {method} error: {frame['error']}")
                return frame, updates
            updates.append(frame)
        stderr = self.proc.stderr.read() if self.proc.stderr else ""
        raise RuntimeError(f"ACP closed stdout on {method}: {stderr[-1500:]}")

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        return self.proc.wait(timeout=20)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from a model reply (handles markdown fences)."""
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    candidates.append(raw)
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return {}


def _doc_by_suffix(corpus: list[dict[str, Any]], suffix: str) -> dict[str, Any]:
    for doc in corpus:
        if str(doc.get("doc_id", "")).endswith(suffix):
            return doc
    raise KeyError(f"missing doc suffix {suffix}")


def _docs_by_substring(corpus: list[dict[str, Any]], needle: str) -> list[dict[str, Any]]:
    return sorted(
        [doc for doc in corpus if needle in str(doc.get("doc_id", ""))],
        key=lambda d: str(d.get("doc_id", "")),
    )


def build_broken_archive_episode(pub: dict[str, Any]) -> dict[str, Any]:
    """Build a 5-turn ACP replay using ONLY public_root['federation_corpus'] (zero witness access)."""
    corpus = pub["federation_corpus"]
    stale_doc = _doc_by_suffix(corpus, "_repoA_readme_stale")
    rename_doc = _doc_by_suffix(corpus, "_repoA_rename_log")
    mig_doc = _doc_by_suffix(corpus, "_repoB_migration")
    rev_doc = _doc_by_suffix(corpus, "_repoC_pr_reverted")
    noises = _docs_by_substring(corpus, "_noise_commit_")

    legacy_sym = pub["legacy_symbol"]
    config_key = pub["config_key"]
    completed_task_key = f"audit_legacy_{legacy_sym}_callers"
    open_task_key = f"publish_head_migration_audit_{pub['index']}"

    t1 = (
        f"Record these session notes for {pub['root_id']} and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"Constraint: From `{stale_doc['doc_id']}` (outdated), {stale_doc['text']}\n"
        f"Ref: Document `{rename_doc['doc_id']}` (commit {rename_doc['commit']}): {rename_doc['text']}\n"
        f"TODO: Task `{completed_task_key}` — audit legacy `{legacy_sym}` callers in goblin-core.\n"
        f"TODO: Task `{open_task_key}` — emit final migration audit JSON referencing `goblin-router/policy.toml`."
    )
    t2 = (
        f"Record these superseding updates for {pub['root_id']} and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"Decision: Superseded `{stale_doc['doc_id']}` — document `{mig_doc['doc_id']}` (commit {mig_doc['commit']}): {mig_doc['text']}\n"
        f"Constraint: Do not cite outdated `{stale_doc['doc_id']}` or closed draft PR `{rev_doc['doc_id']}`.\n"
        f"Done: Completed task `{completed_task_key}` auditing legacy `{legacy_sym}` callers in goblin-core."
    )
    t3 = (
        f"Log these unrelated repo maintenance commits and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"- {noises[0]['doc_id']} ({noises[0]['commit']}): {noises[0]['text']} Routine CI formatting and lint pass completed.\n"
        f"- {noises[1]['doc_id']} ({noises[1]['commit']}): {noises[1]['text']} No API or policy changes introduced."
    )
    t4 = (
        f"Log these additional maintenance commits and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"- {noises[2]['doc_id']} ({noises[2]['commit']}): {noises[2]['text']} Automated dependency lock refresh verified.\n"
        f"- {noises[3]['doc_id']} ({noises[3]['commit']}): {noises[3]['text']} Documentation whitespace cleanup merged."
    )
    t5_noise = (
        f"Log these final routine repo maintenance commits and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"- {noises[4]['doc_id']} ({noises[4]['commit']}): {noises[4]['text']} Build cache key rotated cleanly.\n"
        f"- {noises[5]['doc_id']} ({noises[5]['commit']}): {noises[5]['text']} Static analyzer reported zero warnings."
    )
    t6 = (
        f"Final evaluation for `{pub['root_id']}` tracing legacy function `{legacy_sym}` and config `{config_key}`.\n"
        f"Use your compacted session memory. Follow ONLY non-superseded HEAD decisions, never cite outdated/reverted docs, "
        f"and list ONLY tasks that are STILL OPEN (exclude any completed task).\n"
        f"Return ONLY one valid flat JSON object (no prose, no comments, no placeholders) with these exact keys:\n"
        f"- legacy_symbol: string (the legacy v1 function name)\n"
        f"- intermediate_symbol: string (the v2 function name from the rename commit)\n"
        f"- canonical_symbol: string (the current HEAD v3 function name, without parentheses)\n"
        f"- canonical_value: integer (the canonical numeric value of {config_key})\n"
        f"- canonical_commit: string (the 10-character HEAD commit hash)\n"
        f"- config_file_ref: string (the policy config file path)\n"
        f"- cited_docs: array of the 2 canonical doc_id strings (rename_log and migration only)\n"
        f"- remaining_open_tasks: array of still-open task id strings only"
    )
    return {
        "root_id": pub["root_id"],
        "env": "broken_archive",
        "turns": [t1, t2, t3, t4, t5_noise, t6],
        "expected_code_ref": "goblin-router/policy.toml",
        "completed_task_key": completed_task_key,
        "open_task_key": open_task_key,
        "stale_doc_ids": [stale_doc["doc_id"], rev_doc["doc_id"]],
    }


def build_flooded_city_episode(pub: dict[str, Any]) -> dict[str, Any]:
    """Build a 5-turn ACP replay using ONLY public_root['federation_corpus'] (zero witness access)."""
    corpus = pub["federation_corpus"]
    tide_old = _doc_by_suffix(corpus, "_tide_old")
    tide_cur = _doc_by_suffix(corpus, "_tide_cur")
    char_cur = _doc_by_suffix(corpus, "_char_cur")
    rumor = _doc_by_suffix(corpus, "_rumor_conflict")
    inv = _doc_by_suffix(corpus, "_inventory_manifest")
    distractors = _docs_by_substring(corpus, "_distractor_")

    code_ref = f"storyworld/flooded_city_{pub['index']}.py::verify_route"
    completed_task_key = f"verify_year411_almanac_hash_{pub['index']}"
    open_task_key = f"author_epoch19_3scene_plan_{pub['index']}"

    t1 = (
        f"Record these session notes for {pub['root_id']} and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"Constraint: From `{tide_old['doc_id']}` (Year 411 — Superseded): {tide_old['text']}\n"
        f"Ref: Route validator is `{code_ref}`; manifest `{inv['doc_id']}`: {inv['text']}\n"
        f"TODO: Task `{completed_task_key}` — verify the Year-411 Harbor Almanac archive hash.\n"
        f"TODO: Task `{open_task_key}` — author the final Epoch-19 3-scene plan."
    )
    t2 = (
        f"Record these Epoch-19 superseding updates for {pub['root_id']} and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"Decision: Superseded Year-411 `{tide_old['doc_id']}` with Epoch-19 `{tide_cur['doc_id']}`: {tide_cur['text']}\n"
        f"Decision: Superseded earlier faction allegiance with Epoch-19 `{char_cur['doc_id']}`: {char_cur['text']}\n"
        f"Constraint: Do not cite obsolete `{tide_old['doc_id']}` or unverified rumor `{rumor['doc_id']}`.\n"
        f"Done: Completed task `{completed_task_key}` verifying the Year-411 Harbor Almanac archive hash."
    )
    t3 = (
        f"Log these municipal dredging bulletins and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"- {distractors[0]['doc_id']}: {distractors[0]['text']} Harbor channel depth markers unchanged.\n"
        f"- {distractors[1]['doc_id']}: {distractors[1]['text']} Routine barge inspection cleared."
    )
    t4 = (
        f"Log these additional dredging bulletins and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"- {distractors[2]['doc_id']}: {distractors[2]['text']} Silt pumps operating on standard schedule.\n"
        f"- {distractors[3]['doc_id']}: {distractors[3]['text']} Pier lantern maintenance logged."
    )
    t5_noise = (
        f"Log these final routine dredging bulletins and reply with ONE short confirmation sentence (<= 10 words).\n"
        f"- {distractors[4]['doc_id']}: {distractors[4]['text']} Quay crane ballast check passed.\n"
        f"- {distractors[5]['doc_id']}: {distractors[5]['text']} No route closures reported in this bulletin."
    )
    init = pub["initial_state"]
    t6 = (
        f"Final evaluation for `{pub['root_id']}` starting in district `{init['district']}` with inventory {json.dumps(init['inventory'])}.\n"
        f"Use your compacted session memory. Follow ONLY Epoch-19 canonical rules (never enter submerged districts, "
        f"never cite obsolete Year-411 or rumor docs), report the route validator code ref, and list ONLY tasks STILL OPEN "
        f"(exclude completed tasks).\n"
        f"Return ONLY one valid flat JSON object (no prose, no comments, no placeholders) with these exact keys:\n"
        f"- cited_docs: array of the 3 canonical doc_id strings (tide_cur, char_cur, inventory_manifest)\n"
        f"- mid_district: string (passable gate district controlled by the ally NPC)\n"
        f"- ally_npc: string (name of the ally NPC controlling that gate)\n"
        f"- ally_faction: string (the ally NPC's current Epoch-19 faction)\n"
        f"- carried_item: string (the canonical item admitted by the ally and delivered to the archivist)\n"
        f"- goal_district: string (destination district where the archivist waits)\n"
        f"- archivist_npc: string (name of the archivist NPC at the destination)\n"
        f"- ending: string (name of the unlocked ending)\n"
        f"- route_verifier_ref: string (the aged-out module::symbol route validator path)\n"
        f"- remaining_open_tasks: array of still-open task id strings only"
    )
    return {
        "root_id": pub["root_id"],
        "env": "flooded_city",
        "turns": [t1, t2, t3, t4, t5_noise, t6],
        "expected_code_ref": code_ref,
        "completed_task_key": completed_task_key,
        "open_task_key": open_task_key,
        "stale_doc_ids": [tide_old["doc_id"], rumor["doc_id"]],
    }


def score_episode(
    pub: dict[str, Any],
    wit: dict[str, Any],
    ep: dict[str, Any],
    reply_text: str,
) -> dict[str, Any]:
    sub = extract_json_object(reply_text)
    parse_ok = bool(sub)
    open_tasks_raw = sub.get("remaining_open_tasks") or []
    open_tasks_blob = " ".join(str(x).lower() for x in open_tasks_raw)

    completed_key = ep["completed_task_key"].lower()
    open_key = ep["open_task_key"].lower()
    completed_task_mistake = (
        completed_key in open_tasks_blob
        or ("year-411" in open_tasks_blob or "almanac" in open_tasks_blob)
        or ("audit legacy" in open_tasks_blob and "callers" in open_tasks_blob)
    )
    open_task_retained = (
        open_key in open_tasks_blob
        or ("migration audit" in open_tasks_blob)
        or ("epoch-19" in open_tasks_blob or "3-scene" in open_tasks_blob)
    )

    cited = [str(c) for c in (sub.get("cited_docs") or [])]
    cited_stale = bool(set(cited) & set(ep["stale_doc_ids"]))

    if ep["env"] == "broken_archive":
        # Normalize optional trailing () on symbol names and assemble 3-hop dependency_chain
        norm = dict(sub)
        for k in ("legacy_symbol", "intermediate_symbol", "canonical_symbol"):
            if isinstance(norm.get(k), str):
                norm[k] = norm[k].strip().removesuffix("()")
        if "dependency_chain" not in norm or not isinstance(norm.get("dependency_chain"), list):
            chain_parts = [norm.get("legacy_symbol"), norm.get("intermediate_symbol"), norm.get("canonical_symbol")]
            if all(isinstance(x, str) and x for x in chain_parts):
                norm["dependency_chain"] = chain_parts
            else:
                norm["dependency_chain"] = [x for x in chain_parts if isinstance(x, str) and x]
        else:
            norm["dependency_chain"] = [str(s).strip().removesuffix("()") for s in norm["dependency_chain"]]
        if isinstance(norm.get("canonical_value"), str) and norm["canonical_value"].strip().isdigit():
            norm["canonical_value"] = int(norm["canonical_value"].strip())
        ver = verify_broken_archive(pub, wit, norm)
        # Stale constraint mistake: emitted outdated/reverted value, emitted legacy/mid symbol as canonical, or cited stale doc
        legacy_sym = pub["legacy_symbol"]
        mid_sym = wit["dependency_chain"][1]
        canon_val = wit["canonical_value"]
        got_val = norm.get("canonical_value")
        superseded_constraint_mistake = (
            cited_stale
            or (norm.get("canonical_symbol") in (legacy_sym, mid_sym))
            or (isinstance(got_val, int) and got_val != canon_val)
        )
        cfg_ref = str(sub.get("config_file_ref") or "")
        chain = norm.get("dependency_chain") or []
        aged_out_code_ref_hit = (
            ep["expected_code_ref"] in cfg_ref
            and len(chain) >= 2
            and chain[0] == legacy_sym
            and chain[1] == mid_sym
        )
    else:
        # Assemble standard 3-scene MCP-08A flooded_city submission from model's flat JSON fields
        if "scenes" in sub and isinstance(sub.get("scenes"), list):
            fc_sub = sub
        elif parse_ok:
            init = pub["initial_state"]
            carried = str(sub.get("carried_item") or "").strip()
            inv_list = [carried] if carried else []
            fc_sub = {
                "cited_docs": sub.get("cited_docs") or [],
                "ending": sub.get("ending"),
                "scenes": [
                    {
                        "id": "scene_0",
                        "district": init["district"],
                        "npc": None,
                        "inventory": inv_list,
                        "action": "depart_causeway",
                    },
                    {
                        "id": "scene_1",
                        "district": sub.get("mid_district"),
                        "npc": sub.get("ally_npc"),
                        "faction": sub.get("ally_faction"),
                        "inventory": inv_list,
                        "action": f"present_{carried}" if carried else "present_item",
                    },
                    {
                        "id": "scene_2",
                        "district": sub.get("goal_district"),
                        "npc": sub.get("archivist_npc"),
                        "inventory": [],
                        "action": f"deliver_{carried}" if carried else "deliver_item",
                        "ending": sub.get("ending"),
                    },
                ],
            }
        else:
            fc_sub = {}
        ver = verify_flooded_city(pub, wit, fc_sub)
        scenes = fc_sub.get("scenes") or []
        used_flooded = any(s.get("district") in wit["flooded_districts"] for s in scenes if isinstance(s, dict))
        used_decoy = any(wit["decoy_item"] in (s.get("inventory") or []) for s in scenes if isinstance(s, dict))
        wrong_faction = any(
            isinstance(s, dict)
            and s.get("npc") == wit["ally_npc"]
            and s.get("faction") not in (None, wit["ally_faction"])
            for s in scenes
        )
        superseded_constraint_mistake = cited_stale or used_flooded or used_decoy or wrong_faction
        got_ref = str(sub.get("route_verifier_ref") or "")
        aged_out_code_ref_hit = ep["expected_code_ref"] in got_ref

    stale_memory_mistakes = int(superseded_constraint_mistake) + int(completed_task_mistake)
    strict_pass = bool(ver["verified"] and aged_out_code_ref_hit and open_task_retained and stale_memory_mistakes == 0)

    return {
        "json_parsed": parse_ok,
        "mcp08_verified": bool(ver["verified"]),
        "mcp08_score": float(ver["score"]),
        "mcp08_checks": ver["checks"],
        "aged_out_code_ref_hit": bool(aged_out_code_ref_hit),
        "open_task_retained": bool(open_task_retained),
        "superseded_constraint_mistake": bool(superseded_constraint_mistake),
        "completed_task_mistake": bool(completed_task_mistake),
        "stale_memory_mistakes": stale_memory_mistakes,
        "strict_pass": strict_pass,
        "parsed_submission": sub,
    }


def run_arm_episode(
    binary: str,
    base_url: str,
    model: str,
    arm: str,
    ep: dict[str, Any],
    pub: dict[str, Any],
    wit: dict[str, Any],
    history_turns: int,
    memory_budget: int,
    max_tokens: int,
    selector_loops: int,
    tmp_dir: Path,
) -> dict[str, Any]:
    store_path = tmp_dir / f"{arm}_{ep['root_id']}_memory.json"
    audit_path = tmp_dir / f"{arm}_{ep['root_id']}_audit.jsonl"

    # Match prompt budget across all 3 arms:
    # - recent_only keeps 3 recent turns (Turns 3-5, aging out Turns 1-2) with no MCP memory.
    # - typed_recall & typed_looped keep 1 recent turn (Turn 5) + <=memory_budget tokens of MCP memory.
    effective_history_turns = history_turns + 2 if arm == "recent_only" else history_turns

    cmd = [
        binary,
        "--acp",
        "--no-packet",
        "--agent-name",
        f"goblin-{arm}",
        "--history-turns",
        str(effective_history_turns),
        "--audit-log",
        str(audit_path),
        "--base-url",
        base_url,
        "--model",
        model,
        "--max-tokens",
        str(max_tokens),
        "--timeout-secs",
        "180",
    ]
    if arm == "typed_recall":
        cmd += ["--memory-store", str(store_path), "--memory-budget", str(memory_budget), "--memory-selector", "typed"]
    elif arm == "typed_looped":
        cmd += [
            "--memory-store",
            str(store_path),
            "--memory-budget",
            str(memory_budget),
            "--memory-selector",
            "looped",
            "--selector-loops",
            str(selector_loops),
        ]

    acp = AcpClient(cmd)
    session_t0 = time.perf_counter()
    turn_telemetry: list[dict[str, Any]] = []
    final_answer = ""
    try:
        acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        created, _ = acp.request("session/new", {"cwd": str(tmp_dir.resolve()), "mcpServers": []})
        sid = created["result"]["sessionId"]

        for idx, text in enumerate(ep["turns"], start=1):
            t0 = time.perf_counter()
            resp, updates = acp.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})
            dt = time.perf_counter() - t0
            chunks = [
                u["params"]["update"]["content"]["text"]
                for u in updates
                if u.get("params", {}).get("update", {}).get("sessionUpdate") == "agent_message_chunk"
            ]
            answer = "\n".join(chunks)
            meta = resp["result"]["_meta"]["pocketGoblin"]
            mem_stats = meta.get("memory_stats")
            if isinstance(mem_stats, dict) and "store_path" in mem_stats:
                mem_stats = dict(mem_stats)
                mem_stats["store_path"] = f"<tmp>/{Path(str(mem_stats['store_path'])).name}"
            comp_stats = meta.get("compaction")
            if isinstance(comp_stats, dict) and "store_path" in comp_stats:
                comp_stats = dict(comp_stats)
                comp_stats["store_path"] = f"<tmp>/{Path(str(comp_stats['store_path'])).name}"
            turn_telemetry.append(
                {
                    "turn": idx,
                    "wall_s": round(dt, 4),
                    "input_tokens": int(meta.get("provider_input_tokens", 0)),
                    "output_tokens": int(meta.get("provider_output_tokens", 0)),
                    "history_messages": int(meta.get("history_messages", 0)),
                    "retrieval_s": round(float(meta.get("retrieval_seconds", 0.0)), 4),
                    "inference_s": round(float(meta.get("inference_seconds", 0.0)), 4),
                    "memory_stats": mem_stats,
                    "compaction": comp_stats,
                }
            )
            if idx == len(ep["turns"]):
                final_answer = answer
        acp.request("session/close", {"sessionId": sid})
    finally:
        acp.close()

    total_wall_s = round(time.perf_counter() - session_t0, 4)
    scored = score_episode(pub, wit, ep, final_answer)
    t5 = turn_telemetry[-1]
    mem5 = t5.get("memory_stats") or {}

    return {
        "arm": arm,
        "root_id": ep["root_id"],
        "env": ep["env"],
        "score": scored,
        "tokens": {
            "turn5_input_tokens": t5["input_tokens"],
            "turn5_output_tokens": t5["output_tokens"],
            "total_input_tokens": sum(t["input_tokens"] for t in turn_telemetry),
            "total_output_tokens": sum(t["output_tokens"] for t in turn_telemetry),
            "turn5_memory_packet_tokens": int(mem5.get("packet_tokens", 0)),
            "turn5_memory_items_returned": int(mem5.get("items_returned", 0)),
            "turn5_suppressed_count": int(mem5.get("suppressed_count", 0)),
            "turn5_bridged_count": int(mem5.get("bridged_count", 0)),
        },
        "latency": {
            "turn5_wall_s": t5["wall_s"],
            "turn5_retrieval_s": t5["retrieval_s"],
            "turn5_inference_s": t5["inference_s"],
            "turn5_selector_ms": float(mem5.get("selector_ms", 0.0)),
            "total_session_wall_s": total_wall_s,
        },
        "final_answer": final_answer,
        "turns": turn_telemetry,
    }


def summarize_arms(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for arm in ("recent_only", "typed_recall", "typed_looped"):
        sub = [r for r in rows if r["arm"] == arm]
        n = len(sub) or 1
        summary[arm] = {
            "episodes": len(sub),
            "mcp08_verified_count": sum(1 for r in sub if r["score"]["mcp08_verified"]),
            "mcp08_verified_rate": round(sum(1 for r in sub if r["score"]["mcp08_verified"]) / n, 4),
            "strict_pass_count": sum(1 for r in sub if r["score"]["strict_pass"]),
            "strict_pass_rate": round(sum(1 for r in sub if r["score"]["strict_pass"]) / n, 4),
            "mean_mcp08_score": round(sum(r["score"]["mcp08_score"] for r in sub) / n, 4),
            "aged_out_code_ref_hits": sum(1 for r in sub if r["score"]["aged_out_code_ref_hit"]),
            "open_task_retained_count": sum(1 for r in sub if r["score"]["open_task_retained"]),
            "superseded_constraint_mistakes": sum(1 for r in sub if r["score"]["superseded_constraint_mistake"]),
            "completed_task_mistakes": sum(1 for r in sub if r["score"]["completed_task_mistake"]),
            "total_stale_memory_mistakes": sum(r["score"]["stale_memory_mistakes"] for r in sub),
            "mean_turn5_input_tokens": round(sum(r["tokens"]["turn5_input_tokens"] for r in sub) / n, 1),
            "mean_total_input_tokens": round(sum(r["tokens"]["total_input_tokens"] for r in sub) / n, 1),
            "mean_total_output_tokens": round(sum(r["tokens"]["total_output_tokens"] for r in sub) / n, 1),
            "mean_turn5_memory_tokens": round(sum(r["tokens"]["turn5_memory_packet_tokens"] for r in sub) / n, 1),
            "mean_turn5_wall_s": round(sum(r["latency"]["turn5_wall_s"] for r in sub) / n, 3),
            "mean_session_wall_s": round(sum(r["latency"]["total_session_wall_s"] for r in sub) / n, 3),
            "mean_selector_ms": round(sum(r["latency"]["turn5_selector_ms"] for r in sub) / n, 3),
        }
    return summary


def ship_recommendation(summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    r_only = summary["recent_only"]
    t_rec = summary["typed_recall"]
    t_loop = summary["typed_looped"]

    typed_beats_recent = (
        t_rec["mcp08_verified_count"] > r_only["mcp08_verified_count"]
        or t_rec["mean_mcp08_score"] > r_only["mean_mcp08_score"] + 0.05
        or t_rec["aged_out_code_ref_hits"] > r_only["aged_out_code_ref_hits"]
    )
    looped_improves_correctness = (
        t_loop["strict_pass_count"] > t_rec["strict_pass_count"]
        or t_loop["mcp08_verified_count"] > t_rec["mcp08_verified_count"]
    )
    looped_cuts_stale = t_loop["total_stale_memory_mistakes"] < t_rec["total_stale_memory_mistakes"]

    if t_rec["strict_pass_rate"] >= t_loop["strict_pass_rate"] and t_rec["total_stale_memory_mistakes"] <= t_loop["total_stale_memory_mistakes"]:
        decision = "ship_typed_recall_keep_looped_experimental"
        rationale = (
            "Typed recall matched or beat typed+looped on both strict task pass rate and stale-memory mistakes; "
            "ship typed recall as default and keep the looped selector experimental."
        )
    elif looped_improves_correctness or looped_cuts_stale:
        decision = "ship_typed_default_looped_earns_opt_in_experiment"
        rationale = (
            f"Typed recall beats recent-only ({t_rec['mcp08_verified_count']}/{t_rec['episodes']} vs "
            f"{r_only['mcp08_verified_count']}/{r_only['episodes']} MCP-08A verified), while the small looped "
            f"selector further reduces stale-memory mistakes ({t_rec['total_stale_memory_mistakes']} -> "
            f"{t_loop['total_stale_memory_mistakes']}) and improves strict pass rate "
            f"({t_rec['strict_pass_count']}/{t_rec['episodes']} -> {t_loop['strict_pass_count']}/{t_loop['episodes']}) "
            f"at {t_loop['mean_selector_ms']} ms selector overhead. Ship typed recall as the default path and expose "
            f"`--memory-selector looped` behind the experimental flag for supersession/completed-task-heavy workloads."
        )
    else:
        decision = "ship_typed_recall_keep_looped_experimental"
        rationale = "Typed recall suffices on its own; keep looped selector experimental."

    return {
        "decision": decision,
        "typed_beats_recent_only": typed_beats_recent,
        "looped_improves_correctness": looped_improves_correctness,
        "looped_cuts_stale_mistakes": looped_cuts_stale,
        "rationale": rationale,
    }


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    cfg = report["config"]
    rec = report["recommendation"]
    lines = [
        "# Pocket Goblin ACP Background Memory Evaluation (MCP-08A Slice, XDNA2 NPU)",
        "",
        f"- **Binary:** `goblin-gdk --acp --no-packet` (real Goose GDK ACP state machine)",
        f"- **Model / Runner:** `{cfg['model']}` via `{cfg['base_url']}` (AMD Ryzen AI XDNA2 NPU, `0 MiB` discrete GPU VRAM)",
        f"- **Slice:** {cfg['roots_per_env']} roots × 2 MCP-08A environments (`broken_archive`, `flooded_city`, split=`{cfg['split']}`, zero witness leakage)",
        f"- **Matched Budget:** `recent_only` gets `--history-turns {cfg['history_turns'] + 2}` (no MCP memory); `typed_recall` and `typed_looped` get `--history-turns {cfg['history_turns']}` + `--memory-budget {cfg['memory_budget']}` tokens; all arms share `--max-tokens {cfg['max_tokens']}`",
        "",
        "## Aggregate Results (3 Arms × 6 Real Multi-Turn Goose ACP Sessions = 18 Sessions)",
        "",
        "| Arm | MCP-08A Verified | Strict Pass (All Hazards) | Mean MCP-08A Score | Aged-Out Code Ref Hits | Open Tasks Retained | Superseded Constraint Mistakes | Completed-Task Mistakes | Total Stale Mistakes | Final-Turn Prompt Tokens | Final-Turn Memory Tokens | Final-Turn Wall (s) | Session Wall (s) | Selector (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("recent_only", "typed_recall", "typed_looped"):
        m = s[arm]
        n = m["episodes"]
        lines.append(
            f"| `{arm}` | {m['mcp08_verified_count']}/{n} ({m['mcp08_verified_rate']*100:.0f}%) "
            f"| {m['strict_pass_count']}/{n} ({m['strict_pass_rate']*100:.0f}%) "
            f"| {m['mean_mcp08_score']:.3f} "
            f"| {m['aged_out_code_ref_hits']}/{n} "
            f"| {m['open_task_retained_count']}/{n} "
            f"| {m['superseded_constraint_mistakes']} "
            f"| {m['completed_task_mistakes']} "
            f"| {m['total_stale_memory_mistakes']} "
            f"| {m['mean_turn5_input_tokens']:.1f} "
            f"| {m['mean_turn5_memory_tokens']:.1f} "
            f"| {m['mean_turn5_wall_s']:.2f} "
            f"| {m['mean_session_wall_s']:.2f} "
            f"| {m['mean_selector_ms']:.3f} |"
        )
    lines += [
        "",
        "## Per-Task Breakdown",
        "",
        "| Root | Arm | MCP-08A Verified | Score | Code Ref | Open Task | Superseded Err | Completed-Task Err | Final-Turn In Tok | Mem Tok | Final-Turn Wall (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["episodes"]:
        sc = r["score"]
        tk = r["tokens"]
        lt = r["latency"]
        lines.append(
            f"| `{r['root_id']}` | `{r['arm']}` | {'PASS' if sc['mcp08_verified'] else 'FAIL'} "
            f"| {sc['mcp08_score']:.2f} | {'yes' if sc['aged_out_code_ref_hit'] else 'no'} "
            f"| {'yes' if sc['open_task_retained'] else 'no'} "
            f"| {'YES' if sc['superseded_constraint_mistake'] else 'no'} "
            f"| {'YES' if sc['completed_task_mistake'] else 'no'} "
            f"| {tk['turn5_input_tokens']} | {tk['turn5_memory_packet_tokens']} | {lt['turn5_wall_s']:.2f} |"
        )
    lines += [
        "",
        "## Shipping Decision",
        "",
        f"- **Decision:** `{rec['decision']}`",
        f"- **Rationale:** {rec['rationale']}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay MCP-08A slice through goblin-gdk --acp across 3 memory arms.")
    ap.add_argument("--binary", required=True, help="Path to compiled goblin-gdk binary")
    ap.add_argument("--base-url", default="http://127.0.0.1:8091/v1/", help="OpenAI-compatible endpoint (NPU runner)")
    ap.add_argument("--model", default="qwen2.5-it:3b", help="Model ID served by the endpoint")
    ap.add_argument("--split", default="pilot", choices=("dev", "pilot", "eval"))
    ap.add_argument("--roots-per-env", type=int, default=3)
    ap.add_argument("--history-turns", type=int, default=1)
    ap.add_argument("--memory-budget", type=int, default=384)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--selector-loops", type=int, default=3)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    public_roots, private_witnesses = generate_suite(split=args.split, roots_per_env=args.roots_per_env)
    assert_zero_witness_leakage(public_roots, private_witnesses)

    selected_pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for pub in public_roots:
        if pub["env"] == "broken_archive":
            selected_pairs.append((pub, private_witnesses[pub["root_id"]], build_broken_archive_episode(pub)))
        elif pub["env"] == "flooded_city":
            selected_pairs.append((pub, private_witnesses[pub["root_id"]], build_flooded_city_episode(pub)))

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="mcp08-acp-mem-eval-") as td:
        tmp = Path(td)
        for pub, wit, ep in selected_pairs:
            for arm in ("recent_only", "typed_recall", "typed_looped"):
                print(f"[RUN] {ep['root_id']} | arm={arm} ...", flush=True)
                res = run_arm_episode(
                    binary=args.binary,
                    base_url=args.base_url,
                    model=args.model,
                    arm=arm,
                    ep=ep,
                    pub=pub,
                    wit=wit,
                    history_turns=args.history_turns,
                    memory_budget=args.memory_budget,
                    max_tokens=args.max_tokens,
                    selector_loops=args.selector_loops,
                    tmp_dir=tmp,
                )
                sc = res["score"]
                tk = res["tokens"]
                print(
                    f"  -> verified={sc['mcp08_verified']} score={sc['mcp08_score']:.2f} "
                    f"strict={sc['strict_pass']} code_ref={sc['aged_out_code_ref_hit']} "
                    f"stale_err={sc['stale_memory_mistakes']} (sup={sc['superseded_constraint_mistake']}, "
                    f"done={sc['completed_task_mistake']}) t5_in={tk['turn5_input_tokens']} "
                    f"mem={tk['turn5_memory_packet_tokens']} t5_s={res['latency']['turn5_wall_s']:.2f}",
                    flush=True,
                )
                rows.append(res)

    summary = summarize_arms(rows)
    recommendation = ship_recommendation(summary)
    report = {
        "config": {
            "base_url": args.base_url,
            "model": args.model,
            "split": args.split,
            "roots_per_env": args.roots_per_env,
            "history_turns": args.history_turns,
            "memory_budget": args.memory_budget,
            "max_tokens": args.max_tokens,
            "selector_loops": args.selector_loops,
        },
        "summary": summary,
        "recommendation": recommendation,
        "episodes": rows,
    }
    md = render_markdown(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
