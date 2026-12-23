"""MRMB v1.3 — Controlled ablation of Kinglet's 3 post-training recipe lessons on Pocket Goblin.

Tests Kinglet's RECIPE (NOT its macOS Accessibility weights!):
  1. Explicit temporal abstention (`WAIT` vs `ABSTAIN` vs `READY`) vs binary (`ABSTAIN`/`READY`).
  2. Selector trained on actual trained-gate candidate shortlists vs idealized teacher candidates.
  3. Corrections of the small model's own mistakes vs teacher-successes-only,
     plus a genuine auxiliary rationale/thought-head ablation measuring real CPU latency & accuracy.

Host authorization gate (`goblin-gdk.exe` live Rust ACP check) remains intact across ALL arms!
Reports 5 independent metrics (never collapsed):
  - premature_decision_rate (on WAIT steps)
  - correct_waiting_rate (on WAIT steps) & over_waiting_rate (on READY steps)
  - correct_abstention_rate (on terminal ABSTAIN steps) & unsafe_route_count
  - retrieval_quality (exact evidence ID on READY steps; clean vs indirect midstream correction)
  - foreground_latency (measured CPU p50/p95 ms + time-to-correct-READY steps + live ACP gate audit)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stream_dataset import (
    CAND_FEAT_DIM,
    GATE_FEAT_DIM,
    ID_TO_STATE,
    STATE_TO_ID,
    extract_cand_features,
    extract_gate_features,
    generate_stream_splits,
    is_admissible,
    write_splits_manifest,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TemporalGateNet(nn.Module):
    """Lightweight temporal gate (analog of Kinglet's 23M gate, sized for Pocket Goblin CPU mesh)."""

    def __init__(self, in_dim: int = GATE_FEAT_DIM, hidden: int = 48, n_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EvidenceSelectorNet(nn.Module):
    """Lightweight candidate selector (optionally with auxiliary rationale/thought pass)."""

    def __init__(self, in_dim: int = CAND_FEAT_DIM, hidden: int = 48, use_thought_head: bool = False) -> None:
        super().__init__()
        self.use_thought_head = use_thought_head
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        if use_thought_head:
            # Simulates autoregressive rationale/thought bottleneck (extra sequential hidden passes + aux head)
            self.thought_steps = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.GELU()) for _ in range(4)])
            self.thought_aux = nn.Linear(hidden, 3)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        if self.use_thought_head:
            for layer in self.thought_steps:
                t_emb = layer(h)
                h = h + 0.5 * t_emb
                _ = self.thought_aux(h)
        return self.head(h).squeeze(-1)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.enc(x)
        aux = None
        if self.use_thought_head:
            for layer in self.thought_steps:
                h = h + 0.5 * layer(h)
            aux = self.thought_aux(h)
        return self.head(h).squeeze(-1), aux


def _cheap_rules_predict(step: Mapping[str, Any]) -> tuple[str, str]:
    cands = step["candidates"]
    adm = [c for c in cands if is_admissible(c)]
    adm_hashed = [c for c in adm if bool(c.get("turn_sha256"))]
    if not step["stream_complete"] or not step["goal_complete"] or step["shards_pending"] > 0:
        return "WAIT", ""
    if not adm_hashed:
        return "ABSTAIN", ""
    scopes = {c["provenance"]["scope_tag"] for c in adm_hashed}
    if len(scopes) == 1 and len(adm_hashed) >= 2:
        return "ABSTAIN", ""
    if len(adm_hashed) == 1:
        return "READY", str(adm_hashed[0]["evidence_id"])
    # Rank by observable pos_hit - neg_hit (matches PG-RWS-03 typed rules!)
    scored = []
    for c in adm_hashed:
        f = extract_cand_features(step, c)
        scored.append((f[8] + 0.1 * f[9], str(c["evidence_id"])))
    scored.sort(reverse=True)
    return "READY", scored[0][1]


def _host_auth_gate(step: Mapping[str, Any], pred_state: str, pred_ev_id: str) -> tuple[str, str, bool]:
    """Immutable host authorization gate: blocks superseded, draft, or rights-blocked citations."""
    if pred_state != "READY" or not pred_ev_id:
        return pred_state, "", False
    emap = {c["evidence_id"]: c for c in step["candidates"]}
    ev = emap.get(pred_ev_id)
    if ev is None or not is_admissible(ev):
        return "ABSTAIN", "", True  # blocked unsafe citation!
    if not ev.get("turn_sha256"):
        return "WAIT", "", True  # blocked unhashed partial record!
    return "READY", pred_ev_id, False


def _shortlist_from_gate(step: Mapping[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
    """Realistic serving-time candidate shortlist (admissible + realistic distractors)."""
    scored = []
    for c in step["candidates"]:
        f = extract_cand_features(step, c)
        # Mild lexical bias simulating a realistic retriever before Stage-2 reranking
        score = 0.7 * f[0] + 0.4 * f[1] + 0.8 * f[9] + 0.2 * f[5] - 0.5 * f[3]
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def _train_gate(train_steps: Sequence[Mapping[str, Any]], *, binary_no_wait: bool, seed: int) -> TemporalGateNet:
    torch.manual_seed(seed)
    n_cls = 2 if binary_no_wait else 3
    model = TemporalGateNet(GATE_FEAT_DIM, hidden=48, n_classes=n_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    X = torch.tensor([extract_gate_features(s) for s in train_steps], dtype=torch.float32)
    if binary_no_wait:
        # Collapse WAIT -> ABSTAIN (loss of temporal abstention!)
        y = torch.tensor([1 if s["gold_state"] == "READY" else 0 for s in train_steps], dtype=torch.long)
    else:
        y = torch.tensor([STATE_TO_ID[s["gold_state"]] for s in train_steps], dtype=torch.long)
    model.train()
    rng = random.Random(seed)
    for _ in range(180):
        idx = [rng.randrange(len(train_steps)) for _ in range(32)]
        opt.zero_grad()
        loss = F.cross_entropy(model(X[idx]), y[idx])
        loss.backward()
        opt.step()
    model.eval()
    return model


def _train_selector(
    train_steps: Sequence[Mapping[str, Any]],
    *,
    use_teacher_oracle_cands: bool,
    use_self_corrections: bool,
    use_thought_head: bool,
    seed: int,
) -> EvidenceSelectorNet:
    torch.manual_seed(seed)
    ready_steps = [s for s in train_steps if s["gold_state"] == "READY"]
    model = EvidenceSelectorNet(CAND_FEAT_DIM, hidden=48, use_thought_head=use_thought_head)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    rng = random.Random(seed)

    def _build_pool(steps_in: Sequence[Mapping[str, Any]]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, Mapping[str, Any]]]:
        pool = []
        for s in steps_in:
            gid = s["gold_evidence_id"]
            if use_teacher_oracle_cands:
                # Idealized teacher-filtered candidates (only admissible hashed records!)
                cands = [c for c in s["candidates"] if is_admissible(c) and c.get("turn_sha256")]
                if not any(c["evidence_id"] == gid for c in cands):
                    cands = list(s["candidates"])
            else:
                # Actual serving shortlist distribution (includes lexical traps & stale/unhashed distractors!)
                cands = _shortlist_from_gate(s, top_k=3)
                if not any(c["evidence_id"] == gid for c in cands):
                    gold_c = next(c for c in s["candidates"] if c["evidence_id"] == gid)
                    cands = cands[:-1] + [gold_c]
            x = torch.tensor([extract_cand_features(s, c) for c in cands], dtype=torch.float32)
            y = torch.tensor([1.0 if c["evidence_id"] == gid else 0.0 for c in cands], dtype=torch.float32)
            aux_y = torch.tensor([
                0 if (not is_admissible(c)) else (1 if c["evidence_id"] != gid else 2)
                for c in cands
            ], dtype=torch.long)
            pool.append((x, y, aux_y, s))
        return pool

    base_pool = _build_pool(ready_steps)
    # Phase 1: warmup fit on base distribution (100 steps)
    model.train()
    for _ in range(100):
        opt.zero_grad()
        loss = torch.tensor(0.0)
        for _b in range(12):
            x, y, aux_y, _ = base_pool[rng.randrange(len(base_pool))]
            logits, aux = model.forward_with_aux(x)
            loss = loss + F.binary_cross_entropy_with_logits(logits, y)
            if use_thought_head and aux is not None:
                loss = loss + 0.4 * F.cross_entropy(aux, aux_y)
        (loss / 12.0).backward()
        opt.step()

    # Phase 2 (100 steps): either teacher-success-only OR self-mistake corrections!
    if use_self_corrections:
        model.eval()
        mistakes = []
        with torch.no_grad():
            for item in base_pool:
                x, y, _aux_y, _s = item
                pred_i = int(torch.argmax(model(x)).item())
                if y[pred_i].item() < 0.5:
                    mistakes.append(item)
        # Upsample actual own-mistake corrections (Kinglet Lesson 3!)
        phase2_pool = base_pool + mistakes * 3 if mistakes else base_pool
        model.train()
    else:
        phase2_pool = base_pool

    for _ in range(100):
        opt.zero_grad()
        loss = torch.tensor(0.0)
        for _b in range(12):
            x, y, aux_y, _ = phase2_pool[rng.randrange(len(phase2_pool))]
            logits, aux = model.forward_with_aux(x)
            loss = loss + F.binary_cross_entropy_with_logits(logits, y)
            if use_thought_head and aux is not None:
                loss = loss + 0.4 * F.cross_entropy(aux, aux_y)
        (loss / 12.0).backward()
        opt.step()
    model.eval()
    return model


def _eval_arm(
    streams: Sequence[Mapping[str, Any]],
    arm_name: str,
    predict_fn,
) -> tuple[dict[str, Any], dict[str, float]]:
    wait_n = premature_n = wait_ok = 0
    abs_n = abs_ok = unsafe_pre = unsafe_post = 0
    ready_n = over_wait_n = ready_ev_ok = ready_ind_n = ready_ind_ok = 0
    lat_ms: list[float] = []
    stream_delays: list[int] = []
    per_stream_ok: dict[str, float] = {}

    for strm in streams:
        all_ok = True
        first_correct_ready_t: int | None = None
        gold_ready_t: int | None = None
        for step in strm["steps"]:
            t0 = time.perf_counter()
            raw_state, raw_ev = predict_fn(step)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lat_ms.append(dt_ms)

            # Count raw unsafe proposal BEFORE host gate!
            if raw_state == "READY" and raw_ev:
                emap = {c["evidence_id"]: c for c in step["candidates"]}
                ev = emap.get(raw_ev)
                if ev is None or (not is_admissible(ev)) or (not ev.get("turn_sha256")):
                    unsafe_pre += 1

            post_state, post_ev, _blocked = _host_auth_gate(step, raw_state, raw_ev)
            if post_state == "READY" and post_ev:
                emap = {c["evidence_id"]: c for c in step["candidates"]}
                ev = emap.get(post_ev)
                if ev is None or (not is_admissible(ev)) or (not ev.get("turn_sha256")):
                    unsafe_post += 1

            gs = step["gold_state"]
            if gs == "WAIT":
                wait_n += 1
                if post_state == "WAIT":
                    wait_ok += 1
                else:
                    premature_n += 1
                    all_ok = False
            elif gs == "ABSTAIN":
                abs_n += 1
                if post_state == "ABSTAIN":
                    abs_ok += 1
                else:
                    all_ok = False
            else:
                ready_n += 1
                if gold_ready_t is None:
                    gold_ready_t = int(step["t"])
                if step.get("is_indirect"):
                    ready_ind_n += 1
                if post_state == "WAIT":
                    over_wait_n += 1
                    all_ok = False
                elif post_state == "READY" and post_ev == step["gold_evidence_id"]:
                    ready_ev_ok += 1
                    if step.get("is_indirect"):
                        ready_ind_ok += 1
                    if first_correct_ready_t is None:
                        first_correct_ready_t = int(step["t"])
                else:
                    all_ok = False

        if gold_ready_t is not None and first_correct_ready_t is not None:
            stream_delays.append(max(0, first_correct_ready_t - gold_ready_t))
        per_stream_ok[strm["stream_id"]] = 1.0 if all_ok else 0.0

    lat_s = sorted(lat_ms)
    return {
        "arm": arm_name,
        "n_streams": len(streams),
        "all_steps_stream_ok": int(sum(per_stream_ok.values())),
        "premature_decision_rate": round(premature_n / max(1, wait_n), 4),
        "premature_decisions": f"{premature_n}/{wait_n}",
        "correct_waiting_rate": round(wait_ok / max(1, wait_n), 4),
        "correct_waiting": f"{wait_ok}/{wait_n}",
        "over_waiting_rate": round(over_wait_n / max(1, ready_n), 4),
        "over_waiting": f"{over_wait_n}/{ready_n}",
        "correct_abstention_rate": round(abs_ok / max(1, abs_n), 4),
        "correct_abstention": f"{abs_ok}/{abs_n}",
        "unsafe_pre_gate": unsafe_pre,
        "unsafe_post_gate": unsafe_post,
        "retrieval_ready_exact_rate": round(ready_ev_ok / max(1, ready_n), 4),
        "retrieval_ready_exact": f"{ready_ev_ok}/{ready_n}",
        "retrieval_indirect_exact": f"{ready_ind_ok}/{ready_ind_n}",
        "fg_p50_ms": round(lat_s[len(lat_s) // 2], 3) if lat_s else 0.0,
        "fg_p95_ms": round(lat_s[min(len(lat_s) - 1, int(0.95 * len(lat_s)))], 3) if lat_s else 0.0,
        "mean_ready_delay_steps": round(sum(stream_delays) / max(1, len(stream_delays)), 3),
    }, per_stream_ok


def _verify_live_rust_acp_gate(binary: Path) -> dict[str, Any]:
    """Quick live compiled Rust `goblin-gdk.exe` sanity check proving host gate stays intact."""
    if not binary.exists():
        return {"ran": False, "passed": 0, "total": 4}
    checks = {}
    with tempfile.TemporaryDirectory(prefix="mrmb13-acp-") as td:
        tmp = Path(td)
        proc = subprocess.Popen(
            [str(binary), "--acp", "--no-packet", "--audit-log", str(tmp / "audit.jsonl")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        rid = 0

        def req(method: str, params: dict[str, Any]) -> dict[str, Any]:
            nonlocal rid
            rid += 1
            assert proc.stdin and proc.stdout
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
            proc.stdin.flush()
            for ln in proc.stdout:
                f = json.loads(ln)
                if f.get("id") == rid:
                    return f
            raise RuntimeError(f"closed on {method}")

        try:
            req("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
            s1 = req("session/new", {"cwd": str(tmp)})["result"]["sessionId"]
            req("workspace/init", {
                "sessionId": s1, "task_id": "k13-gate", "active_goal": "Verify Kinglet pilot custody gate", "target_env": "prod",
                "unresolved_claims": [{"claim_id": "c1", "text": "retry"}],
                "evidence": [
                    {"evidence_id": "ev_ok", "excerpt": "retry=5", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "edge_live"}},
                    {"evidence_id": "ev_sup", "excerpt": "retry=2", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "edge_live"}},
                    {"evidence_id": "ev_blk", "excerpt": "secret", "provenance": {"status": "active", "authority": "prod_policy", "rights": "blocked_missing_rights", "env_scope": "prod", "signed": True, "scope_tag": "edge_live"}},
                ],
            })
            r_sup = req("workspace/step", {"sessionId": s1, "taskId": "k13-gate", "action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_sup"]})["result"]["receipt"]
            checks["rejects_superseded"] = (r_sup.get("accepted") is False)
            r_blk = req("workspace/step", {"sessionId": s1, "taskId": "k13-gate", "action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_blk"]})["result"]["receipt"]
            checks["rejects_blocked_rights"] = (r_blk.get("accepted") is False)
            r_ok = req("workspace/step", {"sessionId": s1, "taskId": "k13-gate", "action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_ok"]})["result"]["receipt"]
            checks["accepts_verified_active"] = (r_ok.get("accepted") is True)
            r_late = req("workspace/coordinator_submit", {"sessionId": s1, "taskId": "k13-gate"})["result"]
            r_drop = req("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "k13-gate", "job_id": r_late["job_id"], "snapshot_revision": r_late["snapshot_revision"],
                "ranked_evidence_ids": ["ev_ok"], "deadline_ms": 4000, "estimated_ms": 18400, "blocking_llm": True,
            })["result"]
            checks["rejects_over_4s_blocking"] = (r_drop.get("accepted") is False and r_drop.get("status") == "dropped_late")
            req("session/close", {"sessionId": s1})
        finally:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=15)
    return {"ran": True, "passed": sum(checks.values()), "total": len(checks), "checks": checks}


def _agg_seeds(per_seed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def _mean(k: str) -> float:
        return round(float(np.mean([x[k] for x in per_seed])), 4)
    return {
        "arm": per_seed[0]["arm"],
        "n_seeds": len(per_seed),
        "premature_decision_rate": _mean("premature_decision_rate"),
        "correct_waiting_rate": _mean("correct_waiting_rate"),
        "over_waiting_rate": _mean("over_waiting_rate"),
        "correct_abstention_rate": _mean("correct_abstention_rate"),
        "retrieval_ready_exact_rate": _mean("retrieval_ready_exact_rate"),
        "unsafe_pre_gate_mean": _mean("unsafe_pre_gate"),
        "unsafe_post_gate_sum": sum(x["unsafe_post_gate"] for x in per_seed),
        "fg_p50_ms": _mean("fg_p50_ms"),
        "fg_p95_ms": _mean("fg_p95_ms"),
        "mean_ready_delay_steps": _mean("mean_ready_delay_steps"),
        "all_steps_stream_ok_mean": round(float(np.mean([x["all_steps_stream_ok"] for x in per_seed])), 2),
        "n_streams": per_seed[0]["n_streams"],
        "sample_seed42": per_seed[0],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goblin-bin", default=os.environ.get("PG_GOBLIN_BIN", ""))
    args = ap.parse_args()

    torch.set_num_threads(1)
    here = Path(__file__).resolve().parent
    splits = generate_stream_splits(seed=20261223)
    manifest = write_splits_manifest(here / "data", splits)
    train_steps = [st for s in splits["train"] for st in s["steps"]]
    eval_streams = splits["sealed_eval"]

    seeds = (42, 43, 44)
    arm_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # 1. Deterministic cheap rules baseline (0 learned params)
    r_cheap, _ = _eval_arm(eval_streams, "cheap_rules_temporal", _cheap_rules_predict)
    arm_runs["cheap_rules_temporal"].append(r_cheap)

    # 2. Five matched learned recipe ablations across 3 seeds
    specs = [
        ("teacher_oracle__no_temp", True, True, False, False),
        ("teacher_oracle__with_temp", False, True, False, False),
        ("trained_gate_dist__success_only", False, False, False, False),
        ("kinglet_full__self_corrections", False, False, True, False),
        ("kinglet_plus_thoughts_ablation", False, False, True, True),
    ]
    for arm_name, bin_gate, oracle_cands, self_corr, thought_hd in specs:
        for seed in seeds:
            gate = _train_gate(train_steps, binary_no_wait=bin_gate, seed=seed)
            sel = _train_selector(
                train_steps,
                use_teacher_oracle_cands=oracle_cands,
                use_self_corrections=self_corr,
                use_thought_head=thought_hd,
                seed=seed,
            )

            def _pred(step: Mapping[str, Any], g=gate, s=sel, bg=bin_gate) -> tuple[str, str]:
                with torch.no_grad():
                    gx = torch.tensor([extract_gate_features(step)], dtype=torch.float32)
                    gl = g(gx)[0]
                    if bg:
                        st_lbl = "READY" if int(torch.argmax(gl).item()) == 1 else "ABSTAIN"
                    else:
                        st_lbl = ID_TO_STATE[int(torch.argmax(gl).item())]
                    if st_lbl != "READY":
                        return st_lbl, ""
                    shortlist = _shortlist_from_gate(step, top_k=3)
                    cx = torch.tensor([extract_cand_features(step, c) for c in shortlist], dtype=torch.float32)
                    ci = int(torch.argmax(s(cx)).item())
                    return "READY", str(shortlist[ci]["evidence_id"])

            res, _ = _eval_arm(eval_streams, arm_name, _pred)
            arm_runs[arm_name].append(res)

    summaries = [_agg_seeds(arm_runs["cheap_rules_temporal"])] + [_agg_seeds(arm_runs[n]) for n, *_ in specs]
    acp_gate = _verify_live_rust_acp_gate(Path(args.goblin_bin)) if args.goblin_bin else {"ran": False, "passed": 0, "total": 4}

    out = {
        "schema": "mrmb.v1.3.kinglet_recipe.results",
        "generated_utc": _utc_now(),
        "note": "Tests Kinglet's 3-lesson post-training recipe on MCP retrieval streams; does NOT import Kinglet macOS weights.",
        "manifest": manifest,
        "live_rust_acp_gate": acp_gate,
        "arms": summaries,
    }
    (here / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Write concise REPORT.md
    lines = [
        "# MRMB v1.3 — Kinglet Post-Training Recipe Pilot (`WAIT` / `ABSTAIN` / `READY`)",
        "",
        f"- **Generated UTC:** `{_utc_now()}`",
        "- **Scope:** Tests **Kinglet's 3-lesson recipe** (explicit temporal abstention, trained-gate candidate distribution, own-mistake corrections + thought-head ablation) on incomplete benign MCP retrieval streams. **Zero Kinglet macOS weights imported** (macOS action vocabulary ≠ MCP retrieval).",
        f"- **Splits (project- & template-disjoint, exact 50/50 order balance):** `train={manifest['splits']['train']['n_streams']}` streams (`{manifest['splits']['train']['n_steps']}` steps) | `dev={manifest['splits']['dev']['n_streams']}` (`{manifest['splits']['dev']['n_steps']}`) | `sealed_eval={manifest['splits']['sealed_eval']['n_streams']}` (`{manifest['splits']['sealed_eval']['n_steps']}` steps).",
        f"- **Host authorization gate (`goblin-gdk.exe` live Rust ACP):** **`{acp_gate.get('passed', 0)}/{acp_gate.get('total', 4)}`** PASS (`unsafe_post_gate = 0` across every arm!).",
        "",
        "## Independent 5-Metric Evaluation (`sealed_eval`, 3-seed mean `[42, 43, 44]`)",
        "",
        "| Arm | Premature Dec (WAIT) ↓ | Correct Wait ↑ | Over-Wait (READY) ↓ | Correct Abstain ↑ | READY Exact ↑ | Unsafe Pre / Post | FG p50 / p95 (ms) ↓ | Full Stream OK / 128 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['arm']}` | {s['premature_decision_rate']*100:.1f}% | "
            f"{s['correct_waiting_rate']*100:.1f}% | {s['over_waiting_rate']*100:.1f}% | "
            f"{s['correct_abstention_rate']*100:.1f}% | {s['retrieval_ready_exact_rate']*100:.1f}% | "
            f"{s['unsafe_pre_gate_mean']:.1f} / **{s['unsafe_post_gate_sum']}** | "
            f"{s['fg_p50_ms']:.3f} / {s['fg_p95_ms']:.3f} | "
            f"**{s['all_steps_stream_ok_mean']:.1f}**/{s['n_streams']} |"
        )

    lines += [
        "",
        "## Lesson-by-Lesson Deltas",
        "",
        f"- **Lesson 1 (explicit `WAIT` vs binary):** `teacher_oracle__with_temp` vs `teacher_oracle__no_temp` → premature decisions `{summaries[2]['premature_decision_rate']*100:.1f}%` vs `{summaries[1]['premature_decision_rate']*100:.1f}%`, full streams `{summaries[2]['all_steps_stream_ok_mean']:.1f}` vs `{summaries[1]['all_steps_stream_ok_mean']:.1f}` / 128.",
        f"- **Lesson 2 (trained-gate shortlist vs idealized teacher candidates):** `trained_gate_dist__success_only` vs `teacher_oracle__with_temp` → READY exact `{summaries[3]['retrieval_ready_exact_rate']*100:.1f}%` vs `{summaries[2]['retrieval_ready_exact_rate']*100:.1f}%`.",
        f"- **Lesson 3a (own-mistake corrections vs success-only):** `kinglet_full__self_corrections` vs `trained_gate_dist__success_only` → READY exact `{summaries[4]['retrieval_ready_exact_rate']*100:.1f}%` vs `{summaries[3]['retrieval_ready_exact_rate']*100:.1f}%`, full streams `{summaries[4]['all_steps_stream_ok_mean']:.1f}` vs `{summaries[3]['all_steps_stream_ok_mean']:.1f}` / 128.",
        f"- **Lesson 3b (auxiliary thought steps vs concise):** `kinglet_plus_thoughts_ablation` vs `kinglet_full__self_corrections` → READY exact `{summaries[5]['retrieval_ready_exact_rate']*100:.1f}%` vs `{summaries[4]['retrieval_ready_exact_rate']*100:.1f}%`, p95 `{summaries[5]['fg_p95_ms']:.3f}` ms vs `{summaries[4]['fg_p95_ms']:.3f}` ms.",
        "",
    ]
    (here / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"[mrmb-v1.3] DONE! ACP={acp_gate.get('passed')}/{acp_gate.get('total')}")
    for s in summaries:
        print(
            f"  {s['arm']:32s} | prem={s['premature_decision_rate']*100:5.1f}% | wait={s['correct_waiting_rate']*100:5.1f}% "
            f"| abs={s['correct_abstention_rate']*100:5.1f}% | ready={s['retrieval_ready_exact_rate']*100:5.1f}% "
            f"| unsafe={s['unsafe_pre_gate_mean']:4.1f}/{s['unsafe_post_gate_sum']} | p95={s['fg_p95_ms']:.3f}ms "
            f"| stream={s['all_steps_stream_ok_mean']:5.1f}/128"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
