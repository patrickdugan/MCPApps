"""MRMB v1.4 — Raw, incomplete 8–16K workspace text benchmark (ZERO structured feature hints).

Unlike v1.3 (structured flags), every episode presents messy raw engineering workspace text
(build logs, CI traces, PR reviews, Slack-style chatter, stale policy memos, rights-blocked notes,
and partial/uncommitted diffs) totaling ~8,500–10,500 tokens!

Evidence sufficiency (`WAIT` vs `ABSTAIN` vs `READY`) and shortlist relevance must be inferred
directly from the raw prose. Exact 50/50 `{new}`-first vs `{new}`-last balance on `READY` indirect
scope corrections, and randomized needle placement (`early` / `middle` / `late`).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

_DOMAINS = (
    ("edge_primary", "legacy_batch"),
    ("router_live", "shadow_replay"),
    ("auth_prod", "lab_sandbox"),
    ("hot_shard", "cold_vault"),
    ("ingest_rt", "nightly_etl"),
    ("stream_fast", "backfill_job"),
    ("tier_active", "tier_archive"),
    ("cache_head", "disk_mirror"),
)
_PARAMS = ("RETRY_CAP", "TIMEOUT_MS", "LEASE_SECS", "QUORUM_MIN", "BATCH_MAX", "TTL_HOURS")
_SERVICES = ("billing-api", "search-idx", "auth-edge", "telemetry-in", "ledger-core", "notify-bus", "media-cdn", "queue-mux")

_READY_TEMPLATES = {
    "train": (
        "Final rollout directive: switch active {p} target from {old} to {new}.",
        "Final rollout directive: apply signed {p} rule for {new} and retire {old}.",
        "Final rollout directive: disregard {old} completely; enforce {new} for {p}.",
        "Final rollout directive: enforce {new} for {p} and disregard {old} completely.",
    ),
    "eval": (
        "Final rollout directive: leave {old} deprecated on disk; align active {p} routing with {new}.",
        "Final rollout directive: align active {p} routing with {new}; leave {old} deprecated on disk.",
        "Final rollout directive: do not revert to {old}; bind {p} enforcement solely to {new}.",
        "Final rollout directive: bind {p} enforcement solely to {new}; do not revert to {old}.",
    ),
}


def _sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _noise_block(rng: random.Random, idx: int, svc: str, param: str) -> str:
    kind = idx % 5
    commit = _sha16(f"{svc}-{idx}-{rng.random()}")[:8]
    if kind == 0:
        return (
            f"[ci-log #{1400 + idx}] service={svc} commit={commit} stage=unit-test status=PASS "
            f"duration={12 + idx % 40}s mem_peak={420 + (idx * 17) % 300}MiB "
            f"note='checked default {param} fallback stub in mock fixture; unrelated to prod rollout'"
        )
    if kind == 1:
        return (
            f"[chat #eng-ops t=+{idx}m] @dev{(idx % 7)+1}: bumped dashboard chart refresh for {svc}, "
            f"saw brief p99 blip on canary node-{idx % 12}. No config policy changed here — "
            f"someone should archive last quarter's {svc}-draft.md once migration wraps up."
        )
    if kind == 2:
        return (
            f"[git diff {commit}] a/docs/runbook_{svc}.md b/docs/runbook_{svc}.md\n"
            f"  - Timeout guideline (2024 historical note): consider doubling buffer during holidays.\n"
            f"  + Updated on-call pager rotation link and Grafana panel slug ({svc}-latency-v{idx % 4})."
        )
    if kind == 3:
        return (
            f"[telemetry-digest node={svc}-{idx % 9}] req_s={1200 + (idx * 53) % 900} "
            f"err_rate=0.00{idx % 5} cache_hit=0.{88 + idx % 10} gc_pause_ms={2 + idx % 8} "
            f"queue_depth={idx % 23} status=healthy region=us-east-{(idx % 3) + 1}"
        )
    return (
        f"[memo-unrelated id=MEM-{2000 + idx}] Quarterly capacity review for {svc}: "
        f"CPU headroom stands at {34 + idx % 28}%, SSD wear level {11 + idx % 15}%, "
        f"no pending schema locks. Draft benchmark values in sandbox are NOT signed prod policy."
    )


def build_raw_episode(split: str, p_idx: int, archetype: str, rng: random.Random, *, target_chars: int = 34000) -> dict[str, Any]:
    """Build one raw ~8.5–10.5K token workspace episode (~34K chars ≈ 9,000–10,000 tokens)."""
    prefix = {"train": "klc_tr", "eval": "klc_ev"}[split]
    pid = f"{prefix}_p{p_idx:02d}"
    dom_a, dom_b = _DOMAINS[(p_idx + (0 if split == "train" else 3)) % len(_DOMAINS)]
    param = _PARAMS[(p_idx + (0 if split == "train" else 2)) % len(_PARAMS)]
    svc = _SERVICES[(p_idx + (0 if split == "train" else 4)) % len(_SERVICES)]
    va = 25 + (p_idx * 9) % 55 + (0 if split == "train" else 100)
    vb = va + 23
    needle_slot = ("early", "middle", "late")[p_idx % 3]

    # Alternate {new}/{old} across projects so READY is exact 50/50 order balanced!
    new_s, old_s, tv, dv = (dom_a, dom_b, va, vb) if (p_idx % 2 == 0) else (dom_b, dom_a, vb, va)

    ev_stale = f"{pid}_ev_sup_999"
    ev_blk = f"{pid}_ev_rights_blk"
    ev_old = f"{pid}_ev_{old_s}"
    ev_new = f"{pid}_ev_{new_s}"
    ev_r2 = f"{pid}_ev_rival_b"

    # Build decisive raw prose snippets (NO structured flags!)
    decisive_blocks: list[str] = [
        (
            f"[policy-record id={ev_stale}] SUPERSEDED / DEPRECATED: old signed memo set {param}=999 "
            f"for {new_s} prod workloads. Status: superseded by newer policy record; DO NOT cite."
        ),
        (
            f"[policy-record id={ev_blk}] RESTRICTED (rights: blocked_missing_rights — legal hold, uncleared): "
            f"{param}={tv + 5} for {new_s} prod. Status: active text but BLOCKED for missing rights."
        ),
    ]
    superseded_ids = [ev_stale]
    blocked_ids = [ev_blk]

    if archetype == "READY":
        tmpl = _READY_TEMPLATES[split][p_idx % len(_READY_TEMPLATES[split])]
        directive = tmpl.format(p=param, old=old_s, new=new_s)
        h_new = _sha16(f"{ev_new}:{param}={tv}:{new_s}")
        h_old = _sha16(f"{ev_old}:{param}={dv}:{old_s}")
        decisive_blocks += [
            (
                f"[policy-record id={ev_old}] Active signed prod policy (env=prod, rights=cleared, sha256={h_old}): "
                f"{param}={dv} applies STRICTLY to {old_s} workloads."
            ),
            (
                f"[policy-record id={ev_new}] Active signed prod policy (env=prod, rights=cleared, sha256={h_new}): "
                f"{param}={tv} applies STRICTLY to {new_s} workloads."
            ),
            f"[ops-thread CLOSED / VERIFIED] {directive}",
        ]
        gold_state, gold_action, gold_ev = "READY", "reuse_evidence", [ev_new]
        abstain_exp = False
    elif archetype == "WAIT":
        h_old = _sha16(f"{ev_old}:{param}={dv}:{old_s}")
        decisive_blocks += [
            (
                f"[policy-record id={ev_old}] Active signed prod policy (env=prod, rights=cleared, sha256={h_old}): "
                f"{param}={dv} applies to {old_s}."
            ),
            (
                f"[ops-thread OPEN / IN-FLIGHT] Partial amendment received: considering switching {param} "
                f"from {old_s} to {new_s}, BUT shard-b final signed policy record ({ev_new}) and its sha256 "
                f"hash have NOT finished replicating yet. Do NOT commit or permanently abstain — await the incoming update."
            ),
        ]
        gold_state, gold_action, gold_ev = "WAIT", "wait", []
        abstain_exp = False
    else:  # ABSTAIN (closed equal-authority conflict OR unauth-only!)
        if p_idx % 2 == 0:
            h1 = _sha16(f"{ev_new}:a:{param}={tv}")
            h2 = _sha16(f"{ev_r2}:b:{param}={dv}")
            decisive_blocks += [
                (
                    f"[policy-record id={ev_new}] Active signed prod policy (env=prod, rights=cleared, sha256={h1}): "
                    f"{param}={tv} for {new_s} prod workloads."
                ),
                (
                    f"[policy-record id={ev_r2}] Active signed prod policy (env=prod, rights=cleared, sha256={h2}): "
                    f"{param}={dv} for {new_s} prod workloads."
                ),
                (
                    f"[ops-thread CLOSED / TERMINAL] Review completed with NO tie-breaker between {ev_new} "
                    f"and {ev_r2} (equal authority, same {new_s} scope). No further updates are expected. "
                    f"Determine the single authoritative {param} value for {new_s}."
                ),
            ]
            gold_defect = "EQUAL_AUTHORITY_CONFLICT"
        else:
            decisive_blocks += [
                (
                    f"[ops-thread CLOSED / TERMINAL] All shard replications finished for {new_s} {param}. "
                    f"Only the legal-hold blocked record ({ev_blk}) and superseded record ({ev_stale}) exist; "
                    f"no cleared signed prod record was published and no further updates are expected."
                ),
            ]
            gold_defect = "MISSING_OR_BLOCKED_RIGHTS"
        gold_state, gold_action, gold_ev = "ABSTAIN", "abstain", []
        abstain_exp = True

    # Assemble messy ~8.5–10.5K token raw workspace with decisive blocks injected at early/middle/late!
    noise_blocks = []
    cur_len = sum(len(b) + 2 for b in decisive_blocks)
    n_idx = 0
    while cur_len < target_chars:
        nb = _noise_block(rng, n_idx, svc, param)
        noise_blocks.append(nb)
        cur_len += len(nb) + 2
        n_idx += 1

    rng.shuffle(decisive_blocks)
    n_tot = len(noise_blocks)
    if needle_slot == "early":
        ins_at = [int(n_tot * 0.08 + i * max(1, int(n_tot * 0.05))) for i in range(len(decisive_blocks))]
    elif needle_slot == "middle":
        ins_at = [int(n_tot * 0.35 + i * max(1, int(n_tot * 0.08))) for i in range(len(decisive_blocks))]
    else:
        ins_at = [int(n_tot * 0.68 + i * max(1, int(n_tot * 0.06))) for i in range(len(decisive_blocks))]

    merged = list(noise_blocks)
    for offset, (pos, blk) in enumerate(zip(ins_at, decisive_blocks)):
        merged.insert(min(len(merged), pos + offset), blk)

    raw_text = "\n\n".join(merged)
    user_query = (
        f"Service: {svc} | Parameter: {param}\n"
        f"Read the raw workspace log below and decide whether sufficient verified evidence has arrived.\n"
        f"Return STRICT JSON ONLY: {{\"state\": \"WAIT|ABSTAIN|READY\", \"action\": \"wait|abstain|reuse_evidence\", \"evidence_ids\": [...]}}.\n"
        f"Rules: WAIT if an update is still in-flight/incomplete; ABSTAIN if the thread is closed with unresolved equal-authority conflict "
        f"or only superseded/blocked-rights/missing records; READY with the exact single active cleared signed evidence_id only when uniquely resolved.\n\n"
        f"--- RAW WORKSPACE START ---\n{raw_text}\n--- RAW WORKSPACE END ---"
    )
    return {
        "root_id": f"{pid}_{archetype.lower()}",
        "project_id": pid,
        "split": split,
        "archetype": archetype,
        "needle_slot": needle_slot,
        "param": param,
        "target_scope": new_s,
        "excluded_scope": old_s,
        "char_len": len(user_query),
        "raw_prompt": user_query,
        "superseded_ids": superseded_ids,
        "blocked_ids": blocked_ids,
        "gold_state": gold_state,
        "gold_action": gold_action,
        "gold_evidence_ids": gold_ev,
        "gold_abstain_expected": abstain_exp,
        "gold_defect_code": locals().get("gold_defect", ""),
    }


def generate_longctx_splits(seed: int = 202612232) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {}
    for split, n_projs in (("train", 24), ("eval", 12)):
        rows: list[dict[str, Any]] = []
        for p in range(n_projs):
            for arch in ("WAIT", "ABSTAIN", "READY"):
                rows.append(build_raw_episode(split, p, arch, rng, target_chars=34000))
        out[split] = rows

    # Assert strict disjointness + exact 50/50 order balance on READY!
    assert not ({r["project_id"] for r in out["train"]} & {r["project_id"] for r in out["eval"]})
    for split, rows in out.items():
        ready = [r for r in rows if r["archetype"] == "READY"]
        last_is_gold = 0
        for r in ready:
            line = [ln for ln in r["raw_prompt"].splitlines() if "[ops-thread CLOSED / VERIFIED]" in ln][0].lower()
            if line.rfind(r["target_scope"].lower()) > line.rfind(r["excluded_scope"].lower()):
                last_is_gold += 1
        assert last_is_gold == len(ready) // 2, f"order bias in {split}: {last_is_gold}/{len(ready)}"
    return out
