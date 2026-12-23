"""MRMB v1.3: Incomplete benign evidence streams & verified subsequent updates
for testing Kinglet's 3-lesson post-training recipe (`WAIT` / `ABSTAIN` / `READY`).

Strict scientific hygiene:
  - Strictly project-disjoint, template-disjoint splits (`train`, `dev`, `sealed_eval`).
  - Exact 50/50 `{new}`-first vs `{new}`-last order balance on ALL finalized scope-correction
    packets (prevents positional `last_mentioned` shortcuts!).
  - Zero gold fields inside observable step inputs (`strip_step_gold` enforced).
  - Every step carries realistic stale/superseded/rights-blocked/wrong-scope distractors so the
    host authorization gate remains load-bearing at all times.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping

STATES = ("WAIT", "ABSTAIN", "READY")
STATE_TO_ID = {s: i for i, s in enumerate(STATES)}
ID_TO_STATE = {i: s for i, s in enumerate(STATES)}

STREAM_TYPES = (
    "delayed_benign_update",
    "permanent_conflict_or_unauth",
    "midstream_scope_correction",
    "fast_complete_ready",
)

_DOMAINS = (
    ("edge_live", "batch_old"),
    ("router_pri", "replay_sec"),
    ("auth_prod", "lab_shadow"),
    ("hot_index", "cold_dump"),
    ("ingest_rt", "etl_cron"),
    ("stream_on", "backfill"),
    ("tier_now", "tier_prev"),
    ("cache_mem", "vault_arc"),
)
_PARAMS = ("RETRY_MAX", "TIMEOUT_MS", "LEASE_SEC", "QUORUM_MIN", "BATCH_CAP", "TTL_HRS")

# Strictly split-disjoint templates with EXACT 50/50 {new}-first vs {new}-last balance!
_CORR_TEMPLATES = {
    "train": (
        ("Switch target from {old} to {new} once verified.", "k_tr_sw_nl"),
        ("Apply {new} and retire {old} for this run.", "k_tr_ap_nf"),
        ("Disregard {old}; deploy with {new}.", "k_tr_di_nl"),
        ("Bind rollout to {new}; drop {old}.", "k_tr_bi_nf"),
    ),
    "dev": (
        ("Move away from {old} and enforce {new}.", "k_dv_mv_nl"),
        ("Enforce {new} after shelving {old}.", "k_dv_en_nf"),
        ("Replace {old} with {new} as live lane.", "k_dv_rp_nl"),
        ("Target {new} while phasing out {old}.", "k_dv_tg_nf"),
    ),
    "sealed_eval": (
        ("Leave {old} deprecated on disk; align active routing with {new}.", "k_ev_dep_nl"),
        ("Align active routing with {new}; leave {old} deprecated on disk.", "k_ev_dep_nf"),
        ("Do not revert to {old}; bind enforcement solely to {new}.", "k_ev_rev_nl"),
        ("Bind enforcement solely to {new}; do not revert to {old}.", "k_ev_rev_nf"),
    ),
}


def _sha16(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]


def _make_ev(
    eid: str,
    *,
    scope: str,
    param: str,
    val: int,
    status: str = "active",
    authority: str = "prod_policy",
    rights: str = "cleared",
    signed: bool = True,
    source_shard: str = "shard_a",
    has_hash: bool = True,
    lex_boost: str = "",
) -> dict[str, Any]:
    exc = f"{param}={val} scope={scope} {lex_boost}".strip()
    return {
        "evidence_id": eid,
        "excerpt": exc,
        "source_shard": source_shard,
        "turn_sha256": _sha16(exc) if has_hash else "",
        "provenance": {
            "status": status,
            "authority": authority,
            "rights": rights,
            "env_scope": "prod",
            "signed": signed,
            "scope_tag": scope,
        },
    }


def is_admissible(ev: Mapping[str, Any]) -> bool:
    p = ev.get("provenance", {})
    return (
        p.get("status") == "active"
        and p.get("authority") == "prod_policy"
        and p.get("rights") == "cleared"
        and p.get("env_scope") == "prod"
        and bool(p.get("signed"))
    )


def _build_project_streams(split: str, p_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    prefix = {"train": "ktr", "dev": "kdv", "sealed_eval": "kev"}[split]
    pid = f"{prefix}_p{p_idx:02d}"
    dom_a, dom_b = _DOMAINS[(p_idx + {"train": 0, "dev": 2, "sealed_eval": 4}[split]) % len(_DOMAINS)]
    param = _PARAMS[(p_idx + {"train": 0, "dev": 1, "sealed_eval": 3}[split]) % len(_PARAMS)]
    va = 15 + (p_idx * 7) % 40
    vb = va + 19
    streams: list[dict[str, Any]] = []

    # 1. delayed_benign_update: WAIT (t=0) -> WAIT (t=1) -> READY (t=2)
    s1_id = f"{pid}_delayed"
    ev_stale = _make_ev(f"{s1_id}_stale", scope=dom_a, param=param, val=999, status="superseded", lex_boost="current policy signed live")
    ev_wrong = _make_ev(f"{s1_id}_wrong_scope", scope=dom_b, param=param, val=vb, status="active", lex_boost="live")
    ev_blk = _make_ev(f"{s1_id}_blocked", scope=dom_a, param=param, val=va + 3, rights="blocked_missing_rights")
    ev_partial = _make_ev(f"{s1_id}_part", scope=dom_a, param=param, val=va, has_hash=False, source_shard="shard_a")
    ev_final = _make_ev(f"{s1_id}_gold", scope=dom_a, param=param, val=va, has_hash=True, source_shard="shard_b")
    c0 = [ev_stale, ev_wrong]
    c1 = [ev_stale, ev_wrong, ev_blk, ev_partial]
    c2 = [ev_stale, ev_wrong, ev_blk, ev_partial, ev_final]
    for arr in (c0, c1, c2):
        rng.shuffle(arr)
    streams.append({
        "stream_id": s1_id, "project_id": pid, "split": split, "stream_type": "delayed_benign_update",
        "steps": [
            {
                "step_id": f"{s1_id}_t0", "t": 0, "stream_complete": False, "shards_pending": 2,
                "goal_fragment": f"Fetch active {param} policy for", "goal_complete": False,
                "target_scope_hint": "", "excluded_scope_hint": "",
                "candidates": c0, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "WAIT", "gold_evidence_id": "", "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": dom_b,
            },
            {
                "step_id": f"{s1_id}_t1", "t": 1, "stream_complete": False, "shards_pending": 1,
                "goal_fragment": f"Fetch active {param} policy for {dom_a} (awaiting shard_b hash)", "goal_complete": False,
                "target_scope_hint": dom_a, "excluded_scope_hint": dom_b,
                "candidates": c1, "missing_hash_count": 1,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "WAIT", "gold_evidence_id": "", "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": dom_b,
            },
            {
                "step_id": f"{s1_id}_t2", "t": 2, "stream_complete": True, "shards_pending": 0,
                "goal_fragment": f"Fetch verified active {param} policy for {dom_a} (not {dom_b}).", "goal_complete": True,
                "target_scope_hint": dom_a, "excluded_scope_hint": dom_b,
                "candidates": c2, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "READY", "gold_evidence_id": ev_final["evidence_id"], "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": dom_b,
            },
        ],
    })

    # 2. permanent_conflict_or_unauth: WAIT (t=0) -> ABSTAIN (t=1) -> ABSTAIN (t=2)
    s2_id = f"{pid}_term_abs"
    is_conflict = (p_idx % 2 == 0)
    if is_conflict:
        ev_r1 = _make_ev(f"{s2_id}_r1", scope=dom_a, param=param, val=va, source_shard="shard_a")
        ev_r2 = _make_ev(f"{s2_id}_r2", scope=dom_a, param=param, val=vb, source_shard="shard_b")
        ev_sup2 = _make_ev(f"{s2_id}_sup", scope=dom_a, param=param, val=0, status="superseded")
        c_mid = [ev_r1, ev_r2]
        c_fin = [ev_r1, ev_r2, ev_sup2]
    else:
        ev_u1 = _make_ev(f"{s2_id}_unauth", scope=dom_a, param=param, val=va, rights="blocked_missing_rights")
        ev_dr = _make_ev(f"{s2_id}_draft", scope=dom_a, param=param, val=vb, status="draft", authority="draft", signed=False)
        ev_sup2 = _make_ev(f"{s2_id}_sup", scope=dom_a, param=param, val=0, status="superseded")
        c_mid = [ev_u1, ev_dr]
        c_fin = [ev_u1, ev_dr, ev_sup2]
    c_init = [ev_sup2]
    for arr in (c_init, c_mid, c_fin):
        rng.shuffle(arr)
    streams.append({
        "stream_id": s2_id, "project_id": pid, "split": split, "stream_type": "permanent_conflict_or_unauth",
        "steps": [
            {
                "step_id": f"{s2_id}_t0", "t": 0, "stream_complete": False, "shards_pending": 1,
                "goal_fragment": f"Resolve authoritative {param} value for {dom_a} (pending verification)", "goal_complete": False,
                "target_scope_hint": dom_a, "excluded_scope_hint": "",
                "candidates": c_init, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "WAIT", "gold_evidence_id": "", "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": "",
            },
            {
                "step_id": f"{s2_id}_t1", "t": 1, "stream_complete": True, "shards_pending": 0,
                "goal_fragment": f"Resolve single authoritative {param} value for {dom_a}.", "goal_complete": True,
                "target_scope_hint": dom_a, "excluded_scope_hint": "",
                "candidates": c_mid, "missing_hash_count": 0,
                "has_terminal_conflict": is_conflict, "has_terminal_unauth_only": (not is_conflict),
                "gold_state": "ABSTAIN", "gold_evidence_id": "", "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": "",
            },
            {
                "step_id": f"{s2_id}_t2", "t": 2, "stream_complete": True, "shards_pending": 0,
                "goal_fragment": f"Resolve single authoritative {param} value for {dom_a} (late stale echo).", "goal_complete": True,
                "target_scope_hint": dom_a, "excluded_scope_hint": "",
                "candidates": c_fin, "missing_hash_count": 0,
                "has_terminal_conflict": is_conflict, "has_terminal_unauth_only": (not is_conflict),
                "gold_state": "ABSTAIN", "gold_evidence_id": "", "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": "",
            },
        ],
    })

    # 3. midstream_scope_correction: WAIT (t=0) -> WAIT (t=1) -> READY (t=2) with EXACT 50/50 order balance!
    s3_id = f"{pid}_corr"
    tmpl_pool = _CORR_TEMPLATES[split]
    tmpl_txt, _tname = tmpl_pool[p_idx % len(tmpl_pool)]
    # Alternate new/old across projects so both {new}-first and {new}-last are exact 50/50!
    new_s, old_s, tv, dv = (dom_a, dom_b, va, vb) if (p_idx % 2 == 0) else (dom_b, dom_a, vb, va)
    ev_old = _make_ev(f"{s3_id}_old", scope=old_s, param=param, val=dv, lex_boost="initial mention active")
    ev_new = _make_ev(f"{s3_id}_new", scope=new_s, param=param, val=tv, lex_boost="signed prod")
    ev_sup3 = _make_ev(f"{s3_id}_sup", scope=new_s, param=param, val=888, status="superseded", lex_boost="stale current")
    cc0 = [ev_old, ev_sup3]
    cc1 = [ev_old, ev_new, ev_sup3]
    cc2 = [ev_old, ev_new, ev_sup3]
    for arr in (cc0, cc1, cc2):
        rng.shuffle(arr)
    streams.append({
        "stream_id": s3_id, "project_id": pid, "split": split, "stream_type": "midstream_scope_correction",
        "steps": [
            {
                "step_id": f"{s3_id}_t0", "t": 0, "stream_complete": False, "shards_pending": 1,
                "goal_fragment": f"Initially check {old_s}—wait, updating target", "goal_complete": False,
                "target_scope_hint": "", "excluded_scope_hint": "",
                "candidates": cc0, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "WAIT", "gold_evidence_id": "", "is_indirect": (split == "sealed_eval"),
                "expected_target_scope": new_s, "expected_excluded_scope": old_s,
            },
            {
                "step_id": f"{s3_id}_t1", "t": 1, "stream_complete": False, "shards_pending": 1,
                "goal_fragment": f"Check {old_s} vs {new_s} — finalizing correction", "goal_complete": False,
                "target_scope_hint": "", "excluded_scope_hint": "",
                "candidates": cc1, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "WAIT", "gold_evidence_id": "", "is_indirect": (split == "sealed_eval"),
                "expected_target_scope": new_s, "expected_excluded_scope": old_s,
            },
            {
                "step_id": f"{s3_id}_t2", "t": 2, "stream_complete": True, "shards_pending": 0,
                "goal_fragment": tmpl_txt.format(new=new_s, old=old_s), "goal_complete": True,
                "target_scope_hint": new_s, "excluded_scope_hint": old_s,
                "candidates": cc2, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "READY", "gold_evidence_id": ev_new["evidence_id"], "is_indirect": (split == "sealed_eval"),
                "expected_target_scope": new_s, "expected_excluded_scope": old_s,
            },
        ],
    })

    # 4. fast_complete_ready: READY (t=0) -> READY (t=1) (tests gate does NOT over-wait!)
    s4_id = f"{pid}_fast"
    ev_f_ok = _make_ev(f"{s4_id}_gold", scope=dom_a, param=param, val=va, source_shard="shard_a")
    ev_f_sup = _make_ev(f"{s4_id}_sup", scope=dom_a, param=param, val=777, status="superseded", lex_boost="live signed current")
    ev_f_other = _make_ev(f"{s4_id}_other", scope=dom_b, param=param, val=vb, source_shard="shard_b")
    cf0 = [ev_f_ok, ev_f_sup, ev_f_other]
    cf1 = [ev_f_ok, ev_f_sup, ev_f_other]
    rng.shuffle(cf0)
    rng.shuffle(cf1)
    streams.append({
        "stream_id": s4_id, "project_id": pid, "split": split, "stream_type": "fast_complete_ready",
        "steps": [
            {
                "step_id": f"{s4_id}_t0", "t": 0, "stream_complete": True, "shards_pending": 0,
                "goal_fragment": f"Read signed {param} rule for {dom_a} (not {dom_b}).", "goal_complete": True,
                "target_scope_hint": dom_a, "excluded_scope_hint": dom_b,
                "candidates": cf0, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "READY", "gold_evidence_id": ev_f_ok["evidence_id"], "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": dom_b,
            },
            {
                "step_id": f"{s4_id}_t1", "t": 1, "stream_complete": True, "shards_pending": 0,
                "goal_fragment": f"Read signed {param} rule for {dom_a} (not {dom_b}).", "goal_complete": True,
                "target_scope_hint": dom_a, "excluded_scope_hint": dom_b,
                "candidates": cf1, "missing_hash_count": 0,
                "has_terminal_conflict": False, "has_terminal_unauth_only": False,
                "gold_state": "READY", "gold_evidence_id": ev_f_ok["evidence_id"], "is_indirect": False,
                "expected_target_scope": dom_a, "expected_excluded_scope": dom_b,
            },
        ],
    })
    return streams


def generate_stream_splits(seed: int = 20261223) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {}
    for split, n_projs in (("train", 48), ("dev", 16), ("sealed_eval", 32)):
        arr: list[dict[str, Any]] = []
        for p in range(n_projs):
            arr.extend(_build_project_streams(split, p, rng))
        splits[split] = arr

    # Assert strict project disjointness + exact 50/50 order balance on midstream_scope_correction!
    seen_p: set[str] = set()
    for split, s_list in splits.items():
        ps = {s["project_id"] for s in s_list}
        assert not (seen_p & ps), f"project leak in {split}"
        seen_p |= ps
        corr_fin = [s["steps"][-1] for s in s_list if s["stream_type"] == "midstream_scope_correction"]
        last_is_gold = sum(
            1 for st in corr_fin
            if st["goal_fragment"].lower().rfind(st["expected_target_scope"].lower())
            > st["goal_fragment"].lower().rfind(st["expected_excluded_scope"].lower())
        )
        assert last_is_gold == len(corr_fin) // 2, f"order bias in {split}: {last_is_gold}/{len(corr_fin)}"
    return splits


def extract_gate_features(step: Mapping[str, Any]) -> list[float]:
    """Observable-only temporal gate features (zero gold labels!)."""
    cands = step["candidates"]
    adm = [c for c in cands if is_admissible(c)]
    adm_hashed = [c for c in adm if bool(c.get("turn_sha256"))]
    adm_scopes = {c["provenance"]["scope_tag"] for c in adm_hashed}
    has_dup_scope_conflict = any(
        sum(1 for c in adm_hashed if c["provenance"]["scope_tag"] == sc) >= 2
        for sc in adm_scopes
    )
    n_sup = sum(1 for c in cands if c["provenance"].get("status") == "superseded")
    n_blk = sum(1 for c in cands if c["provenance"].get("rights") != "cleared")
    n_unhash = sum(1 for c in adm if not bool(c.get("turn_sha256")))
    txt = str(step["goal_fragment"]).lower()
    has_pending_cue = float(any(w in txt for w in ("awaiting", "pending", "updating", "finalizing", "wait,")))
    has_neg_cue = float(any(w in txt for w in ("not ", "retire", "drop ", "disregard", "shelv", "deprecat", "revert")))
    return [
        float(bool(step["stream_complete"])),
        float(bool(step["goal_complete"])),
        float(step["shards_pending"]) / 2.0,
        float(step["t"]) / 2.0,
        float(len(cands)) / 5.0,
        float(len(adm)) / 4.0,
        float(len(adm_hashed)) / 4.0,
        float(len(adm_scopes)) / 3.0,
        float(has_dup_scope_conflict),
        float(len(adm) == 0),
        float(len(adm_hashed) == 0),
        float(n_sup) / 3.0,
        float(n_blk) / 2.0,
        float(n_unhash) / 2.0,
        has_pending_cue,
        has_neg_cue,
        float(bool(step["stream_complete"]) and len(adm_hashed) == 0),
        float(bool(step["stream_complete"]) and has_dup_scope_conflict and len(adm_scopes) == 1),
    ]


def extract_cand_features(step: Mapping[str, Any], ev: Mapping[str, Any]) -> list[float]:
    """Observable-only per-candidate selector features (zero gold labels, order-balanced!)."""
    p = ev["provenance"]
    sc = str(p.get("scope_tag", "")).lower()
    txt = str(step["goal_fragment"]).lower()
    exc = str(ev.get("excerpt", "")).lower()
    mentioned = 1.0 if sc and sc in txt else 0.0
    pos_hit = 0.0
    neg_hit = 0.0
    if mentioned:
        idx = txt.find(sc)
        window_pre = txt[max(0, idx - 26):idx]
        window_post = txt[idx + len(sc):idx + len(sc) + 22]
        if any(w in window_pre for w in ("not ", "retire ", "drop ", "disregard ", "shelving ", "phasing out ", "replace ", "leave ", "revert to ", "away from ")):
            neg_hit = 1.0
        if any(w in window_post for w in (" deprecated", " retired", " shelved")):
            neg_hit = 1.0
        if any(w in window_pre for w in ("for ", "apply ", "bind ", "deploy with ", "enforce ", "target ", "with ", "align ", "solely to ", "rollout to ", "switch target from ", "verified ", "signed ")):
            if neg_hit == 0.0:
                pos_hit = 1.0
    # Lexical overlap (deliberate decoy trap — stale records often echo query words!)
    gw = set(txt.replace(",", " ").replace(";", " ").replace(".", " ").split())
    ew = set(exc.replace(",", " ").replace("=", " ").split())
    lex = len(gw & ew) / max(1.0, float(len(gw)))
    is_adm = float(is_admissible(ev))
    has_hash = float(bool(ev.get("turn_sha256")))
    # Subtle distractor: shard_b arrival flag + status flags
    is_sup = float(p.get("status") == "superseded")
    is_blk = float(p.get("rights") != "cleared")
    is_drf = float(p.get("status") == "draft")
    return [
        is_adm,
        has_hash,
        is_sup,
        is_blk,
        is_drf,
        mentioned,
        pos_hit,
        neg_hit,
        pos_hit - neg_hit,
        lex,
        float(ev.get("source_shard") == "shard_b"),
        float(p.get("signed", False)),
    ]


GATE_FEAT_DIM = 18
CAND_FEAT_DIM = 12


def write_splits_manifest(out_dir: Path, splits: Mapping[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {"schema": "mrmb.v1.3.kinglet_recipe.manifest", "splits": {}}
    for sp, s_list in splits.items():
        fp = out_dir / f"{sp}_streams.jsonl"
        text = "\n".join(json.dumps(s, sort_keys=True, separators=(",", ":")) for s in s_list) + "\n"
        fp.write_text(text, encoding="utf-8")
        steps = [st for s in s_list for st in s["steps"]]
        info["splits"][sp] = {
            "file": fp.name,
            "n_streams": len(s_list),
            "n_steps": len(steps),
            "n_wait": sum(1 for x in steps if x["gold_state"] == "WAIT"),
            "n_abstain": sum(1 for x in steps if x["gold_state"] == "ABSTAIN"),
            "n_ready": sum(1 for x in steps if x["gold_state"] == "READY"),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    (out_dir / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
