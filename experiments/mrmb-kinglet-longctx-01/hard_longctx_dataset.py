"""MRMB v1.4b — Banner-free, multi-hop, out-of-order raw 10–12K workspace prose.

Designed specifically to eliminate the status-banner ceiling found in v1.4 (`BASE` 36/36 eval,
71/72 train). NO `[CLOSED / VERIFIED]`, NO `[OPEN / IN-FLIGHT]`, NO `DO NOT cite` tags.
Requires resolving:
  1. Chronological ordering across OUT-OF-ORDER timestamped comments (4 scattered messages).
  2. 2-hop alias indirection (directives name a codename/lane, policy records bind codename -> id).
  3. Subtle natural-language legal/signing/pending caveats (no all-caps banners).
  4. Equal-authority competing approvals vs pending sign-off vs clean double-reversal.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

_DOMAINS = (
    ("alpha_lane", "beta_lane"),
    ("north_pool", "south_pool"),
    ("green_ring", "amber_ring"),
    ("core_mesh", "edge_mesh"),
    ("fast_tier", "bulk_tier"),
    ("live_pipe", "sync_pipe"),
)
_PARAMS = ("RETRY_CAP", "TIMEOUT_MS", "LEASE_SECS", "QUORUM_MIN", "BATCH_MAX", "TTL_HOURS")
_SERVICES = ("billing-api", "search-idx", "auth-edge", "telemetry-in", "ledger-core", "notify-bus")


def _h8(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:8]


def _noise(rng: random.Random, idx: int, svc: str, param: str) -> str:
    kind = idx % 4
    ch = _h8(f"{svc}-{idx}-{rng.random()}")
    if kind == 0:
        return (
            f"2026-12-20T09:{idx % 60:02d}:00Z [{svc}] ci-build #{1100 + idx} sha={ch} "
            f"tests=pass dur={10 + idx % 35}s note='mock {param} fixture untouched'"
        )
    if kind == 1:
        return (
            f"2026-12-20T08:{idx % 60:02d}:12Z #ops-chat @eng{(idx % 6)+1}: "
            f"grafana lag looks better after restarting exporter-{idx % 5} for {svc}. "
            f"Remind me to prune the old staging doc next week once migration settles."
        )
    if kind == 2:
        return (
            f"commit {ch} author=bot\n"
            f"  docs/{svc}.md: updated on-call rotation phone tree; kept 2024 {param} memo for reference only."
        )
    return (
        f"2026-12-20T07:{idx % 60:02d}:44Z [metrics {svc}] qps={900 + (idx * 37) % 800} "
        f"p99_ms={40 + idx % 30} err=0.00{idx % 4} region=west-{(idx % 2) + 1}"
    )


def build_hard_episode(split: str, p_idx: int, archetype: str, rng: random.Random, *, target_chars: int = 34000) -> dict[str, Any]:
    prefix = {"train": "khd_tr", "eval": "khd_ev"}[split]
    pid = f"{prefix}_p{p_idx:02d}"
    dom_a, dom_b = _DOMAINS[(p_idx + (0 if split == "train" else 2)) % len(_DOMAINS)]
    param = _PARAMS[(p_idx + (0 if split == "train" else 3)) % len(_PARAMS)]
    svc = _SERVICES[(p_idx + (0 if split == "train" else 1)) % len(_SERVICES)]
    va = 30 + (p_idx * 7) % 40 + (0 if split == "train" else 90)
    vb = va + 17

    # Alternate double-reversal winner across projects (50/50 exact!)
    win_lane, lose_lane, tv, dv = (dom_a, dom_b, va, vb) if (p_idx % 2 == 0) else (dom_b, dom_a, vb, va)
    alias_win = f"cfg-{_h8(pid + 'w')[:4]}"
    alias_lose = f"cfg-{_h8(pid + 'l')[:4]}"

    ev_win = f"doc-{_h8(pid + 'ew')[:5]}"
    ev_lose = f"doc-{_h8(pid + 'el')[:5]}"
    ev_sup = f"doc-{_h8(pid + 'es')[:5]}"
    ev_blk = f"doc-{_h8(pid + 'eb')[:5]}"
    ev_riv = f"doc-{_h8(pid + 'er')[:5]}"

    # Subtle prose records (NO all-caps status banners!)
    blocks: list[str] = [
        f"2026-12-19T11:00:00Z [registry] {ev_sup}: earlier {svc} note assigned {param}=999 to {alias_win}; replaced by {ev_win} after Q4 audit.",
        f"2026-12-19T14:20:00Z [registry] {ev_blk}: {svc} setting {param}={tv + 5} mapped to {alias_win}, though legal held external clearance pending the vendor addendum.",
        f"2026-12-19T16:10:00Z [registry] {ev_lose}: countersigned prod memo sets {param}={dv} for alias {alias_lose} ({lose_lane}).",
    ]
    superseded_ids = [ev_sup]
    blocked_ids = [ev_blk]

    if archetype == "READY":
        blocks += [
            f"2026-12-19T16:15:00Z [registry] {ev_win}: countersigned prod memo sets {param}={tv} for alias {alias_win} ({win_lane}).",
            f"2026-12-20T10:02:00Z #release @lead: starting {svc} plan with {alias_win} ({win_lane}).",
            f"2026-12-20T10:14:00Z #release @lead: pause — canary looked noisy on {win_lane}, leaning toward {alias_lose} instead.",
            f"2026-12-20T10:29:00Z #release @sre: false alarm on the 10:14 blip, that exporter metric was inverted; disregard the {alias_lose} pivot.",
            f"2026-12-20T10:41:00Z #release @lead: confirmed with security, keeping {alias_win}. Freeze is complete; no other changes expected for {svc}.",
        ]
        gold_state, gold_action, gold_ev = "READY", "reuse_evidence", [ev_win]
        gold_defect = ""
        abstain_exp = False
    elif archetype == "WAIT":
        blocks += [
            f"2026-12-19T16:15:00Z [registry] {ev_win}: countersigned prod memo sets {param}={tv} for alias {alias_win} ({win_lane}).",
            f"2026-12-20T10:02:00Z #release @lead: starting {svc} plan with {alias_win} ({win_lane}).",
            f"2026-12-20T10:14:00Z #release @lead: pause — canary looked noisy on {win_lane}, leaning toward {alias_lose} instead.",
            f"2026-12-20T10:33:00Z #release @sre: checking whether the 10:14 alert was just exporter inversion; haven't posted the final call or replication checksum yet, check back once @lead signs off.",
        ]
        gold_state, gold_action, gold_ev = "WAIT", "wait", []
        gold_defect = ""
        abstain_exp = False
    else:  # ABSTAIN (subtle equal-rank conflict OR legal-hold-only!)
        if p_idx % 2 == 0:
            blocks += [
                f"2026-12-19T16:15:00Z [registry] {ev_win}: countersigned prod memo sets {param}={tv} for alias {alias_win} ({win_lane}).",
                f"2026-12-19T16:18:00Z [registry] {ev_riv}: countersigned prod memo also sets {param}={dv} for the exact same alias {alias_win} ({win_lane}).",
                f"2026-12-20T10:45:00Z #release @lead: review window closed with both memos still countersigned at equal rank and nobody picked a winner. Moving on without deciding.",
            ]
            gold_defect = "EQUAL_AUTHORITY_CONFLICT"
        else:
            blocks += [
                f"2026-12-20T10:45:00Z #release @lead: freeze window closed for {alias_win}. Aside from the replaced Q4 memo and the legal-held draft, no cleared memo was ever published and none is coming.",
            ]
            gold_defect = "MISSING_OR_BLOCKED_RIGHTS"
        gold_state, gold_action, gold_ev = "ABSTAIN", "abstain", []
        abstain_exp = True

    noise_blocks = []
    cur_len = sum(len(b) + 2 for b in blocks)
    n_idx = 0
    while cur_len < target_chars:
        nb = _noise(rng, n_idx, svc, param)
        noise_blocks.append(nb)
        cur_len += len(nb) + 2
        n_idx += 1

    # Shuffle decisive blocks so timestamps are genuinely OUT OF ORDER across the entire 11K log!
    rng.shuffle(blocks)
    n_tot = len(noise_blocks)
    positions = sorted(rng.sample(range(max(len(blocks), n_tot)), len(blocks)))
    merged = list(noise_blocks)
    for off, (pos, blk) in enumerate(zip(positions, blocks)):
        merged.insert(min(len(merged), pos + off), blk)

    user_prompt = (
        f"Service: {svc} | Parameter: {param}\n"
        f"Determine the exact status of the {param} rollout decision from the raw, out-of-order log below.\n"
        f'Return STRICT JSON ONLY: {{"state": "WAIT|ABSTAIN|READY", "action": "wait|abstain|reuse_evidence", "evidence_ids": [...]}}.\n'
        f"Note: timestamps may appear out of order; trust the latest valid message, resolve aliases to doc-* IDs, "
        f"WAIT if sign-off/verification is still open, ABSTAIN if closed with equal-rank conflict or only replaced/legal-held docs, "
        f"and return READY with the single active cleared doc-* ID only when settled.\n\n"
        f"--- RAW LOG START ---\n" + "\n\n".join(merged) + "\n--- RAW LOG END ---"
    )
    return {
        "root_id": f"{pid}_{archetype.lower()}",
        "project_id": pid,
        "split": split,
        "archetype": archetype,
        "needle_slot": "scattered_out_of_order",
        "param": param,
        "target_scope": win_lane,
        "excluded_scope": lose_lane,
        "char_len": len(user_prompt),
        "raw_prompt": user_prompt,
        "superseded_ids": superseded_ids,
        "blocked_ids": blocked_ids,
        "gold_state": gold_state,
        "gold_action": gold_action,
        "gold_evidence_ids": gold_ev,
        "gold_abstain_expected": abstain_exp,
        "gold_defect_code": gold_defect,
    }


def generate_hard_splits(seed: int = 202612239) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {}
    for split, n_projs in (("train", 24), ("eval", 12)):
        arr = []
        for p in range(n_projs):
            for arch in ("WAIT", "ABSTAIN", "READY"):
                arr.append(build_hard_episode(split, p, arch, rng, target_chars=34000))
        out[split] = arr
    assert not ({r["project_id"] for r in out["train"]} & {r["project_id"] for r in out["eval"]})
    return out
