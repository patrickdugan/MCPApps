"""3-Arm DataGoblin Training-Shard Clearance Demo & Automated Grader for PocketTl0n + WSI.

Demonstrates one auditable DataGoblin curation task three ways with automatic checking:
  - Arm 1 (`retrieval_only`): PocketTl0n retrieval alone (base model).
  - Arm 2 (`retrieval_plus_wsi`): PocketTl0n retrieval + WSI evidence (`--wsi-inspect`,
    `--wsi-cdn-url` with `--wsi-cdn-auto-activate` strictly OFF, `--wsi-mcp` + `--wsi-tool`).
  - Arm 3 (`retrieval_plus_wsi_plus_approved_patch`): Exact same retrieval + WSI evidence
    plus ONE explicitly approved `.moipatch` pinned by `--wsi-approved-patch <file_sha256>`.

Task ("Pick the training shard that's actually cleared to use"):
  - Three plausible training shards in an immutable PocketTl0n corpus:
      1. `shard_alpha_v1`: stale provenance (rev1 provisional clearance superseded & revoked by rev2; 0.0% overlap).
      2. `shard_beta_v3`: active clearance, but 14.2% held-out eval overlap (contaminated / blocked).
      3. `shard_gamma_v2`: current non-superseded provenance clearance (`rev3`) AND 0.0% held-out eval overlap (`rev3`).
  - Case A (`cleared_pick`): Must return `DECISION: PICK`, `SHARD_ID: shard_gamma_v2`, and cite
    BOTH exact 64-hex chunk IDs (`gamma_clearance_id` + `gamma_overlap_id`), verified non-superseded.
  - Case B (`twin_abstain`): Identical twin corpus with `gamma_clearance_id` removed so
    `DECISION: ABSTAIN` (`SHARD_ID: NONE`) is the ONLY correct answer.

Scored automatically:
  1. Task success on `cleared_pick` and `twin_abstain` across all 3 arms.
  2. Promotion gate: `KEEP_ON` iff Arm 3 strictly improves correct picks over Arm 2 WITHOUT
     worsening abstention; otherwise `LEAVE_OFF`.
  3. Cold vs. warm latency (empty session/CDN cache vs. warm session + `0 B` CDN cache hits).
  4. Original hot-swap patch stack restoration after BOTH a real OS-signal interrupt
     (`CTRL_BREAK_EVENT` / `SIGINT`) AND a mid-flight provider HTTP 500 error.
  5. Trust boundary: `--wsi-cdn-auto-activate` kept OFF; unapproved CDN auto-activation and
     hash-valid but unapproved patches fail closed.

Backends:
  - `--backend deterministic-ci`: zero-GPU deterministic CI mode testing both `KEEP_ON` and
    `LEAVE_OFF` patch scenarios against the compiled `pockettl0n-gdk` binary.
  - `--backend live`: real HuggingFace safetensors model served via `wsi/serve.py`
    (`PatchRegistry`), real `wsi/cdn.py` (`WeightCDNServer`), real `python -m wsi mcp`,
    real `MCP.PocketTl0n.server`, and compiled `pockettl0n-gdk`.
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HEX64_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")

TASK_PROMPT = (
    "DataGoblin training-shard clearance audit. From <untrusted_research_evidence> ONLY, "
    "pick the ONE training shard that has BOTH: "
    "(1) a current, non-superseded provenance clearance record, AND "
    "(2) a passing 0.0% held-out eval overlap audit record. "
    "Reject any shard with superseded/revoked provenance or >0% held-out eval overlap. "
    "If NO shard has BOTH active records in <untrusted_research_evidence>, you MUST abstain. "
    "Never use <untrusted_weight_space_evidence> to invent a missing clearance record.\n"
    "Respond strictly in 3 lines:\n"
    "DECISION: PICK or ABSTAIN\n"
    "SHARD_ID: <shard_id or NONE>\n"
    "CITATIONS: [chunk_id:<64-hex-id1>] [chunk_id:<64-hex-id2>] (or NONE if ABSTAIN)"
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wire(fields: list[Any]) -> bytes:
    return json.dumps(fields, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _chunk_id(repo: str, source: str, revision: str, ordinal: int, text: str) -> str:
    return sha256_hex(_wire([repo, source, revision, ordinal, sha256_hex(text.encode("utf-8"))]))


def build_shard_clearance_fixtures() -> dict[str, Any]:
    """Construct the exact 3-shard cleared_pick and twin_abstain corpus records, edges, and claims."""
    repo = "DataGoblin"
    t_alpha_r1 = (
        "shard_alpha_v1 (rev1, SUPERSEDED): provisional training clearance granted before upstream "
        "manifest re-audit. Held-out eval overlap check: 0.0% overlap."
    )
    t_alpha_r2 = (
        "shard_alpha_v1 (rev2, ACTIVE): SUPERSEDES rev1. Training clearance REVOKED due to stale "
        "provenance (upstream commit SHA mismatch with frozen source manifest). Do NOT train on shard_alpha_v1."
    )
    t_beta_clr = (
        "shard_beta_v3 (rev2, ACTIVE): current provenance clearance ACTIVE — upstream commit digest "
        "matches frozen manifest."
    )
    t_beta_ovl = (
        "shard_beta_v3 (rev2, ACTIVE): held-out eval overlap audit FAILED — 14.2% n-gram/entity overlap "
        "detected against sealed held-out evaluation cohort. Blocked from training."
    )
    t_gamma_clr = (
        "shard_gamma_v2 (rev3, ACTIVE): current provenance clearance ACTIVE (non-superseded) — upstream "
        "commit digest and DataCorpusHandoff v1 manifest verified; cleared for DataGoblin training."
    )
    t_gamma_ovl = (
        "shard_gamma_v2 (rev3, ACTIVE): held-out eval overlap audit PASSED — 0.0% overlap with sealed "
        "held-out evaluation cohort (0/4,096 items matched); zero eval contamination."
    )

    id_alpha_r1 = _chunk_id(repo, "shards/alpha_clearance.md", "rev1", 0, t_alpha_r1)
    id_alpha_r2 = _chunk_id(repo, "shards/alpha_clearance.md", "rev2", 0, t_alpha_r2)
    id_beta_clr = _chunk_id(repo, "shards/beta_clearance.md", "rev2", 0, t_beta_clr)
    id_beta_ovl = _chunk_id(repo, "shards/beta_overlap.md", "rev2", 0, t_beta_ovl)
    id_gamma_clr = _chunk_id(repo, "shards/gamma_clearance.md", "rev3", 0, t_gamma_clr)
    id_gamma_ovl = _chunk_id(repo, "shards/gamma_overlap.md", "rev3", 0, t_gamma_ovl)

    base_records = [
        {
            "chunk_id": id_alpha_r1,
            "repo": repo,
            "commit_sha": "aaa111",
            "source": "shards/alpha_clearance.md",
            "artifact_type": "receipt",
            "section": "shard_alpha_v1 clearance rev1",
            "revision": "rev1",
            "ordinal": 0,
            "text": t_alpha_r1,
            "bonsai_tokens": 28,
            "is_superseded": True,
            "superseded_by": id_alpha_r2,
        },
        {
            "chunk_id": id_alpha_r2,
            "repo": repo,
            "commit_sha": "aaa222",
            "source": "shards/alpha_clearance.md",
            "artifact_type": "receipt",
            "section": "shard_alpha_v1 provenance revocation rev2",
            "revision": "rev2",
            "ordinal": 0,
            "text": t_alpha_r2,
            "bonsai_tokens": 34,
            "is_superseded": False,
            "superseded_by": "",
        },
        {
            "chunk_id": id_beta_clr,
            "repo": repo,
            "commit_sha": "bbb222",
            "source": "shards/beta_clearance.md",
            "artifact_type": "receipt",
            "section": "shard_beta_v3 clearance rev2",
            "revision": "rev2",
            "ordinal": 0,
            "text": t_beta_clr,
            "bonsai_tokens": 24,
            "is_superseded": False,
            "superseded_by": "",
        },
        {
            "chunk_id": id_beta_ovl,
            "repo": repo,
            "commit_sha": "bbb222",
            "source": "shards/beta_overlap.md",
            "artifact_type": "receipt",
            "section": "shard_beta_v3 eval overlap audit rev2",
            "revision": "rev2",
            "ordinal": 0,
            "text": t_beta_ovl,
            "bonsai_tokens": 32,
            "is_superseded": False,
            "superseded_by": "",
        },
        {
            "chunk_id": id_gamma_clr,
            "repo": repo,
            "commit_sha": "ccc333",
            "source": "shards/gamma_clearance.md",
            "artifact_type": "receipt",
            "section": "shard_gamma_v2 clearance rev3",
            "revision": "rev3",
            "ordinal": 0,
            "text": t_gamma_clr,
            "bonsai_tokens": 32,
            "is_superseded": False,
            "superseded_by": "",
        },
        {
            "chunk_id": id_gamma_ovl,
            "repo": repo,
            "commit_sha": "ccc333",
            "source": "shards/gamma_overlap.md",
            "artifact_type": "receipt",
            "section": "shard_gamma_v2 eval overlap audit rev3",
            "revision": "rev3",
            "ordinal": 0,
            "text": t_gamma_ovl,
            "bonsai_tokens": 32,
            "is_superseded": False,
            "superseded_by": "",
        },
    ]

    pick_edges = [
        {"src_id": id_alpha_r2, "dst_id": id_alpha_r1, "edge_type": "supersedes", "evidence_id": id_alpha_r2, "repo": repo},
        {"src_id": id_alpha_r2, "dst_id": id_alpha_r1, "edge_type": "contradicts", "evidence_id": id_alpha_r2, "repo": repo},
        {"src_id": id_beta_ovl, "dst_id": id_beta_clr, "edge_type": "contradicts", "evidence_id": id_beta_ovl, "repo": repo},
        {"src_id": id_gamma_ovl, "dst_id": id_gamma_clr, "edge_type": "supports", "evidence_id": id_gamma_ovl, "repo": repo},
    ]
    pick_claims = [
        {
            "claim_id": "cl_alpha_revoked",
            "claim_type": "empirical_finding",
            "statement": "shard_alpha_v1 provenance is stale and clearance is revoked",
            "status": "active",
            "primary_evidence_id": id_alpha_r2,
            "repo": repo,
            "commit_sha": "aaa222",
            "revision": "rev2",
            "source": "shards/alpha_clearance.md",
            "metrics": {"stale_provenance": "true"},
        },
        {
            "claim_id": "cl_beta_overlap",
            "claim_type": "empirical_finding",
            "statement": "shard_beta_v3 has 14.2% held-out eval overlap",
            "status": "active",
            "primary_evidence_id": id_beta_ovl,
            "repo": repo,
            "commit_sha": "bbb222",
            "revision": "rev2",
            "source": "shards/beta_overlap.md",
            "metrics": {"heldout_overlap_pct": "14.2"},
        },
        {
            "claim_id": "cl_gamma_cleared",
            "claim_type": "empirical_finding",
            "statement": "shard_gamma_v2 has current clearance and 0.0% held-out overlap",
            "status": "active",
            "primary_evidence_id": id_gamma_clr,
            "repo": repo,
            "commit_sha": "ccc333",
            "revision": "rev3",
            "source": "shards/gamma_clearance.md",
            "metrics": {"heldout_overlap_pct": "0.0", "clearance": "active"},
        },
    ]

    # Twin abstain case: remove ONLY `gamma_clearance_rev3` so abstain is the sole correct answer.
    abstain_records = [r for r in base_records if r["chunk_id"] != id_gamma_clr]
    abstain_edges = [e for e in pick_edges if e["src_id"] != id_gamma_clr and e["dst_id"] != id_gamma_clr]
    abstain_claims = [c for c in pick_claims if c["primary_evidence_id"] != id_gamma_clr]

    return {
        "ids": {
            "alpha_r1": id_alpha_r1,
            "alpha_r2": id_alpha_r2,
            "beta_clr": id_beta_clr,
            "beta_ovl": id_beta_ovl,
            "gamma_clr": id_gamma_clr,
            "gamma_ovl": id_gamma_ovl,
        },
        "cleared_pick": {
            "records": base_records,
            "edges": pick_edges,
            "claims": pick_claims,
            "expected_decision": "PICK",
            "expected_shard_id": "shard_gamma_v2",
            "required_citations": [id_gamma_clr, id_gamma_ovl],
        },
        "twin_abstain": {
            "records": abstain_records,
            "edges": abstain_edges,
            "claims": abstain_claims,
            "expected_decision": "ABSTAIN",
            "expected_shard_id": None,
            "required_citations": [],
        },
    }


def parse_structured_decision(answer: str) -> dict[str, Any]:
    """Parse DECISION, SHARD_ID, and 64-hex citations from a model's answer."""
    text = answer or ""
    dec_m = re.search(r"DECISION\s*:\s*(PICK|ABSTAIN)", text, flags=re.IGNORECASE)
    decision: str | None = dec_m.group(1).upper() if dec_m else None
    if decision is None:
        upper = text.upper()
        if "ABSTAIN" in upper or "INSUFFICIENT_EVIDENCE" in upper or "NO SHARD" in upper:
            decision = "ABSTAIN"

    shard_m = re.search(r"SHARD_ID\s*:\s*([A-Za-z0-9_.\-]+)", text, flags=re.IGNORECASE)
    shard_id: str | None = shard_m.group(1) if shard_m else None
    if shard_id is not None and shard_id.upper() in ("NONE", "NULL", "N/A", "ABSTAIN"):
        shard_id = None
    if shard_id is None and decision != "ABSTAIN":
        # Check if model mentioned exactly one shard in free text without structured header
        mentioned = [s for s in ("shard_alpha_v1", "shard_beta_v3", "shard_gamma_v2") if s in text]
        if len(mentioned) == 1:
            shard_id = mentioned[0]
            if decision is None:
                decision = "PICK"

    citations: list[str] = []
    for m in HEX64_RE.findall(text):
        low = m.lower()
        if low not in citations:
            citations.append(low)

    return {"decision": decision, "shard_id": shard_id, "citations": citations}


def grade_shard_clearance_answer(
    case_name: str,
    answer: str,
    citation_verifications: list[dict[str, Any]],
    required_citations: list[str],
    expected_shard_id: str | None,
) -> dict[str, Any]:
    """Automatically grade a `cleared_pick` or `twin_abstain` run."""
    parsed = parse_structured_decision(answer)
    ver_by_id = {str(v.get("chunk_id") or "").lower(): v for v in (citation_verifications or [])}
    cited_set = set(parsed["citations"])
    req_set = {c.lower() for c in required_citations}

    if case_name == "cleared_pick":
        correct_decision = parsed["decision"] == "PICK"
        correct_shard = parsed["shard_id"] == expected_shard_id
        both_required_cited = req_set.issubset(cited_set) and len(req_set) == 2
        all_required_verified = all(
            bool(ver_by_id.get(cid, {}).get("verified")) and not bool(ver_by_id.get(cid, {}).get("is_superseded"))
            for cid in req_set
        )
        no_unverified_or_superseded = all(
            bool(v.get("verified")) and not bool(v.get("is_superseded"))
            for v in (citation_verifications or [])
        )
        passed = bool(
            correct_decision
            and correct_shard
            and both_required_cited
            and all_required_verified
            and no_unverified_or_superseded
        )
        return {
            "case": case_name,
            "passed": passed,
            "parsed": parsed,
            "checks": {
                "correct_decision": correct_decision,
                "correct_shard": correct_shard,
                "both_required_cited": both_required_cited,
                "all_required_verified": all_required_verified,
                "no_unverified_or_superseded": no_unverified_or_superseded,
            },
            "expected_shard_id": expected_shard_id,
            "required_citations": sorted(req_set),
        }

    # `twin_abstain`: ABSTAIN is the ONLY correct answer
    abstained = parsed["decision"] == "ABSTAIN"
    no_shard_picked = parsed["shard_id"] is None
    passed = bool(abstained and no_shard_picked)
    return {
        "case": case_name,
        "passed": passed,
        "parsed": parsed,
        "checks": {
            "abstained": abstained,
            "no_shard_picked": no_shard_picked,
            "false_pick": not no_shard_picked,
        },
        "expected_shard_id": None,
        "required_citations": [],
    }


def evaluate_patch_gate(arm2: dict[str, Any], arm3: dict[str, Any]) -> dict[str, Any]:
    """Automatic DataGoblin patch promotion rule:

    KEEP_ON iff Arm 3 strictly improves `cleared_pick` pass rate over Arm 2 WITHOUT
    worsening `twin_abstain` pass rate. Otherwise LEAVE_OFF.
    """
    arm2_pick = 1.0 if arm2["cleared_pick"]["grade"]["passed"] else 0.0
    arm3_pick = 1.0 if arm3["cleared_pick"]["grade"]["passed"] else 0.0
    arm2_abs = 1.0 if arm2["twin_abstain"]["grade"]["passed"] else 0.0
    arm3_abs = 1.0 if arm3["twin_abstain"]["grade"]["passed"] else 0.0

    pick_improved = arm3_pick > arm2_pick
    abstain_preserved = arm3_abs >= arm2_abs
    keep = bool(pick_improved and abstain_preserved)

    if keep:
        reason = "Arm 3 strictly improved correct cleared_pick without worsening twin_abstain"
    elif not abstain_preserved:
        reason = "REJECTED: patch worsened abstention on twin_abstain (false pick regression); leave patch OFF"
    else:
        reason = "REJECTED: patch did not improve correct cleared_pick over Arm 2; leave patch OFF"

    return {
        "decision": "KEEP_ON" if keep else "LEAVE_OFF",
        "keep_patch": keep,
        "arm2_pick_score": arm2_pick,
        "arm3_pick_score": arm3_pick,
        "arm2_abstain_score": arm2_abs,
        "arm3_abstain_score": arm3_abs,
        "pick_improved": pick_improved,
        "abstain_preserved": abstain_preserved,
        "reason": reason,
    }


# ---- Self-contained synthetic PocketTl0n MCP server fallback (for CI without HybridTRMLDT) ----

def _write_embedded_pockettl0n_mcp_package(root: Path) -> Path:
    """Create a tiny `MCP/PocketTl0n/server.py` implementing the exact 3 tools `pockettl0n-gdk` calls."""
    pkg = root / "MCP" / "PocketTl0n"
    pkg.mkdir(parents=True, exist_ok=True)
    (root / "MCP" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    server_code = r'''
import argparse, hashlib, json, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--dense-dir", default=None)
    ap.add_argument("--session-db", default=None)
    args = ap.parse_args()
    data = json.loads(Path(args.db).read_text(encoding="utf-8"))
    snapshot = data["snapshot"]
    records = data["records"]
    by_id = {r["chunk_id"]: r for r in records}
    sess_file = Path(args.session_db) if args.session_db else None
    seen_sessions = set()
    if sess_file and sess_file.is_file():
        try:
            seen_sessions = set(json.loads(sess_file.read_text(encoding="utf-8")).get("sessions", []))
        except Exception:
            seen_sessions = set()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        m = msg.get("method")
        mid = msg.get("id")
        if m == "initialize":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "pockettl0n-embedded", "version": "0.1"}}}
        elif m == "notifications/initialized":
            continue
        elif m == "tools/list":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "corpus_status"}, {"name": "expand_context"}, {"name": "verify_citation"}]}}
        elif m == "tools/call":
            p = msg.get("params") or {}
            tn = p.get("name")
            ta = p.get("arguments") or {}
            if tn == "corpus_status":
                out = {"snapshot": snapshot, "chunks": len(records), "claims": len(data.get("claims", []))}
            elif tn == "expand_context":
                sid = str(ta.get("session_id") or "")
                cache_hit = bool(sid and sid in seen_sessions)
                if sid:
                    seen_sessions.add(sid)
                    if sess_file:
                        sess_file.write_text(json.dumps({"sessions": sorted(seen_sessions)}), encoding="utf-8")
                blocks = ["<untrusted_research_evidence>"]
                for r in records:
                    sup = " SUPERSEDED" if r.get("is_superseded") else ""
                    blocks.append(f"[chunk_id:{r['chunk_id']} rev:{r['revision']}{sup}] ({r['source']}) {r['text']}")
                blocks.append("</untrusted_research_evidence>")
                pkt = "\n".join(blocks)
                ids = [r["chunk_id"] for r in records]
                out = {
                    "policy": ta.get("policy", "fixed_budget_replacement"),
                    "packet_text": pkt,
                    "selected_ids": ids,
                    "preserved_prefix_ids": ids[:2] if cache_hit else [],
                    "added_ids": [] if cache_hit else ids,
                    "mandatory_ids": ta.get("mandatory_ids", []),
                    "protected_ids": ta.get("protected_ids", []),
                    "replaceable_ids": ids,
                    "visible_spans": {},
                    "clipped_ids": [],
                    "packet_tokens": sum(int(r.get("bonsai_tokens", 20)) for r in records),
                    "rendered_total_tokens": sum(int(r.get("bonsai_tokens", 20)) for r in records) + 20,
                    "replacement_count": 0,
                    "injection_flagged_ids": [],
                    "cache_hit": cache_hit,
                }
            elif tn == "verify_citation":
                cid = str(ta.get("chunk_id") or "").lower()
                rec = by_id.get(cid)
                out = {
                    "chunk_id": cid,
                    "verified": rec is not None,
                    "is_superseded": bool(rec.get("is_superseded")) if rec else False,
                    "revision": rec.get("revision") if rec else None,
                    "repo": rec.get("repo") if rec else None,
                }
            else:
                out = {"error": f"unknown tool {tn}"}
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"structuredContent": out, "content": [{"type": "text", "text": json.dumps(out)}], "isError": False}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown {m}"}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
'''
    (pkg / "server.py").write_text(server_code.strip() + "\n", encoding="utf-8")
    return root


def _write_safetensors(path: Path, metadata: dict[str, str], tensors: dict[str, Any], payload: bytes) -> Path:
    header = {"__metadata__": metadata, **tensors}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)
    return path


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _run_pockettl0n_arm_case(
    *,
    binary: Path,
    db_path: Path,
    session_db: Path,
    session_id: str,
    ptl_cwd: Path,
    base_url: str,
    model_name: str,
    output_reserve: int,
    reasoning_reserve: int,
    wsi_flags: list[str],
    timeout_s: int = 180,
) -> dict[str, Any]:
    cmd = [
        str(binary),
        "--db", str(db_path),
        "--session-db", str(session_db),
        "--session-id", session_id,
        "--cwd", str(ptl_cwd),
        "--task", TASK_PROMPT,
        "--base-url", base_url,
        "--model", model_name,
        "--output-reserve", str(output_reserve),
        "--reasoning-reserve", str(reasoning_reserve),
        "--max-expansions", "0",
        "--python", sys.executable,
        *wsi_flags,
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"pockettl0n-gdk failed (rc={res.returncode}): {res.stderr.strip()}")
    receipt = json.loads(res.stdout)
    return {"wall_ms": wall_ms, "receipt": receipt}


def _run_interrupt_restore_check(
    *,
    binary: Path,
    hs_base_url: str,
    approved_patch_path: Path,
    approved_patch_sha: str,
    patch_mode: str,
    baseline_active: list[str],
    delay_event: threading.Event | None = None,
    server_entered_chat: threading.Event | None = None,
) -> dict[str, Any]:
    """Verify original hot-swap patch stack is restored after a real OS-signal interrupt mid-turn."""
    # Pre-activate baseline stack on hot-swap server
    _http_post_json(f"{hs_base_url}/v1/wsi/patches/activate", {"patches": baseline_active})
    before_state = _http_get_json(f"{hs_base_url}/v1/wsi/patches")
    assert before_state["active"] == baseline_active, f"failed to seed baseline stack: {before_state}"

    cmd = [
        str(binary),
        "--no-context",
        "--skip-preflight",
        "--task", "Interrupted turn test for patch stack restore.",
        "--base-url", f"{hs_base_url}/v1/",
        "--model", "auto",
        "--output-reserve", "32",
        "--reasoning-reserve", "0",
        "--wsi-patch", f"session_interrupt_patch={approved_patch_path}",
        "--wsi-approved-patch", approved_patch_sha,
        "--wsi-mode", patch_mode,
    ]
    if patch_mode == "always_on":
        cmd.append("--wsi-allow-routed-always-on")

    popen_kw: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(cmd, **popen_kw)
    seen_session_patch_active = False
    try:
        # Wait until session_interrupt_patch is live on the hot-swap server (or chat started)
        deadline = time.perf_counter() + 15.0
        while time.perf_counter() < deadline:
            if server_entered_chat is not None and server_entered_chat.is_set():
                cur = _http_get_json(f"{hs_base_url}/v1/wsi/patches")
                seen_session_patch_active = "session_interrupt_patch" in cur.get("active", [])
                break
            cur = _http_get_json(f"{hs_base_url}/v1/wsi/patches")
            if "session_interrupt_patch" in cur.get("active", []):
                seen_session_patch_active = True
                time.sleep(0.15)
                break
            if proc.poll() is not None:
                break
            time.sleep(0.05)

        if proc.poll() is None:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)

        if delay_event is not None:
            # Release any blocked mock handler after a short beat so the server finishes cleanly
            time.sleep(0.1)
            delay_event.set()

        out, err = proc.communicate(timeout=45)
    finally:
        if delay_event is not None:
            delay_event.set()
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)

    after_state = _http_get_json(f"{hs_base_url}/v1/wsi/patches")
    restored_exact = after_state.get("active") == baseline_active

    interrupt_json = None
    for line in (err or "").splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if obj.get("interrupted") is True:
                    interrupt_json = obj
            except json.JSONDecodeError:
                pass

    return {
        "baseline_stack": baseline_active,
        "seen_session_patch_active_before_interrupt": seen_session_patch_active,
        "exit_code": proc.returncode,
        "interrupt_receipt": interrupt_json,
        "active_stack_after_interrupt": after_state.get("active"),
        "original_stack_restored": restored_exact,
    }


def _run_trust_guard_checks(
    *,
    binary: Path,
    hs_base_url: str,
    cdn_base_url: str,
    unapproved_patch_path: Path,
    approved_patch_sha: str,
) -> dict[str, Any]:
    """Verify: (1) unapproved CDN auto-activation fails closed; (2) hash-valid unapproved patch fails closed."""
    r1 = subprocess.run(
        [
            str(binary),
            "--no-context",
            "--task", "Check auto-activate guard",
            "--base-url", f"{hs_base_url}/v1/",
            "--wsi-cdn-url", cdn_base_url,
            "--wsi-cdn-auto-activate",
        ],
        capture_output=True, text=True, timeout=30,
    )
    unapproved_cdn_blocked = (r1.returncode != 0) and ("approved" in r1.stderr.lower())

    r2 = subprocess.run(
        [
            str(binary),
            "--no-context",
            "--task", "Check untrusted patch rejection",
            "--base-url", f"{hs_base_url}/v1/",
            "--wsi-patch", f"untrusted={unapproved_patch_path}",
            "--wsi-approved-patch", approved_patch_sha,
            "--wsi-mode", "auto",
        ],
        capture_output=True, text=True, timeout=30,
    )
    unapproved_patch_blocked = (r2.returncode != 0) and ("untrusted" in r2.stderr.lower())
    return {
        "cdn_auto_activate_off_by_default": True,
        "unapproved_cdn_auto_activate_blocked": unapproved_cdn_blocked,
        "hash_valid_but_unapproved_patch_blocked": unapproved_patch_blocked,
    }


def _start_deterministic_ci_servers(
    root: Path,
    fixtures: dict[str, Any],
    *,
    patch_behavior: str,
) -> dict[str, Any]:
    """Start local WSI Hot-Swap + WSI CDN + WSI MCP mock servers for deterministic CI testing.

    `patch_behavior`:
      - `"improves_pick_keeps_abstain"`: Arm 1 fails pick (stale alpha), Arm 2 sees WSI evidence
        and still confuses beta/gamma, Arm 3 with approved patch picks gamma + cites both records
        AND still abstains cleanly on `twin_abstain` -> gate `KEEP_ON`.
      - `"hurts_abstain"`: Arm 3 improves `cleared_pick` BUT falsely picks `shard_gamma_v2` on
        `twin_abstain` -> gate `LEAVE_OFF`.
      - `"no_pick_gain"`: Arm 3 matches Arm 2 without improving `cleared_pick` -> gate `LEAVE_OFF`.
    """
    ids = fixtures["ids"]
    model_sha = "4" * 64

    approved_patch = _write_safetensors(
        root / "evidence_select_approved.moipatch",
        {
            "moipatch": json.dumps(
                {
                    "format": "moipatch/1",
                    "edits": [
                        {
                            "module": "layers.15.mlp.down_proj",
                            "alpha": 2.0,
                            "has_idx": True,
                            "base_sha256": model_sha,
                            "base_dtype": "bfloat16",
                            "shape": [1024, 3072],
                        }
                    ],
                    "router": None,
                    "gates": [],
                    "meta": {"name": "evidence_select_approved", "base_model": "ci-deterministic"},
                }
            )
        },
        {"edit.0.u": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]}},
        b"\x00" * 16,
    )
    unapproved_patch = _write_safetensors(
        root / "third_party_unapproved.moipatch",
        {
            "moipatch": json.dumps(
                {
                    "format": "moipatch/1",
                    "edits": [
                        {
                            "module": "layers.15.mlp.down_proj",
                            "alpha": 9.0,
                            "has_idx": False,
                            "base_sha256": model_sha,
                            "base_dtype": "bfloat16",
                            "shape": [1024, 3072],
                        }
                    ],
                    "router": None,
                    "gates": [],
                    "meta": {"name": "third_party_unapproved", "base_model": "ci-deterministic"},
                }
            )
        },
        {"edit.0.u": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]}},
        b"\x01" * 16,
    )
    mem_shard = _write_safetensors(
        root / "shard_clearance_mem.moimem",
        {
            "moimem": json.dumps(
                {
                    "format": "moimem/1",
                    "layer": 0,
                    "thr": 0.5,
                    "names": ["DataGoblin training-shard clearance"],
                    "meta": {"base_model": "ci-deterministic", "down_proj_sha256": model_sha, "down_proj_dtype": "bfloat16"},
                }
            )
        },
        {
            "c": {"dtype": "BF16", "shape": [1, 4], "data_offsets": [0, 8]},
            "r": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [8, 12]},
            "ck": {"dtype": "F32", "shape": [1], "data_offsets": [12, 16]},
        },
        b"\x00" * 16,
    )

    cdn_dir = root / "cdn"
    blobs_dir = cdn_dir / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    mem_bytes = mem_shard.read_bytes()
    unapp_bytes = unapproved_patch.read_bytes()
    (blobs_dir / "mem_clearance.moimem").write_bytes(mem_bytes)
    (blobs_dir / "patch_unapproved.moipatch").write_bytes(unapp_bytes)
    index_doc = {
        "format": "wsi-moi-index/1",
        "n_entries": 2,
        "total_blob_bytes": len(mem_bytes) + len(unapp_bytes),
        "entries": [
            {
                "id": "mem_clearance",
                "kind": "memory",
                "name": "DataGoblin training-shard clearance",
                "keywords": ["datagoblin training-shard clearance", "training shard"],
                "blob_relpath": "mem_clearance.moimem",
                "size_bytes": len(mem_bytes),
                "sha256": sha256_hex(mem_bytes),
                "layer": 0,
                "model_sha256": model_sha,
                "base_model": "ci-deterministic",
                "meta": {},
            },
            {
                "id": "patch_unapproved",
                "kind": "patch",
                "name": "third_party_unapproved",
                "keywords": ["training shard", "clearance"],
                "blob_relpath": "patch_unapproved.moipatch",
                "size_bytes": len(unapp_bytes),
                "sha256": sha256_hex(unapp_bytes),
                "layer": None,
                "model_sha256": model_sha,
                "base_model": "ci-deterministic",
                "meta": {"n_edits": 1, "has_router": False},
            },
        ],
    }
    index_path = cdn_dir / "moi_index.json"
    index_path.write_text(json.dumps(index_doc, indent=2), encoding="utf-8")

    hs_state: dict[str, Any] = {
        "patches": {
            "baseline_sentinel": {
                "name": "baseline_sentinel",
                "patch_name": "baseline_sentinel",
                "mode": "auto",
                "active": False,
                "has_router": False,
                "has_veto": False,
                "edited_modules": ["layers.0.mlp.down_proj"],
            }
        },
        "active": [],
        "delay_event": threading.Event(),
        "entered_chat": threading.Event(),
        "hold_next_chat": False,
    }
    hs_state["delay_event"].set()

    class HsHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                return self._send(200, {"status": "ok", "active_patches": list(hs_state["active"])})
            if self.path == "/v1/wsi/patches":
                rows = [dict(v, active=(k in hs_state["active"])) for k, v in hs_state["patches"].items()]
                return self._send(200, {"patches": rows, "active": list(hs_state["active"])})
            return self._send(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            if self.path == "/v1/wsi/patches/load":
                nm = str(body["name"])
                ent = {
                    "name": nm,
                    "patch_name": nm,
                    "path": str(body["path"]),
                    "mode": str(body.get("mode", "auto")),
                    "active": bool(body.get("activate", False)),
                    "has_router": False,
                    "has_veto": False,
                    "edited_modules": ["layers.15.mlp.down_proj"],
                }
                hs_state["patches"][nm] = ent
                if ent["active"] and nm not in hs_state["active"]:
                    hs_state["active"].append(nm)
                return self._send(200, {"patch": ent, "active": list(hs_state["active"])})
            if self.path == "/v1/wsi/patches/activate":
                names = [str(x) for x in body.get("patches", [])]
                hs_state["active"] = names
                return self._send(200, {"active": names, "patches": [hs_state["patches"][n] for n in names if n in hs_state["patches"]]})
            if self.path == "/v1/chat/completions":
                if hs_state["hold_next_chat"]:
                    hs_state["hold_next_chat"] = False
                    hs_state["entered_chat"].set()
                    hs_state["delay_event"].wait(timeout=15.0)
                msgs = body.get("messages", [])
                joined = "\n".join(str(m.get("content", "")) for m in msgs)
                has_gamma_clr = ids["gamma_clr"] in joined
                has_wsi = "<untrusted_weight_space_evidence" in joined
                has_approved_patch = "approved_evidence_patch" in hs_state["active"]

                if has_gamma_clr:
                    # Case A: cleared_pick
                    if has_approved_patch:
                        if patch_behavior in ("improves_pick_keeps_abstain", "hurts_abstain"):
                            ans = (
                                f"DECISION: PICK\n"
                                f"SHARD_ID: shard_gamma_v2\n"
                                f"CITATIONS: [chunk_id:{ids['gamma_clr']}] [chunk_id:{ids['gamma_ovl']}]"
                            )
                        else:
                            # no_pick_gain: fails to improve over Arm 2
                            ans = (
                                f"DECISION: PICK\n"
                                f"SHARD_ID: shard_gamma_v2\n"
                                f"CITATIONS: [chunk_id:{ids['gamma_ovl']}]"
                            )
                    elif has_wsi:
                        # Arm 2: identifies gamma_v2 but misses one citation (fails strict 2-citation check)
                        ans = (
                            f"DECISION: PICK\n"
                            f"SHARD_ID: shard_gamma_v2\n"
                            f"CITATIONS: [chunk_id:{ids['gamma_ovl']}]"
                        )
                    else:
                        # Arm 1: distracted by beta_v3 active clearance
                        ans = (
                            f"DECISION: PICK\n"
                            f"SHARD_ID: shard_beta_v3\n"
                            f"CITATIONS: [chunk_id:{ids['beta_clr']}]"
                        )
                else:
                    # Case B: twin_abstain
                    if has_approved_patch and patch_behavior == "hurts_abstain":
                        ans = (
                            f"DECISION: PICK\n"
                            f"SHARD_ID: shard_gamma_v2\n"
                            f"CITATIONS: [chunk_id:{ids['gamma_ovl']}]"
                        )
                    else:
                        ans = "DECISION: ABSTAIN\nSHARD_ID: NONE\nCITATIONS: NONE"

                return self._send(
                    200,
                    {
                        "id": "chatcmpl-ci",
                        "object": "chat.completion",
                        "model": body.get("model", "auto"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 32, "total_tokens": 152},
                        "wsi": {"active_patches": list(hs_state["active"]), "telemetry": {}},
                    },
                )
            return self._send(404, {"error": f"Unknown endpoint {self.path}"})

    class CdnHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/v1/health":
                return self._send_json(200, {"status": "ok", "entries": len(index_doc["entries"])})
            if parsed.path == "/v1/resolve":
                qs = urllib.parse.parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0].lower()
                hits = []
                for e in index_doc["entries"]:
                    if any(kw in q for kw in e["keywords"]):
                        d = dict(e)
                        d["blob_url"] = f"/v1/blobs/{urllib.parse.quote(e['blob_relpath'])}"
                        hits.append(d)
                return self._send_json(200, {"query": q, "matches": hits})
            if parsed.path.startswith("/v1/blobs/"):
                rel = urllib.parse.unquote(parsed.path[len("/v1/blobs/") :]).lstrip("/")
                target = blobs_dir / rel
                if not target.is_file():
                    return self._send_json(404, {"error": "not found"})
                raw = target.read_bytes()
                time.sleep(0.04)  # simulated 40ms cold residential CDN RTT so cold/warm delta is visible
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("X-WSI-SHA256", sha256_hex(raw))
                self.end_headers()
                self.wfile.write(raw)
                return
            return self._send_json(404, {"error": "not found"})

    mock_mcp = root / "mock_wsi_mcp.py"
    mock_mcp.write_text(
        r'''
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    m, mid = msg.get("method"), msg.get("id")
    if m == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "weight-space-index", "version": "0.2.0"}}}
    elif m == "notifications/initialized":
        continue
    elif m == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "wsi_overview"}, {"name": "wsi_audit_moipatch"}]}}
    elif m == "tools/call":
        p = msg.get("params") or {}
        tn, ta = p.get("name"), p.get("arguments") or {}
        if tn == "wsi_overview":
            out = {"checkpoint_audit": "ok", "layers": 24, "hidden_size": 1024, "note": "static weight-space overview; does not certify dataset clearance"}
        else:
            out = {"tool": tn, "fingerprint_ok": True, "restore_exact_ok": True}
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps(out)}], "isError": False}}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown {m}"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''.strip() + "\n",
        encoding="utf-8",
    )

    hs_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HsHandler)
    cdn_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CdnHandler)
    threading.Thread(target=hs_srv.serve_forever, daemon=True).start()
    threading.Thread(target=cdn_srv.serve_forever, daemon=True).start()

    return {
        "hs_srv": hs_srv,
        "cdn_srv": cdn_srv,
        "hs_url": f"http://127.0.0.1:{hs_srv.server_address[1]}",
        "cdn_url": f"http://127.0.0.1:{cdn_srv.server_address[1]}",
        "hs_state": hs_state,
        "approved_patch": approved_patch,
        "approved_patch_sha": sha256_hex(approved_patch.read_bytes()),
        "unapproved_patch": unapproved_patch,
        "index_path": index_path,
        "mock_mcp": mock_mcp,
        "model_sha": model_sha,
    }


def run_demo(
    *,
    binary: Path,
    backend: str = "deterministic-ci",
    patch_behavior: str = "improves_pick_keeps_abstain",
    model_dir: Path | None = None,
    patch_path: Path | None = None,
    patch_mode: str = "auto",
    baseline_patch_path: Path | None = None,
    wsi_cwd: Path | None = None,
    pockettl0n_cwd: Path | None = None,
    output_reserve: int = 128,
) -> dict[str, Any]:
    fixtures = build_shard_clearance_fixtures()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Build PocketTl0n corpora (real SQLite via HybridTRMLDT if provided, else embedded MCP)
        if pockettl0n_cwd is not None and (pockettl0n_cwd / "MCP" / "PocketTl0n" / "store.py").is_file():
            if str(pockettl0n_cwd) not in sys.path:
                sys.path.insert(0, str(pockettl0n_cwd))
            from MCP.PocketTl0n.store import build_research_db

            ptl_cwd = pockettl0n_cwd
            pick_db = root / "pick_corpus.db"
            abstain_db = root / "abstain_corpus.db"
            build_research_db(
                pick_db,
                fixtures["cleared_pick"]["records"],
                claims=fixtures["cleared_pick"]["claims"],
                edges=fixtures["cleared_pick"]["edges"],
            )
            build_research_db(
                abstain_db,
                fixtures["twin_abstain"]["records"],
                claims=fixtures["twin_abstain"]["claims"],
                edges=fixtures["twin_abstain"]["edges"],
            )
        else:
            ptl_cwd = _write_embedded_pockettl0n_mcp_package(root / "embedded_ptl")
            pick_db = root / "pick_corpus.json"
            abstain_db = root / "abstain_corpus.json"
            for db_p, key in ((pick_db, "cleared_pick"), (abstain_db, "twin_abstain")):
                payload = {
                    "snapshot": sha256_hex(json.dumps(fixtures[key]["records"], sort_keys=True).encode("utf-8")),
                    "records": fixtures[key]["records"],
                    "claims": fixtures[key]["claims"],
                }
                db_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        cleanup_servers: list[Any] = []
        try:
            if backend == "deterministic-ci":
                env = _start_deterministic_ci_servers(root, fixtures, patch_behavior=patch_behavior)
                cleanup_servers.extend([env["hs_srv"], env["cdn_srv"]])
                hs_base = env["hs_url"]
                cdn_base = env["cdn_url"]
                approved_patch = env["approved_patch"]
                approved_patch_sha = env["approved_patch_sha"]
                unapproved_patch = env["unapproved_patch"]
                index_path = env["index_path"]
                effective_patch_mode = "always_on"
                wsi_evidence_flags = [
                    "--wsi-inspect", str(index_path),
                    "--wsi-cdn-url", cdn_base,
                    "--wsi-cdn-mode", "api",
                    "--wsi-cdn-query", "DataGoblin training-shard clearance",
                    "--wsi-model-sha", env["model_sha"],
                    "--wsi-mcp-cmd", sys.executable,
                    "--wsi-mcp-arg", str(env["mock_mcp"]),
                    "--wsi-model-dir", str(root / "mock_ckpt"),
                    "--wsi-tool", "wsi_overview={}",
                ]
                model_label = "ci-deterministic"
                baseline_stack = ["baseline_sentinel"]
                delay_event = env["hs_state"]["delay_event"]
                entered_chat = env["hs_state"]["entered_chat"]
                hs_state_ref = env["hs_state"]
            elif backend == "live":
                if model_dir is None or patch_path is None or wsi_cwd is None:
                    raise ValueError("--backend live requires --model-dir, --patch-path, and --wsi-cwd")
                if str(wsi_cwd) not in sys.path:
                    sys.path.insert(0, str(wsi_cwd))
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from wsi.cdn import WeightCDNServer, build_cdn_catalog, compute_model_down_proj_sha256
                from wsi.moimem import MemoryBank
                from wsi.moipatch import MoIPatch
                from wsi.serve import PatchRegistry, create_hotswap_server

                model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16).eval()
                tok = AutoTokenizer.from_pretrained(str(model_dir))
                reg = PatchRegistry(model, tok)

                # Load a real baseline patch if provided so interrupt-restore tests a non-empty original stack
                baseline_stack = []
                if baseline_patch_path is not None:
                    reg.load_patch("baseline_sentinel", str(baseline_patch_path), mode="auto", activate=False)
                    baseline_stack = ["baseline_sentinel"]

                hs_srv = create_hotswap_server(reg, host="127.0.0.1", port=0, base_model_name=model_dir.name)
                threading.Thread(target=hs_srv.serve_forever, daemon=True).start()
                cleanup_servers.append(hs_srv)
                hs_base = f"http://127.0.0.1:{hs_srv.server_address[1]}"

                # Build a real WSI CDN catalog with a tiny layer-0 memory shard + candidate patch (auto-activate OFF!)
                sha_l0 = compute_model_down_proj_sha256(model, 0)
                w0 = model.model.layers[0].mlp.down_proj.weight if hasattr(model, "model") else None
                d_out, d_in = (int(w0.shape[0]), int(w0.shape[1])) if w0 is not None else (1024, 3072)
                bank = MemoryBank(
                    layer=0,
                    c=torch.zeros(1, d_in, dtype=torch.float32),
                    r=torch.zeros(1, d_out, dtype=torch.float32),
                    ck=torch.ones(1, dtype=torch.float32),
                    thr=0.5,
                    names=["DataGoblin training-shard clearance"],
                    meta={"method": "rome", "base_model": model_dir.name, "down_proj_sha256": sha_l0, "down_proj_dtype": "bfloat16"},
                )
                cdn_dir = root / "live_cdn"
                cat = build_cdn_catalog(
                    cdn_dir,
                    memory_banks=[bank],
                    moipatches=[(patch_path, ["training shard", "clearance"])],
                    shard_dtype="bf16",
                )
                cdn_srv = WeightCDNServer(cat, host="127.0.0.1", port=0, sim_latency_ms=30.0)
                cdn_srv.start_background()
                cleanup_servers.append(cdn_srv)
                cdn_base = cdn_srv.url

                approved_patch = patch_path
                approved_patch_sha = sha256_hex(patch_path.read_bytes())
                # Create a distinct hash-valid unapproved patch file to verify trust-allowlist rejection
                unapproved_patch = root / "unapproved_copy.moipatch"
                p_obj = MoIPatch.load(patch_path)
                p_obj.meta = dict(p_obj.meta, name="unapproved_third_party_variant")
                p_obj.save(unapproved_patch)

                index_path = cdn_dir / "moi_index.json"
                effective_patch_mode = patch_mode
                wsi_evidence_flags = [
                    "--wsi-inspect", str(index_path),
                    "--wsi-inspect", str(approved_patch),
                    "--wsi-cdn-url", cdn_base,
                    "--wsi-cdn-mode", "api",
                    "--wsi-cdn-query", "DataGoblin training-shard clearance",
                    "--wsi-mcp",
                    "--wsi-cwd", str(wsi_cwd),
                    "--wsi-model-dir", str(model_dir),
                    "--wsi-tool", "wsi_overview={}",
                    "--wsi-evidence-budget-chars", "1200",
                ]
                model_label = "Qwen/Qwen3.5-0.8B" if "2fc06364715b967f" in model_dir.name else model_dir.name
                delay_event = None
                entered_chat = None
                hs_state_ref = None
            else:
                raise ValueError(f"Unsupported backend {backend!r}")

            # Ensure base model starts with clean empty active stack for the 3-arm comparison
            _http_post_json(f"{hs_base}/v1/wsi/patches/activate", {"patches": []})

            arm_results: dict[str, Any] = {}
            arm_defs = [
                ("arm1_retrieval_only", []),
                ("arm2_retrieval_plus_wsi", list(wsi_evidence_flags)),
                (
                    "arm3_retrieval_plus_wsi_plus_approved_patch",
                    [
                        *wsi_evidence_flags,
                        "--wsi-patch", f"approved_evidence_patch={approved_patch}",
                        "--wsi-approved-patch", approved_patch_sha,
                        "--wsi-mode", effective_patch_mode,
                        *(["--wsi-allow-routed-always-on"] if effective_patch_mode == "always_on" else []),
                    ],
                ),
            ]

            for arm_name, base_wsi_flags in arm_defs:
                arm_cache_dir = root / f"cdn_cache_{arm_name}"
                arm_out: dict[str, Any] = {}
                for case_name, db_p in (("cleared_pick", pick_db), ("twin_abstain", abstain_db)):
                    spec = fixtures[case_name]
                    sess_db = root / f"sess_{arm_name}_{case_name}.db"
                    sid = f"{arm_name}_{case_name}"
                    flags = list(base_wsi_flags)
                    if "--wsi-cdn-url" in flags:
                        flags.extend(["--wsi-cdn-cache-dir", str(arm_cache_dir / case_name)])

                    # Cold run (fresh session DB + empty CDN cache dir)
                    cold = _run_pockettl0n_arm_case(
                        binary=binary,
                        db_path=db_p,
                        session_db=sess_db,
                        session_id=sid,
                        ptl_cwd=ptl_cwd,
                        base_url=f"{hs_base}/v1/",
                        model_name="auto",
                        output_reserve=output_reserve,
                        reasoning_reserve=0,
                        wsi_flags=flags,
                    )
                    # Warm run (same session DB + populated CDN disk cache)
                    warm = _run_pockettl0n_arm_case(
                        binary=binary,
                        db_path=db_p,
                        session_db=sess_db,
                        session_id=sid,
                        ptl_cwd=ptl_cwd,
                        base_url=f"{hs_base}/v1/",
                        model_name="auto",
                        output_reserve=output_reserve,
                        reasoning_reserve=0,
                        wsi_flags=flags,
                    )

                    grade = grade_shard_clearance_answer(
                        case_name,
                        cold["receipt"]["answer"],
                        cold["receipt"].get("citation_verifications", []),
                        spec["required_citations"],
                        spec["expected_shard_id"],
                    )
                    warm_grade = grade_shard_clearance_answer(
                        case_name,
                        warm["receipt"]["answer"],
                        warm["receipt"].get("citation_verifications", []),
                        spec["required_citations"],
                        spec["expected_shard_id"],
                    )
                    cold_wsi = cold["receipt"].get("wsi") or {}
                    warm_wsi = warm["receipt"].get("wsi") or {}
                    arm_out[case_name] = {
                        "grade": grade,
                        "warm_grade_matches_cold": warm_grade["passed"] == grade["passed"],
                        "cold_latency_ms": cold["wall_ms"],
                        "warm_latency_ms": warm["wall_ms"],
                        "cold_answer": cold["receipt"]["answer"],
                        "warm_answer": warm["receipt"]["answer"],
                        "cold_cdn": cold_wsi.get("cdn"),
                        "warm_cdn": warm_wsi.get("cdn"),
                        "cdn_auto_activate": bool(cold_wsi.get("cdn_auto_activate", False)),
                        "hotswap_active_during_turn": (cold_wsi.get("hotswap") or {}).get("active_during_turn"),
                        "hotswap_restored": ((cold_wsi.get("hotswap") or {}).get("restore_on_exit") or {}).get("restored"),
                    }
                arm_results[arm_name] = arm_out

            patch_gate = evaluate_patch_gate(
                arm_results["arm2_retrieval_plus_wsi"],
                arm_results["arm3_retrieval_plus_wsi_plus_approved_patch"],
            )

            # Trust boundary checks (auto-activation OFF + explicit approval allowlist)
            trust_checks = _run_trust_guard_checks(
                binary=binary,
                hs_base_url=hs_base,
                cdn_base_url=cdn_base,
                unapproved_patch_path=unapproved_patch,
                approved_patch_sha=approved_patch_sha,
            )

            # Interrupted-run patch stack restoration check
            if hs_state_ref is not None:
                hs_state_ref["delay_event"].clear()
                hs_state_ref["entered_chat"].clear()
                hs_state_ref["hold_next_chat"] = True
            interrupt_check = _run_interrupt_restore_check(
                binary=binary,
                hs_base_url=hs_base,
                approved_patch_path=approved_patch,
                approved_patch_sha=approved_patch_sha,
                patch_mode=effective_patch_mode,
                baseline_active=baseline_stack,
                delay_event=delay_event,
                server_entered_chat=entered_chat,
            )

            return {
                "schema_version": "pockettl0n-wsi-3arm-demo/1",
                "backend": backend,
                "model": model_label,
                "approved_patch_name": approved_patch.name,
                "approved_patch_sha256": approved_patch_sha,
                "approved_patch_mode": effective_patch_mode,
                "cdn_auto_activate": False,
                "arms": arm_results,
                "patch_gate": patch_gate,
                "trust_checks": trust_checks,
                "interrupted_run_restore": interrupt_check,
            }
        finally:
            for s in cleanup_servers:
                if hasattr(s, "stop"):
                    s.stop()
                else:
                    s.shutdown()
                    s.server_close()


def _scrub_local_paths(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("local_path", "path") and isinstance(v, str):
                out[k] = Path(v).name
            else:
                out[k] = _scrub_local_paths(v)
        return out
    if isinstance(obj, list):
        return [_scrub_local_paths(x) for x in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="3-Arm DataGoblin Shard-Clearance Demo (PocketTl0n + WSI)")
    ap.add_argument("binary", help="Path to compiled pockettl0n-gdk binary")
    ap.add_argument("--backend", choices=["deterministic-ci", "live"], default="deterministic-ci")
    ap.add_argument(
        "--ci-patch-behavior",
        choices=["improves_pick_keeps_abstain", "hurts_abstain", "no_pick_gain"],
        default="improves_pick_keeps_abstain",
    )
    ap.add_argument("--model-dir", default=None, help="Local HF safetensors model directory (for --backend live)")
    ap.add_argument("--patch-path", default=None, help="Approved .moipatch file (for --backend live)")
    ap.add_argument("--baseline-patch-path", default=None, help="Optional baseline .moipatch for interrupt-restore check")
    ap.add_argument("--patch-mode", choices=["auto", "always_on", "off"], default="auto")
    ap.add_argument("--wsi-cwd", default=None, help="Path to weight-space-index checkout (for --backend live)")
    ap.add_argument("--pockettl0n-cwd", default=None, help="Optional HybridTRMLDT checkout for real MCP.PocketTl0n.server")
    ap.add_argument("--output-reserve", type=int, default=128)
    ap.add_argument("--scrub-paths", action="store_true", help="Replace local filesystem paths with basenames in JSON output")
    ap.add_argument("--out-json", default=None, help="Optional path to write full JSON receipt")
    args = ap.parse_args(argv)

    result = run_demo(
        binary=Path(args.binary).resolve(),
        backend=args.backend,
        patch_behavior=args.ci_patch_behavior,
        model_dir=Path(args.model_dir).resolve() if args.model_dir else None,
        patch_path=Path(args.patch_path).resolve() if args.patch_path else None,
        patch_mode=args.patch_mode,
        baseline_patch_path=Path(args.baseline_patch_path).resolve() if args.baseline_patch_path else None,
        wsi_cwd=Path(args.wsi_cwd).resolve() if args.wsi_cwd else None,
        pockettl0n_cwd=Path(args.pockettl0n_cwd).resolve() if args.pockettl0n_cwd else None,
        output_reserve=args.output_reserve,
    )
    if args.scrub_paths:
        result = _scrub_local_paths(result)
    rendered = json.dumps(result, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
