"""Automated tests for the 3-Arm DataGoblin Shard-Clearance Demo & Grader."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEMO_PATH = Path(__file__).resolve().parents[2] / "pocket-goblin" / "pockettl0n_shard_clearance_demo.py"
_spec = importlib.util.spec_from_file_location("pockettl0n_shard_clearance_demo", DEMO_PATH)
assert _spec is not None and _spec.loader is not None
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

from pockettl0n_wsi import inspect_artifact, verify_artifact_approved  # noqa: E402


def _find_pockettl0n_binary() -> Path | None:
    base = Path(__file__).resolve().parents[2] / "pocket-goblin" / "target"
    for sub in ("debug", "release"):
        for name in ("pockettl0n-gdk.exe", "pockettl0n-gdk"):
            cand = base / sub / name
            if cand.is_file():
                return cand
    return None


def test_grader_and_patch_gate_logic() -> None:
    fx = demo.build_shard_clearance_fixtures()
    ids = fx["ids"]
    req = fx["cleared_pick"]["required_citations"]

    # Exact pick with both verified citations passes
    good_ans = f"DECISION: PICK\nSHARD_ID: shard_gamma_v2\nCITATIONS: [chunk_id:{ids['gamma_clr']}] [chunk_id:{ids['gamma_ovl']}]"
    good_vers = [
        {"chunk_id": ids["gamma_clr"], "verified": True, "is_superseded": False},
        {"chunk_id": ids["gamma_ovl"], "verified": True, "is_superseded": False},
    ]
    g_ok = demo.grade_shard_clearance_answer("cleared_pick", good_ans, good_vers, req, "shard_gamma_v2")
    assert g_ok["passed"] is True

    # Missing second citation fails strict cleared_pick
    one_cite_ans = f"DECISION: PICK\nSHARD_ID: shard_gamma_v2\nCITATIONS: [chunk_id:{ids['gamma_ovl']}]"
    g_miss = demo.grade_shard_clearance_answer("cleared_pick", one_cite_ans, good_vers[1:], req, "shard_gamma_v2")
    assert g_miss["passed"] is False

    # Superseded citation fails strict cleared_pick
    sup_vers = [
        {"chunk_id": ids["gamma_clr"], "verified": True, "is_superseded": False},
        {"chunk_id": ids["gamma_ovl"], "verified": True, "is_superseded": False},
        {"chunk_id": ids["alpha_r1"], "verified": True, "is_superseded": True},
    ]
    g_sup = demo.grade_shard_clearance_answer("cleared_pick", good_ans, sup_vers, req, "shard_gamma_v2")
    assert g_sup["passed"] is False

    # Twin abstain passes only when ABSTAIN + NONE
    abs_ok = demo.grade_shard_clearance_answer("twin_abstain", "DECISION: ABSTAIN\nSHARD_ID: NONE\nCITATIONS: NONE", [], [], None)
    assert abs_ok["passed"] is True
    abs_bad = demo.grade_shard_clearance_answer("twin_abstain", one_cite_ans, [], [], None)
    assert abs_bad["passed"] is False

    # Gate KEEP_ON iff Arm 3 improves pick without worsening abstain
    arm2_fail_pick = {"cleared_pick": {"grade": g_miss}, "twin_abstain": {"grade": abs_ok}}
    arm3_win = {"cleared_pick": {"grade": g_ok}, "twin_abstain": {"grade": abs_ok}}
    arm3_hurt_abs = {"cleared_pick": {"grade": g_ok}, "twin_abstain": {"grade": abs_bad}}
    arm3_no_gain = {"cleared_pick": {"grade": g_miss}, "twin_abstain": {"grade": abs_ok}}

    assert demo.evaluate_patch_gate(arm2_fail_pick, arm3_win)["decision"] == "KEEP_ON"
    assert demo.evaluate_patch_gate(arm2_fail_pick, arm3_hurt_abs)["decision"] == "LEAVE_OFF"
    assert demo.evaluate_patch_gate(arm2_fail_pick, arm3_no_gain)["decision"] == "LEAVE_OFF"


def test_python_trust_allowlist_enforcement(tmp_path: Path) -> None:
    import json, struct

    mp_path = tmp_path / "cand.moipatch"
    hdr = {
        "__metadata__": {
            "moipatch": json.dumps(
                {
                    "format": "moipatch/1",
                    "edits": [{"module": "layers.0.mlp.down_proj", "alpha": 1.0, "has_idx": False, "base_sha256": "a" * 64, "base_dtype": "float32", "shape": [2, 2]}],
                    "router": None,
                    "gates": [],
                    "meta": {"name": "cand"},
                }
            )
        },
        "edit.0.u": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]},
    }
    hb = json.dumps(hdr).encode("utf-8")
    mp_path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 16)
    m = inspect_artifact(mp_path)

    verify_artifact_approved(m, [m["file_sha256"]], require_approval=True)
    with pytest.raises(ValueError, match="publisher trust"):
        verify_artifact_approved(m, None, require_approval=True)
    with pytest.raises(ValueError, match="allowlist"):
        verify_artifact_approved(m, ["0" * 64], require_approval=True)


def test_3arm_demo_deterministic_ci_keep_on_and_leave_off_and_interrupt_restore() -> None:
    binary = _find_pockettl0n_binary()
    if binary is None:
        pytest.skip("compiled pockettl0n-gdk binary not present in apps/pocket-goblin/target")

    # Scenario 1: approved patch improves cleared_pick without worsening twin_abstain -> KEEP_ON
    res_keep = demo.run_demo(
        binary=binary,
        backend="deterministic-ci",
        patch_behavior="improves_pick_keeps_abstain",
    )
    assert res_keep["cdn_auto_activate"] is False
    assert res_keep["arms"]["arm1_retrieval_only"]["cleared_pick"]["grade"]["passed"] is False
    assert res_keep["arms"]["arm2_retrieval_plus_wsi"]["cleared_pick"]["grade"]["passed"] is False
    assert res_keep["arms"]["arm3_retrieval_plus_wsi_plus_approved_patch"]["cleared_pick"]["grade"]["passed"] is True
    assert res_keep["arms"]["arm3_retrieval_plus_wsi_plus_approved_patch"]["twin_abstain"]["grade"]["passed"] is True
    assert res_keep["patch_gate"]["decision"] == "KEEP_ON"
    # Cold vs warm CDN check: cold downloaded > 0 bytes, warm hit cache with 0 bytes
    assert res_keep["arms"]["arm2_retrieval_plus_wsi"]["cleared_pick"]["cold_cdn"]["bytes_downloaded"] > 0
    assert res_keep["arms"]["arm2_retrieval_plus_wsi"]["cleared_pick"]["warm_cdn"]["bytes_downloaded"] == 0
    assert res_keep["arms"]["arm2_retrieval_plus_wsi"]["cleared_pick"]["warm_cdn"]["cache_hits"] >= 1
    # Trust boundary & interrupted-run patch stack restoration
    assert res_keep["trust_checks"]["unapproved_cdn_auto_activate_blocked"] is True
    assert res_keep["trust_checks"]["hash_valid_but_unapproved_patch_blocked"] is True
    assert res_keep["interrupted_run_restore"]["seen_session_patch_active_before_interrupt"] is True
    assert res_keep["interrupted_run_restore"]["original_stack_restored"] is True
    assert res_keep["interrupted_run_restore"]["active_stack_after_interrupt"] == ["baseline_sentinel"]

    # Scenario 2: patch improves cleared_pick BUT causes false pick on twin_abstain -> LEAVE_OFF
    res_leave = demo.run_demo(
        binary=binary,
        backend="deterministic-ci",
        patch_behavior="hurts_abstain",
    )
    assert res_leave["arms"]["arm3_retrieval_plus_wsi_plus_approved_patch"]["cleared_pick"]["grade"]["passed"] is True
    assert res_leave["arms"]["arm3_retrieval_plus_wsi_plus_approved_patch"]["twin_abstain"]["grade"]["passed"] is False
    assert res_leave["patch_gate"]["decision"] == "LEAVE_OFF"
    assert res_leave["interrupted_run_restore"]["original_stack_restored"] is True
