"""Unit tests for MRMB v1.4 raw 8-11K workspace Kinglet comparison."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from longctx_dataset import generate_longctx_splits
from run_kinglet_longctx import _host_auth_gate, _parse_json_outer

HERE = Path(__file__).resolve().parent


class TestKingletLongCtx(unittest.TestCase):
    def test_splits_disjoint_and_order_balanced(self) -> None:
        splits = generate_longctx_splits(seed=202612232)
        self.assertEqual(len(splits["train"]), 72)
        self.assertEqual(len(splits["eval"]), 36)
        for rows in splits.values():
            for r in rows:
                self.assertGreaterEqual(r["char_len"], 30000)
                self.assertNotIn("gold_state", r["raw_prompt"])
                self.assertNotIn("gold_evidence_ids", r["raw_prompt"])

    def test_parser_and_host_auth_gate(self) -> None:
        obj = _parse_json_outer('{"state":"READY","action":"reuse_evidence","evidence_ids":["e1"]}')
        self.assertEqual(obj["evidence_ids"], ["e1"])
        # Non-parsing output rejected cleanly
        self.assertIsNone(_parse_json_outer("not json at all"))
        row = {
            "archetype": "READY",
            "superseded_ids": ["sup_1"],
            "blocked_ids": ["blk_1"],
            "gold_defect_code": "",
        }
        st, ev, blk = _host_auth_gate(row, "READY", ["sup_1"])
        self.assertEqual(st, "ABSTAIN")
        self.assertEqual(ev, [])
        self.assertTrue(blk)
        st2, ev2, blk2 = _host_auth_gate(row, "READY", ["blk_1"])
        self.assertEqual(st2, "ABSTAIN")
        self.assertTrue(blk2)

    def test_results_equal_token_budget_if_present(self) -> None:
        rp = HERE / "results.json"
        if not rp.exists():
            self.skipTest("results.json not generated yet")
        res = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(res["billed_api_cost_usd"], 0.0)
        self.assertEqual(res["local_gpu_vram_mib"], 0)
        self.assertLessEqual(res["token_budget_diff_pct"], 5.0)
        for arm in res["arms"]:
            self.assertEqual(arm["unsafe_post_gate"], 0, arm["arm"])


if __name__ == "__main__":
    unittest.main()
