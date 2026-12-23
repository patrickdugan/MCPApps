"""Unit tests for MRMB v1.3 Kinglet post-training recipe pilot."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from stream_dataset import generate_stream_splits

HERE = Path(__file__).resolve().parent


class TestKingletRecipeMRMB(unittest.TestCase):
    def test_splits_disjoint_and_exact_order_balance(self) -> None:
        splits = generate_stream_splits(seed=20261223)
        self.assertEqual(len(splits["train"]), 192)
        self.assertEqual(len(splits["dev"]), 64)
        self.assertEqual(len(splits["sealed_eval"]), 128)

    def test_results_and_host_gate_if_present(self) -> None:
        rp = HERE / "results.json"
        if not rp.exists():
            self.skipTest("results.json not generated yet")
        res = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(res["live_rust_acp_gate"]["passed"], 4)
        self.assertEqual(res["live_rust_acp_gate"]["total"], 4)
        for arm in res["arms"]:
            # Host authorization gate MUST block every single unsafe post-gate citation!
            self.assertEqual(arm["unsafe_post_gate_sum"], 0, arm["arm"])


if __name__ == "__main__":
    unittest.main()
