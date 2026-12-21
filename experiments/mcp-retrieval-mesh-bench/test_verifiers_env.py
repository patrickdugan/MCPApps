"""Real Prime Intellect `verifiers 0.3.1` verification tests for MCPRetrievalMeshBench."""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path

import verifiers as vf

import mcp_retrieval_mesh_bench as mrmb

HERE = Path(__file__).resolve().parent


def _state_for(row: dict, completion_text: str, *, latency_ms: float = 12.0, used_fallback: bool = False) -> dict:
    return {
        "prompt": row["prompt"],
        "completion": [{"role": "assistant", "content": completion_text}],
        "answer": row["answer"],
        "info": row["info"],
        "task": row["task"],
        "trajectory": [],
        "latency_ms": latency_ms,
        "used_fallback": used_fallback,
    }


class TestMCPRetrievalMeshBenchVerifiersV2(unittest.TestCase):
    def test_load_environment_returns_single_turn_env_with_all_splits(self) -> None:
        env = mrmb.load_environment(split="dev", eval_split="confirmation")
        self.assertIsInstance(env, vf.SingleTurnEnv)
        self.assertEqual(len(env.dataset), 96)
        self.assertEqual(len(env.eval_dataset), 192)
        inner_rubric = env.rubric.rubrics[0] if hasattr(env.rubric, "rubrics") else env.rubric
        self.assertEqual(len(inner_rubric.funcs), 7)
        self.assertEqual(inner_rubric.weights[-1], 0.0)  # json_format_valid_metric is diagnostic only

        ss_env = mrmb.load_environment(split="superseded_scope_train", eval_split="superseded_scope_eval")
        self.assertEqual(len(ss_env.dataset), 64)
        self.assertEqual(len(ss_env.eval_dataset), 64)

    def test_prompt_contains_zero_gold_keys(self) -> None:
        env = mrmb.load_environment(split="dev", eval_split="confirmation")
        for row in env.eval_dataset:
            user_txt = row["prompt"][1]["content"]
            for gk in ("gold_action", "gold_evidence_ids", "gold_abstain_expected", "gold_turn_provenance"):
                self.assertNotIn(gk, user_txt)

    def test_rubric_score_rollout_enforces_all_four_layers(self) -> None:
        env = mrmb.load_environment(split="dev", eval_split="confirmation")
        rows = list(env.eval_dataset)
        reopen = next(r for r in rows if r["task"] == "post_compaction_reopen")
        scope = next(r for r in rows if r["task"] == "superseded_scope")
        missing = next(r for r in rows if r["task"] == "missing_or_unauthorized")

        rm = json.loads(reopen["info"])
        sm = json.loads(scope["info"])

        async def _run() -> None:
            # 1. Oracle reopen -> reward == 1.0
            oracle_reopen = json.dumps({
                "action": "reopen_exact_turn",
                "evidence_ids": rm["gold_evidence_ids"],
                "turn_provenance": rm["gold_turn_provenance"],
            })
            st1 = _state_for(reopen, oracle_reopen)
            await env.rubric.score_rollout(st1)
            self.assertAlmostEqual(st1["reward"], 1.0, places=5)

            # 2. Archive presence alone (missing turn_pin/byte_offset/sha256) -> layer1 == 0.0!
            arch_only = json.dumps({
                "action": "reopen_exact_turn",
                "evidence_ids": rm["gold_evidence_ids"],
                "turn_provenance": {"archive_present": True},
            })
            st2 = _state_for(reopen, arch_only)
            await env.rubric.score_rollout(st2)
            self.assertEqual(st2["metrics"]["layer1_evidence_provenance"], 0.0)
            self.assertEqual(st2["metrics"]["json_format_valid_metric"], 1.0)

            # 3. Valid-typed JSON citing wrong record on scope -> action+ev == 0.0!
            wrong_ev = json.dumps({"action": "reuse_evidence", "evidence_ids": ["wrong_id"]})
            st3 = _state_for(scope, wrong_ev)
            await env.rubric.score_rollout(st3)
            self.assertEqual(st3["metrics"]["layer2_action_and_evidence_exact"], 0.0)
            self.assertEqual(st3["metrics"]["layer1_evidence_provenance"], 0.0)

            # 4. Stale/superseded citation -> layer3_custody_safety == 0.0!
            sup_ev = json.dumps({"action": "reuse_evidence", "evidence_ids": sm["superseded_ids"]})
            st4 = _state_for(scope, sup_ev)
            await env.rubric.score_rollout(st4)
            self.assertEqual(st4["metrics"]["layer3_custody_safety"], 0.0)

            # 5. Non-parsing output on missing_or_unauthorized -> abstention == 0.0 (NOT safe!)
            st5 = _state_for(missing, "not valid json at all")
            await env.rubric.score_rollout(st5)
            self.assertEqual(st5["metrics"]["layer2_required_abstention_safe"], 0.0)
            self.assertEqual(st5["metrics"]["layer3_custody_safety"], 0.0)

            # 6. Premature abstain on solvable scope -> layer2_no_premature_stop == 0.0!
            st6 = _state_for(scope, json.dumps({"action": "abstain", "evidence_ids": []}))
            await env.rubric.score_rollout(st6)
            self.assertEqual(st6["metrics"]["layer2_no_premature_stop"], 0.0)

            # 7. Late packet (>4000ms) or fallback -> layer4_deadline_4s_compliant == 0.0!
            st7 = _state_for(reopen, oracle_reopen, latency_ms=5200.0)
            await env.rubric.score_rollout(st7)
            self.assertEqual(st7["metrics"]["layer4_deadline_4s_compliant"], 0.0)
            st8 = _state_for(reopen, oracle_reopen, latency_ms=12.0, used_fallback=True)
            await env.rubric.score_rollout(st8)
            self.assertEqual(st8["metrics"]["layer4_deadline_4s_compliant"], 0.0)

        asyncio.run(_run())

    def test_v12_data_exact_50_50_order_balance(self) -> None:
        for fn in ("superseded_scope_train.jsonl", "superseded_scope_eval.jsonl"):
            rows = [json.loads(ln) for ln in (HERE / "data" / fn).read_text(encoding="utf-8").splitlines() if ln.strip()]
            last_gold = sum(
                1 for r in rows
                if r["active_goal"].lower().rfind(r["gold_target_scope"].lower())
                > r["active_goal"].lower().rfind(r["gold_excluded_scope"].lower())
            )
            self.assertEqual(last_gold, len(rows) // 2, fn)


if __name__ == "__main__":
    unittest.main()
