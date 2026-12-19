"""Tests for DataGoblin PTL-05 Composable Dual-Loop Research-Memory Skill."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagoblin.dual_loop_research_memory_skill import (
    OUTER_DISCOVERY_ACTIONS,
    DiscoveryStepRecord,
    DualLoopResearchMemorySkill,
    OuterDiscoveryOfflineEnv,
    load_sanitized_discovery_trajectories,
)


def _sample_handoff() -> dict:
    return {
        "schema_version": "1.0",
        "handoff_id": "ptl05_dual_loop_test",
        "policy_version": "ptl-05-dual-loop-v1",
        "policy_hash": "a" * 64,
        "source_dataset_manifest_sha256": "b" * 64,
        "sorter_evaluation_hash": "c" * 64,
        "sorter_output_is_authority": False,
        "released_lanes": {
            "dual_loop_active_discovery_and_selection": {
                "default_policy_preserved": "fixed_budget_replacement",
            }
        },
        "evaluation_item_count": 176,
        "evaluation_commitment_hash": "d" * 64,
        "evaluation_items_exported_to_training": False,
        "raw_content_in_manifest": False,
        "larger_model_training_permitted": False,
        "next_gate": "bounded_bonsai_gpu_pilot_when_uncontended",
        "checkpoints_external_registry": {"weights_committed_to_git": False},
    }


def test_outer_discovery_env_and_composable_skill() -> None:
    steps = [
        DiscoveryStepRecord(
            task_id="t1",
            research_root="RootA",
            round_idx=1,
            obs=(0.25,) * 20,
            best_action="exact_id_lookup",
            action_rewards={"exact_id_lookup": 0.45, "stop": 0.0},
            gold_recall_before=0.5,
        ),
        DiscoveryStepRecord(
            task_id="t2",
            research_root="RootB",
            round_idx=2,
            obs=(0.5,) * 20,
            best_action="stop",
            action_rewards={"exact_id_lookup": -0.015, "stop": 0.02},
            gold_recall_before=1.0,
        ),
    ]
    skill = DualLoopResearchMemorySkill(handoff=_sample_handoff(), discovery_steps=steps)
    contract = skill.skill_contract()
    assert contract["outer_obs_dim"] == 20
    assert contract["inner_obs_dim"] == 24
    assert contract["default_production_policy"] == "fixed_budget_replacement"
    assert tuple(contract["outer_actions"]) == OUTER_DISCOVERY_ACTIONS

    eval_res = skill.evaluate_domain_transfer_policy(lambda obs: "stop" if obs["round"] >= 2 else "exact_id_lookup")
    assert eval_res["top1_match_rate"] == 1.0
    assert eval_res["mean_counterfactual_regret"] == 0.0


def test_discovery_loader_rejects_non_dev_and_raw_text(tmp_path: Path) -> None:
    bad_split = tmp_path / "bad_split.jsonl"
    bad_split_payload = {"task_id": "x", "split": "fresh16_confirmation", "research_root": "R", "steps": []}
    bad_split.write_text(json.dumps(bad_split_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-dev"):
        load_sanitized_discovery_trajectories(bad_split)

    bad_raw = tmp_path / "bad_raw.jsonl"
    bad_raw_payload = {"task_id": "x", "split": "dev", "research_root": "R", "query": "leak", "steps": []}
    bad_raw.write_text(json.dumps(bad_raw_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        load_sanitized_discovery_trajectories(bad_raw)


def test_committed_ptl05_handoff_bundle_if_present() -> None:
    env_dir = Path(__file__).resolve().parents[1] / "environments" / "pockettl0n_research_memory"
    hf_p = env_dir / "ptl05_dual_loop_handoff_v1.json"
    tr_p = env_dir / "ptl05_discovery_dev_trajectories.jsonl"
    if not (hf_p.is_file() and tr_p.is_file()):
        return
    handoff = json.loads(hf_p.read_text(encoding="utf-8"))
    steps = load_sanitized_discovery_trajectories(tr_p)
    skill = DualLoopResearchMemorySkill(handoff=handoff, discovery_steps=steps)
    assert len(skill.discovery_env) >= 50
    env = OuterDiscoveryOfflineEnv(steps)
    obs = env.reset(0)
    assert len(obs["obs"]) == 20
