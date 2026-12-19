"""Tests for DataGoblin PTL-06 Hierarchical Discovery Skill & Local-Model Bridge."""

from __future__ import annotations

from pathlib import Path

from datagoblin.dual_loop_research_memory_skill import DiscoveryStepRecord
from datagoblin.hierarchical_discovery_skill import (
    HIERARCHY_LEVELS,
    SPECIALIZED_QUERY_PATHS,
    LocalModelPocketTl0nBridge,
    NavigationDecision,
    load_ptl06_bridge_from_dir,
)


def _sample_handoff() -> dict:
    return {
        "schema_version": "1.0",
        "handoff_id": "ptl06_hierarchical_test",
        "policy_version": "ptl-06-hierarchical-v1",
        "policy_hash": "a" * 64,
        "source_dataset_manifest_sha256": "b" * 64,
        "sorter_evaluation_hash": "c" * 64,
        "sorter_output_is_authority": False,
        "released_lanes": {
            "hierarchical_discovery_and_action_utility": {
                "default_policy_preserved": "fixed_budget_replacement",
            }
        },
        "evaluation_item_count": 96,
        "evaluation_commitment_hash": "d" * 64,
        "evaluation_items_exported_to_training": False,
        "raw_content_in_manifest": False,
        "larger_model_training_permitted": False,
        "next_gate": "cpu_workspace_and_optional_bonsai_qual",
        "checkpoints_external_registry": {"weights_committed_to_git": False},
    }


def test_hierarchical_env_and_local_model_bridge() -> None:
    steps = [
        DiscoveryStepRecord(
            task_id="t1",
            research_root="RootA",
            round_idx=1,
            obs=(0.2,) * 20,
            best_action="exact_id_lookup",
            action_rewards={"exact_id_lookup": 0.40, "traverse_dependency": 0.10, "stop": 0.0},
            gold_recall_before=0.5,
        ),
        DiscoveryStepRecord(
            task_id="t2",
            research_root="RootB",
            round_idx=2,
            obs=(0.8,) * 20,
            best_action="stop",
            action_rewards={"exact_id_lookup": -0.02, "stop": 0.02},
            gold_recall_before=1.0,
        ),
    ]
    bridge = LocalModelPocketTl0nBridge(handoff=_sample_handoff(), discovery_steps=steps)
    contract = bridge.skill_contract()
    assert tuple(contract["hierarchy_levels"]) == HIERARCHY_LEVELS
    assert tuple(contract["specialized_query_paths"]) == SPECIALIZED_QUERY_PATHS
    assert contract["navigation_decoupled_from_packing"] is True
    assert contract["default_production_policy"] == "fixed_budget_replacement"

    ev = bridge.env.evaluate_navigation_policy(lambda obs: "stop" if obs["round"] >= 2 else "exact_id_lookup")
    assert ev["balanced_accuracy"] >= 0.99
    assert ev["mean_counterfactual_regret"] <= 1e-6

    dec = NavigationDecision(
        query_path="exact_identifier",
        action="exact_id_lookup",
        context_mode="full_synthesis",
        estimated_utility=0.4,
    )
    req = bridge.build_mcp_expand_request("snap123", "Find PTL-06 receipt", decision=dec)
    assert req["tool"] == "expand_context"
    assert req["arguments"]["policy"] == "fixed_budget_replacement"
    assert req["arguments"]["research_mode"] == "full_synthesis"
    assert req["arguments"]["initial_budget_tokens"] == 100000


def test_committed_ptl06_bridge_bundle_if_present() -> None:
    env_dir = Path(__file__).resolve().parents[1] / "environments" / "pockettl0n_research_memory"
    if not (env_dir / "ptl06_hierarchical_handoff_v1.json").is_file():
        return
    bridge = load_ptl06_bridge_from_dir(env_dir)
    assert len(bridge.env) >= 50
    assert bridge.skill_contract()["default_production_policy"] == "fixed_budget_replacement"
