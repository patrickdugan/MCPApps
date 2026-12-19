"""Tests for PocketTl0n PTL-04B Research-Memory Management Skill integration in DataGoblin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagoblin.research_memory_skill import (
    ResearchMemoryOfflineEnv,
    load_sanitized_dev_trajectories,
    validate_ptl04b_handoff,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HANDOFF_SCHEMA_PATH = REPO_ROOT / "schemas" / "data_corpus_handoff.schema.json"
SKILL_DIR = REPO_ROOT / "environments" / "pockettl0n_research_memory"


def test_handoff_validator_enforces_constitution_and_schema() -> None:
    valid = {
        "schema_version": "1.0",
        "handoff_id": "ptl04b_test_0001",
        "policy_version": "ptl-04b-v1",
        "policy_hash": "a" * 64,
        "source_dataset_manifest_sha256": "b" * 64,
        "sorter_output_is_authority": False,
        "released_lanes": {"research_memory_management": {"status": "evaluated"}},
        "evaluation_item_count": 94,
        "evaluation_commitment_hash": "c" * 64,
        "evaluation_items_exported_to_training": False,
        "raw_content_in_manifest": False,
        "larger_model_training_permitted": False,
        "next_gate": "cpu_discovery_or_granularity_redesign",
        "checkpoints_external_registry": {"weights_committed_to_git": False},
    }
    assert validate_ptl04b_handoff(valid) == []

    # Violating any safety invariant must be caught
    bad = dict(valid, raw_content_in_manifest=True, evaluation_items_exported_to_training=True)
    viols = validate_ptl04b_handoff(bad)
    assert len(viols) >= 2


def test_sanitized_trajectories_leakage_guard_and_offline_env(tmp_path: Path) -> None:
    good_path = tmp_path / "dev_trajs.jsonl"
    rec = {
        "task_id": "ptl4b_dev_001",
        "research_root": "TradeLayer-Rust",
        "split": "dev",
        "budget_tokens": 2048,
        "q_vec": [0.1] * 20,
        "gap_vec": [0.2] * 14,
        "n_candidates": 12,
        "action_label": "replace",
        "stop_target": 0.25,
        "expect_abstain": False,
        "positive_candidate_count": 2,
    }
    good_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    steps = load_sanitized_dev_trajectories(good_path)
    assert len(steps) == 1

    env = ResearchMemoryOfflineEnv(steps)
    obs = env.reset(0)
    assert obs["task_id"] == "ptl4b_dev_001"
    _, r_hit, done, info = env.step("replace")
    assert r_hit == 1.0 and done is True and info["matched_target"] is True
    _, r_abs, _, _ = env.step("abstain")
    assert r_abs == -1.0

    # Reject non-dev leakage
    bad_split = tmp_path / "bad_split.jsonl"
    bad_split.write_text(json.dumps(dict(rec, split="fresh_confirmation")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-dev split"):
        load_sanitized_dev_trajectories(bad_split)

    # Reject raw corpus text leakage
    bad_raw = tmp_path / "bad_raw.jsonl"
    bad_raw.write_text(json.dumps(dict(rec, text="private raw chunk")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden raw/oracle keys"):
        load_sanitized_dev_trajectories(bad_raw)


def test_committed_ptl04b_skill_package_if_present() -> None:
    handoff_file = SKILL_DIR / "datagoblin_handoff_v1.json"
    traj_file = SKILL_DIR / "datagoblin_dev_skill_trajectories.jsonl"
    if not handoff_file.is_file():
        pytest.skip("PTL-04B skill package not yet staged in environments/pockettl0n_research_memory")

    handoff = json.loads(handoff_file.read_text(encoding="utf-8"))
    assert validate_ptl04b_handoff(handoff) == []

    # Validate against official DataCorpusHandoff v1 JSON Schema if jsonschema installed
    try:
        import jsonschema  # type: ignore[import-untyped]
    except ImportError:
        jsonschema = None
    if jsonschema is not None and HANDOFF_SCHEMA_PATH.is_file():
        schema = json.loads(HANDOFF_SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.validate(instance=handoff, schema=schema)

    steps = load_sanitized_dev_trajectories(traj_file)
    assert len(steps) > 0
    env = ResearchMemoryOfflineEnv(steps)
    obs = env.reset(0)
    assert len(obs["q_vec"]) == 20
