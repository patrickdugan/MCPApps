"""DataGoblin integration for PocketTl0n PTL-04B Research-Memory Management Skill.

Enforces ``DataGoblin/AGENTS.md`` invariants:
  - Public typed contracts & sanitized ``dev``-only offline trajectories only.
  - Strict validation against ``schemas/data_corpus_handoff.schema.json``
    (``raw_content_in_manifest=false``, ``evaluation_items_exported_to_training=false``,
    ``sorter_output_is_authority=false``, ``larger_model_training_permitted=false``).
  - External checkpoint SHA-256 registry only (never committing weight binaries to Git).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SKILL_ACTIONS: tuple[str, ...] = (
    "retrieve",
    "retain",
    "replace",
    "refine",
    "stop",
    "abstain",
)


@dataclass(frozen=True)
class ResearchMemoryTrajectoryStep:
    """One sanitized ``dev``-only offline transition from PocketTl0n PTL-04B."""

    task_id: str
    research_root: str
    split: str
    budget_tokens: int
    q_vec: tuple[float, ...]
    gap_vec: tuple[float, ...]
    n_candidates: int
    action_label: str
    stop_target: float
    expect_abstain: bool
    positive_candidate_count: int


def validate_ptl04b_handoff(handoff: dict[str, Any]) -> list[str]:
    """Validate a PTL-04B handoff dict against DataCorpusHandoff v1 invariants.

    Returns a list of violation strings (empty means strictly compliant).
    """
    violations: list[str] = []
    if handoff.get("schema_version") != "1.0":
        violations.append("schema_version must equal '1.0'")
    for key in ("handoff_id", "policy_version", "next_gate"):
        val = handoff.get(key)
        if not isinstance(val, str) or not val:
            violations.append(f"{key} must be a non-empty string")
    for key in ("policy_hash", "source_dataset_manifest_sha256", "evaluation_commitment_hash"):
        val = handoff.get(key)
        if not isinstance(val, str) or not SHA256_HEX_RE.match(val):
            violations.append(f"{key} must be a 64-char lowercase hex sha256")
    for false_const in (
        "sorter_output_is_authority",
        "evaluation_items_exported_to_training",
        "raw_content_in_manifest",
        "larger_model_training_permitted",
    ):
        if handoff.get(false_const) is not False:
            violations.append(f"{false_const} must be strictly False")
    if not isinstance(handoff.get("released_lanes"), dict):
        violations.append("released_lanes must be an object")
    eval_n = handoff.get("evaluation_item_count")
    if not isinstance(eval_n, int) or isinstance(eval_n, bool) or eval_n < 0:
        violations.append("evaluation_item_count must be a non-negative integer")
    ckpt_reg = handoff.get("checkpoints_external_registry")
    if isinstance(ckpt_reg, dict) and ckpt_reg.get("weights_committed_to_git") is not False:
        violations.append("checkpoints_external_registry.weights_committed_to_git must be False")
    return violations


def load_sanitized_dev_trajectories(jsonl_path: str | Path) -> list[ResearchMemoryTrajectoryStep]:
    """Load sanitized ``dev``-only trajectory records, rejecting any leakage or raw text."""
    steps: list[ResearchMemoryTrajectoryStep] = []
    forbidden_keys = {"text", "query", "prompt", "answer", "raw_text", "gold_evidence_ids"}
    for line_no, raw in enumerate(Path(jsonl_path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        if rec.get("split") != "dev":
            raise ValueError(f"Line {line_no}: non-dev split {rec.get('split')!r} in training trajectories")
        leaked = forbidden_keys & set(rec.keys())
        if leaked:
            raise ValueError(f"Line {line_no}: forbidden raw/oracle keys present: {sorted(leaked)}")
        act = str(rec["action_label"])
        if act not in SKILL_ACTIONS:
            raise ValueError(f"Line {line_no}: invalid action_label {act!r}")
        steps.append(
            ResearchMemoryTrajectoryStep(
                task_id=str(rec["task_id"]),
                research_root=str(rec["research_root"]),
                split="dev",
                budget_tokens=int(rec["budget_tokens"]),
                q_vec=tuple(float(x) for x in rec["q_vec"]),
                gap_vec=tuple(float(x) for x in rec["gap_vec"]),
                n_candidates=int(rec["n_candidates"]),
                action_label=act,
                stop_target=float(rec["stop_target"]),
                expect_abstain=bool(rec["expect_abstain"]),
                positive_candidate_count=int(rec["positive_candidate_count"]),
            )
        )
    return steps


class ResearchMemoryOfflineEnv:
    """Deterministic offline DataGoblin skill environment over sanitized PTL-04B trajectories."""

    def __init__(self, trajectories: list[ResearchMemoryTrajectoryStep]) -> None:
        if not trajectories:
            raise ValueError("trajectories must be non-empty")
        self._trajectories = list(trajectories)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._trajectories)

    def reset(self, index: int = 0) -> dict[str, Any]:
        self._cursor = index % len(self._trajectories)
        st = self._trajectories[self._cursor]
        return {
            "task_id": st.task_id,
            "research_root": st.research_root,
            "budget_tokens": st.budget_tokens,
            "q_vec": st.q_vec,
            "gap_vec": st.gap_vec,
            "n_candidates": st.n_candidates,
        }

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Score an action against the counterfactual target utility of the current episode."""
        if action not in SKILL_ACTIONS:
            raise ValueError(f"Unknown research-memory action: {action!r}")
        st = self._trajectories[self._cursor]
        if action == st.action_label:
            reward = 1.0
        elif st.expect_abstain and action != "abstain":
            reward = -0.8
        elif (not st.expect_abstain) and action == "abstain":
            reward = -1.0
        elif action == "stop" and st.stop_target >= 0.7:
            reward = 0.5
        else:
            reward = -0.25
        info = {
            "task_id": st.task_id,
            "target_action": st.action_label,
            "matched_target": action == st.action_label,
            "positive_candidate_count": st.positive_candidate_count,
        }
        next_obs = self.reset(self._cursor + 1)
        return next_obs, reward, True, info
