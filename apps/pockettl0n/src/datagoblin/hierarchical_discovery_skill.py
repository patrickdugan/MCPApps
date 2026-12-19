"""DataGoblin PTL-06 Hierarchical Research Discovery Skill & Local-Model Bridge.

Exports PocketTl0n's hierarchical discovery environment, counterfactual action-utility
labels, and a lightweight local-model bridge allowing small local models to train
research navigation independently of evidence packing and answer generation.

Strictly preserves DataCorpusHandoff v1 invariants (zero raw corpus text, dev-only
trajectories, zero weight binaries committed to Git, fixed_budget_replacement default).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datagoblin.dual_loop_research_memory_skill import (
    OUTER_DISCOVERY_ACTIONS,
    DiscoveryStepRecord,
    load_sanitized_discovery_trajectories,
)
from datagoblin.research_memory_skill import validate_ptl04b_handoff

HIERARCHY_LEVELS: tuple[str, ...] = (
    "research_program",
    "repository",
    "research_direction",
    "experiment",
    "artifact",
    "evidence_chunk",
)

SPECIALIZED_QUERY_PATHS: tuple[str, ...] = (
    "exact_identifier",
    "numerical_result",
    "historical_reconstruction",
    "conceptual_question",
    "cross_repo_dependency",
    "conflict_and_supersession",
)

CONTEXT_MODES: tuple[str, ...] = ("compact", "standard", "deep_research", "full_synthesis")


@dataclass(frozen=True)
class NavigationDecision:
    """One decoupled research-navigation action chosen independently of packing/answering."""

    query_path: str
    action: str
    context_mode: str
    estimated_utility: float


class HierarchicalDiscoveryOfflineEnv:
    """Offline DataGoblin environment for training decoupled hierarchical research navigation."""

    def __init__(self, steps: list[DiscoveryStepRecord]) -> None:
        if not steps:
            raise ValueError("steps must be non-empty")
        self._steps = list(steps)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._steps)

    def reset(self, index: int = 0) -> dict[str, Any]:
        self._cursor = index % len(self._steps)
        st = self._steps[self._cursor]
        return {
            "task_id": st.task_id,
            "research_root": st.research_root,
            "round": st.round_idx,
            "obs": st.obs,
            "hierarchy_levels": HIERARCHY_LEVELS,
            "action_space": OUTER_DISCOVERY_ACTIONS,
        }

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if action not in OUTER_DISCOVERY_ACTIONS:
            raise ValueError(f"Unknown action: {action!r}")
        st = self._steps[self._cursor]
        reward = float(st.action_rewards.get(action, -0.05))
        best_r = max(st.action_rewards.values()) if st.action_rewards else 0.0
        regret = max(0.0, round(best_r - reward, 5))
        info = {
            "task_id": st.task_id,
            "research_root": st.research_root,
            "target_action": st.best_action,
            "matched_best": action == st.best_action,
            "counterfactual_regret": regret,
            "action_utilities": dict(st.action_rewards),
        }
        next_obs = self.reset(self._cursor + 1)
        return next_obs, reward, action == "stop", info

    def evaluate_navigation_policy(self, policy_fn: Any) -> dict[str, Any]:
        """Evaluate a decoupled navigation policy on balanced accuracy, entropy & regret."""
        per_cls_tot: dict[str, int] = {a: 0 for a in OUTER_DISCOVERY_ACTIONS}
        per_cls_hit: dict[str, int] = {a: 0 for a in OUTER_DISCOVERY_ACTIONS}
        pred_cnt: dict[str, int] = {a: 0 for a in OUTER_DISCOVERY_ACTIONS}
        regrets: list[float] = []
        for i in range(len(self._steps)):
            obs = self.reset(i)
            act = str(policy_fn(obs))
            _, _, _, info = self.step(act)
            tgt = str(info["target_action"])
            per_cls_tot[tgt] += 1
            pred_cnt[act] += 1
            if info["matched_best"]:
                per_cls_hit[tgt] += 1
            regrets.append(float(info["counterfactual_regret"]))
        recalls = [per_cls_hit[a] / per_cls_tot[a] for a in OUTER_DISCOVERY_ACTIONS if per_cls_tot[a] > 0]
        tot = max(1, len(self._steps))
        ent = (
            -sum((c / tot) * math.log(max(1e-12, c / tot)) for c in pred_cnt.values() if c > 0)
            / math.log(len(OUTER_DISCOVERY_ACTIONS))
        )
        return {
            "n_steps": len(self._steps),
            "balanced_accuracy": round(sum(recalls) / max(1, len(recalls)), 4),
            "mean_counterfactual_regret": round(sum(regrets) / tot, 5),
            "normalized_action_entropy": round(ent, 4),
            "distinct_actions_predicted": sum(1 for c in pred_cnt.values() if c > 0),
        }


class LocalModelPocketTl0nBridge:
    """Clean typed bridge allowing a small local model to invoke PocketTl0n MCP/workspace tools.

    Decouples three stages cleanly:
      1. Navigation (outer query planning / hierarchical routing)
      2. Deterministic packing (`fixed_budget_replacement`, default production policy)
      3. Grounded generation (local Bonsai or future DataGoblin OpenAI-compatible endpoint)
    """

    def __init__(
        self,
        *,
        handoff: dict[str, Any],
        discovery_steps: list[DiscoveryStepRecord],
        default_context_mode: str = "standard",
    ) -> None:
        violations = validate_ptl04b_handoff(handoff)
        if violations:
            raise ValueError(f"Invalid DataCorpusHandoff v1 manifest: {violations}")
        if default_context_mode not in CONTEXT_MODES:
            raise ValueError(f"Invalid context_mode: {default_context_mode!r}")
        self.handoff = handoff
        self.env = HierarchicalDiscoveryOfflineEnv(discovery_steps)
        self.default_context_mode = default_context_mode

    def build_mcp_expand_request(
        self,
        snapshot: str,
        query: str,
        *,
        decision: NavigationDecision | None = None,
        mandatory_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build a valid PocketTl0n MCP `expand_context` payload preserving fixed_budget_replacement."""
        mode = decision.context_mode if decision is not None else self.default_context_mode
        budgets = {"compact": 2048, "standard": 8192, "deep_research": 32768, "full_synthesis": 100000}
        return {
            "tool": "expand_context",
            "arguments": {
                "snapshot": snapshot,
                "query": query,
                "policy": "fixed_budget_replacement",
                "research_mode": mode,
                "initial_budget_tokens": budgets[mode],
                "max_budget_tokens": budgets[mode],
                "mandatory_ids": list(mandatory_ids or []),
            },
        }

    def skill_contract(self) -> dict[str, Any]:
        return {
            "skill_id": "pockettl0n.hierarchical_discovery_planner.v1",
            "policy_version": self.handoff["policy_version"],
            "hierarchy_levels": list(HIERARCHY_LEVELS),
            "specialized_query_paths": list(SPECIALIZED_QUERY_PATHS),
            "context_modes": list(CONTEXT_MODES),
            "navigation_decoupled_from_packing": True,
            "default_production_policy": "fixed_budget_replacement",
            "n_dev_steps": len(self.env),
            "evaluation_commitment_hash": self.handoff["evaluation_commitment_hash"],
            "sorter_output_is_authority": False,
        }


def load_ptl06_bridge_from_dir(env_dir: str | Path) -> LocalModelPocketTl0nBridge:
    """Load the committed PTL-06 DataCorpusHandoff v1 and sanitized dev trajectories."""
    d = Path(env_dir)
    handoff = json.loads((d / "ptl06_hierarchical_handoff_v1.json").read_text(encoding="utf-8"))
    steps = load_sanitized_discovery_trajectories(d / "ptl06_action_utility_dev_trajectories.jsonl")
    return LocalModelPocketTl0nBridge(handoff=handoff, discovery_steps=steps)
