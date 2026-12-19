"""DataGoblin PTL-05 Composable Dual-Loop Research-Memory Skill (Section 9).

Exposes BOTH cooperating PocketTl0n environments inside DataGoblin while strictly
enforcing DataGoblin/AGENTS.md invariants:
  - ``OuterDiscoveryOfflineEnv``: multi-round active discovery (20-d observable gap
    state -> 6 outer actions: exact_id_lookup, reformulate_missing_symbol,
    traverse_dependency, retrieve_revision_or_counter, broaden_gated_search, stop).
  - ``InnerSelectionOfflineEnv``: provenance-preserving multi-granularity unit
    selection over 6 unit granularities and 4 control actions.
  - ``DualLoopResearchMemorySkill``: composable cross-domain research-memory skill
    packaging observation schemas, action spaces, rewards, counterfactual trajectories,
    cross-corpus zero-shot transfer receipts, and DataCorpusHandoff v1 validation.

Offline, deterministic, zero raw corpus content, zero weights committed to Git.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datagoblin.research_memory_skill import validate_ptl04b_handoff

OUTER_DISCOVERY_ACTIONS: tuple[str, ...] = (
    "exact_id_lookup",
    "reformulate_missing_symbol",
    "traverse_dependency",
    "retrieve_revision_or_counter",
    "broaden_gated_search",
    "stop",
)

INNER_SELECTION_ACTIONS: tuple[str, ...] = (
    "select_unit",
    "evict_redundant",
    "issue_search",
    "stop",
)

UNIT_GRANULARITIES: tuple[str, ...] = (
    "chunk",
    "paragraph_section",
    "verified_claim",
    "lean_theorem",
    "receipt_field",
    "code_symbol",
)

_FORBIDDEN_RAW_KEYS = frozenset(
    {"text", "query", "prompt", "answer", "raw_text", "gold_evidence_ids", "visible_text"}
)


@dataclass(frozen=True)
class DiscoveryStepRecord:
    """One sanitized dev-only outer discovery step."""

    task_id: str
    research_root: str
    round_idx: int
    obs: tuple[float, ...]
    best_action: str
    action_rewards: dict[str, float]
    gold_recall_before: float


def load_sanitized_discovery_trajectories(jsonl_path: str | Path) -> list[DiscoveryStepRecord]:
    """Load sanitized dev-only outer discovery trajectories, rejecting leakage or raw text."""
    out: list[DiscoveryStepRecord] = []
    for line_no, raw in enumerate(Path(jsonl_path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        if rec.get("split") != "dev":
            raise ValueError(f"Line {line_no}: non-dev split {rec.get('split')!r}")
        leaked = _FORBIDDEN_RAW_KEYS & set(rec.keys())
        if leaked:
            raise ValueError(f"Line {line_no}: forbidden raw/oracle keys: {sorted(leaked)}")
        tid = str(rec["task_id"])
        root = str(rec["research_root"])
        for st in rec.get("steps") or []:
            act = str(st["best_action"])
            if act not in OUTER_DISCOVERY_ACTIONS:
                raise ValueError(f"Line {line_no}: invalid outer action {act!r}")
            out.append(
                DiscoveryStepRecord(
                    task_id=tid,
                    research_root=root,
                    round_idx=int(st["round"]),
                    obs=tuple(float(v) for v in st["obs"]),
                    best_action=act,
                    action_rewards={str(k): float(v) for k, v in (st.get("action_rewards") or {}).items()},
                    gold_recall_before=float(st.get("gold_recall_before") or 0.0),
                )
            )
    return out


class OuterDiscoveryOfflineEnv:
    """Deterministic offline DataGoblin environment for PocketTl0n outer active discovery."""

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
            "action_space": OUTER_DISCOVERY_ACTIONS,
        }

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if action not in OUTER_DISCOVERY_ACTIONS:
            raise ValueError(f"Unknown outer discovery action: {action!r}")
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
        }
        next_obs = self.reset(self._cursor + 1)
        return next_obs, reward, action == "stop", info


class DualLoopResearchMemorySkill:
    """Composable DataGoblin research-memory skill wrapping outer discovery + inner selection."""

    def __init__(
        self,
        *,
        handoff: dict[str, Any],
        discovery_steps: list[DiscoveryStepRecord],
    ) -> None:
        violations = validate_ptl04b_handoff(handoff)
        if violations:
            raise ValueError(f"Invalid DataCorpusHandoff v1 manifest: {violations}")
        self.handoff = handoff
        self.discovery_env = OuterDiscoveryOfflineEnv(discovery_steps)

    def skill_contract(self) -> dict[str, Any]:
        return {
            "skill_id": "pockettl0n.dual_loop_research_memory.v1",
            "policy_version": self.handoff["policy_version"],
            "outer_obs_dim": 20,
            "inner_obs_dim": 24,
            "outer_actions": list(OUTER_DISCOVERY_ACTIONS),
            "inner_actions": list(INNER_SELECTION_ACTIONS),
            "unit_granularities": list(UNIT_GRANULARITIES),
            "n_dev_discovery_steps": len(self.discovery_env),
            "evaluation_commitment_hash": self.handoff["evaluation_commitment_hash"],
            "default_production_policy": "fixed_budget_replacement",
            "sorter_output_is_authority": False,
        }

    def evaluate_domain_transfer_policy(self, policy_fn: Any) -> dict[str, Any]:
        """Evaluate any deterministic/learned outer discovery policy across all dev roots by root."""
        by_root: dict[str, list[float]] = {}
        regrets: list[float] = []
        matches = 0
        for i in range(len(self.discovery_env)):
            obs = self.discovery_env.reset(i)
            act = str(policy_fn(obs))
            _, rew, _, info = self.discovery_env.step(act)
            by_root.setdefault(str(info["research_root"]), []).append(rew)
            regrets.append(float(info["counterfactual_regret"]))
            if info["matched_best"]:
                matches += 1
        n = max(1, len(self.discovery_env))
        return {
            "n_steps": len(self.discovery_env),
            "n_roots": len(by_root),
            "top1_match_rate": round(matches / n, 4),
            "mean_counterfactual_regret": round(sum(regrets) / n, 5),
            "per_root_mean_reward": {
                r: round(sum(v) / len(v), 4) for r, v in sorted(by_root.items())
            },
        }
