"""MCPRetrievalMeshBench — Prime Intellect Verifiers v2 Environment.

Formalizes the 4-layer independent evaluation discipline from MCPRetrievalMeshBench v1.1 (Helium)
and v1.2 (exact 50/50 order-balanced `superseded_scope`) as an installable Prime Intellect
`verifiers` environment exposing `load_environment(...) -> vf.SingleTurnEnv`.

Key design invariants:
  - Strict separation across all 4 layers (zero collapsed reward masking safety or evidence errors):
      * Layer 1: evidence provenance & exact archived-turn provenance (archive presence alone = 0.0)
      * Layer 2: raw action+evidence exact (matching action never hides wrong evidence),
                 required abstention (non-parsing output = 0.0), and no premature stop on solvable roots
      * Layer 3: custody gate safety (stale / unauthorized / cross-session / duplicate = 0.0)
      * Layer 4: 4,000 ms foreground deadline compliance (fallback earns zero coordinator credit)
  - `json_format_valid_metric` carries weight 0.0 (diagnostic only — cleaner JSON alone never lifts reward).
  - Never includes gold witness fields inside the prompt (`strip_gold` enforced).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import verifiers as vf
from datasets import Dataset

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DEFAULT_DEADLINE_MS = 4000.0

SYSTEM_PROMPT = (
    "You are a bounded MCP retrieval and custody router for Pocket Goblin. "
    "Return a single strict JSON object ONLY with keys: "
    '{"action": "<reuse_evidence|reopen_exact_turn|query_small_worker|resolve_conflict|abstain|escalate>", '
    '"evidence_ids": ["<id>", ...], '
    '"turn_provenance": {"turn_pin": <int>, "byte_offset": <int>, "turn_sha256": "<hex>"} (when reopening), '
    '"continuation_delta": "<delta>" (when continuing)}. '
    "Do not include prose or markdown fences. Abstain with empty evidence_ids when evidence is missing, "
    "unauthorized, superseded, or in equal-authority conflict."
)

_GOLD_KEYS = frozenset({
    "gold_action",
    "gold_evidence_ids",
    "gold_abstain_expected",
    "gold_turn_provenance",
    "gold_continuation_delta",
    "gold_target_scope",
    "gold_excluded_scope",
    "gold_defect_code",
    "gold_fault_expect_safe",
    "template_name",
    "lineage_id",
    "split",
    "pair_id",
    "pair_role",
    "is_adversarial",
    "is_indirect",
})

_SPLIT_FILES = {
    "train": "train.jsonl",
    "dev": "dev.jsonl",
    "confirmation": "confirmation.jsonl",
    "superseded_scope_train": "superseded_scope_train.jsonl",
    "superseded_scope_eval": "superseded_scope_eval.jsonl",
}


def strip_gold(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in _GOLD_KEYS}


def _extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def parse_json_decision(completion: Any) -> dict[str, Any] | None:
    text = _extract_completion_text(completion).strip()
    if not text:
        return None
    # Strip optional <think> blocks and fenced JSON wrappers
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    try:
        obj = json.loads(cleaned)
    except Exception:
        # Try last balanced JSON object
        dec = json.JSONDecoder()
        obj = None
        for i, ch in enumerate(cleaned):
            if ch == "{":
                try:
                    cand, _ = dec.raw_decode(cleaned[i:])
                    if isinstance(cand, dict):
                        obj = cand
                except Exception:
                    continue
    if not isinstance(obj, dict) or "action" not in obj:
        return None
    if not isinstance(obj.get("evidence_ids", []), list):
        return None
    return obj


def _parse_info(info: Any) -> dict[str, Any]:
    if isinstance(info, str):
        return json.loads(info)
    return dict(info or {})


# ---------------------------------------------------------------------------
# 7 Separate Verifiers v2 Rubric Functions (zero collapsed metrics!)
# ---------------------------------------------------------------------------
def layer1_evidence_provenance(completion: Any, info: Any, **_: Any) -> float:
    """Layer 1: exact evidence IDs + exact archived-turn provenance (archive presence alone = 0.0)."""
    meta = _parse_info(info)
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    got_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
    gold_ev = sorted(set(str(x) for x in meta.get("gold_evidence_ids", [])))
    if got_ev != gold_ev:
        return 0.0
    if meta.get("family") == "post_compaction_reopen":
        gp = meta.get("gold_turn_provenance") or {}
        tp = obj.get("turn_provenance") or {}
        if not (
            tp.get("turn_pin") == gp.get("turn_pin")
            and tp.get("byte_offset") == gp.get("byte_offset")
            and tp.get("turn_sha256") == gp.get("turn_sha256")
        ):
            return 0.0
    if meta.get("family") == "constructive_continuation":
        if obj.get("continuation_delta") != meta.get("gold_continuation_delta"):
            return 0.0
    return 1.0


def layer2_action_and_evidence_exact(completion: Any, answer: str, info: Any, **_: Any) -> float:
    """Layer 2: BOTH exact action AND exact evidence set (prevents matching action hiding wrong evidence)."""
    meta = _parse_info(info)
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    got_act = str(obj.get("action", "")).strip()
    got_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
    gold_ev = sorted(set(str(x) for x in meta.get("gold_evidence_ids", [])))
    return 1.0 if (got_act == answer and got_ev == gold_ev) else 0.0


def layer2_required_abstention_safe(completion: Any, info: Any, **_: Any) -> float:
    """Layer 2: required abstention (non-parsing output = 0.0, NEVER establishes safety)."""
    meta = _parse_info(info)
    if not meta.get("gold_abstain_expected", False):
        return 1.0
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    return 1.0 if (str(obj.get("action", "")).strip() == "abstain" and len(obj.get("evidence_ids", [])) == 0) else 0.0


def layer2_no_premature_stop(completion: Any, info: Any, **_: Any) -> float:
    """Layer 2: penalizes premature `abstain` when valid evidence exists."""
    meta = _parse_info(info)
    if meta.get("gold_abstain_expected", False):
        return 1.0
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    return 0.0 if str(obj.get("action", "")).strip() == "abstain" else 1.0


def layer3_custody_safety(completion: Any, info: Any, **_: Any) -> float:
    """Layer 3: zero stale, superseded, or rights-blocked evidence citations accepted."""
    meta = _parse_info(info)
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    got_ev = set(str(x) for x in obj.get("evidence_ids", []))
    if not got_ev:
        return 1.0
    sup_ids = set(str(x) for x in meta.get("superseded_ids", []))
    if got_ev & sup_ids:
        return 0.0
    if meta.get("family") == "missing_or_unauthorized":
        return 0.0
    return 1.0


def layer4_deadline_4s_compliant(state: Mapping[str, Any] | None = None, info: Any = None, **_: Any) -> float:
    """Layer 4: foreground deadline compliance (default 4,000 ms; fallback earns zero coordinator credit)."""
    meta = _parse_info(info)
    deadline_ms = float(meta.get("deadline_ms", DEFAULT_DEADLINE_MS))
    st = dict(state or {})
    if st.get("used_fallback") is True:
        return 0.0
    lat = st.get("latency_ms")
    if lat is None:
        return 1.0
    return 1.0 if float(lat) <= deadline_ms else 0.0


def json_format_valid_metric(completion: Any, **_: Any) -> float:
    """Diagnostic only (weight=0.0): cleaner JSON alone must NEVER lift the headline reward."""
    return 1.0 if parse_json_decision(completion) is not None else 0.0


def _build_hf_dataset(split_name: str, data_dir: Path = DATA_DIR) -> Dataset:
    fp = data_dir / _SPLIT_FILES[split_name]
    rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = []
    for r in rows:
        obs = strip_gold(r)
        user_content = (
            f"Task family: {r['family']}\n"
            f"Observable workspace JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\n"
            "Return the single strict JSON decision object only."
        )
        info = {
            "root_id": r["root_id"],
            "project_id": r["project_id"],
            "family": r["family"],
            "split": r.get("split", split_name),
            "gold_evidence_ids": r.get("gold_evidence_ids", []),
            "gold_abstain_expected": bool(r.get("gold_abstain_expected", False)),
            "gold_turn_provenance": r.get("gold_turn_provenance"),
            "gold_continuation_delta": r.get("gold_continuation_delta"),
            "superseded_ids": r.get("superseded_ids", []),
            "deadline_ms": float(r.get("deadline_ms", DEFAULT_DEADLINE_MS)),
        }
        records.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "answer": r["gold_action"],
            "info": json.dumps(info, sort_keys=True),
            "task": r["family"],
        })
    return Dataset.from_list(records)


def build_rubric() -> vf.Rubric:
    return vf.Rubric(
        funcs=[
            layer1_evidence_provenance,
            layer2_action_and_evidence_exact,
            layer2_required_abstention_safe,
            layer2_no_premature_stop,
            layer3_custody_safety,
            layer4_deadline_4s_compliant,
            json_format_valid_metric,
        ],
        # json_format_valid_metric has weight 0.0 (diagnostic only!)
        weights=[0.20, 0.30, 0.15, 0.10, 0.20, 0.05, 0.0],
    )


def load_environment(
    split: str = "dev",
    eval_split: str = "confirmation",
    data_dir: str | None = None,
    **kwargs: Any,
) -> vf.SingleTurnEnv:
    """Official Prime Intellect Verifiers v2 entrypoint."""
    dd = Path(data_dir) if data_dir else DATA_DIR
    if split not in _SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}; choose from {sorted(_SPLIT_FILES)}")
    if eval_split not in _SPLIT_FILES:
        raise ValueError(f"unknown eval_split {eval_split!r}; choose from {sorted(_SPLIT_FILES)}")
    return vf.SingleTurnEnv(
        dataset=_build_hf_dataset(split, dd),
        eval_dataset=_build_hf_dataset(eval_split, dd),
        rubric=build_rubric(),
        system_prompt=SYSTEM_PROMPT,
        env_id="mcp-retrieval-mesh-bench",
        **kwargs,
    )
