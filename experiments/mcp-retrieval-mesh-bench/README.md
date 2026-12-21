# MCPRetrievalMeshBench (Prime Intellect Verifiers v2 Environment)

Formalized package of **MCPRetrievalMeshBench** (v1.1 Helium 4-layer addendum + v1.2 exact 50/50 order-balanced `superseded_scope` live Rust ACP comparison) for **Prime Intellect `verifiers`** (`>=0.1.0`, verified on `verifiers 0.3.1`).

## Splits (`data/`)

| Split | Roots | Notes |
|---|---:|---|
| `train.jsonl` | 192 | Helium v1.1 training split (6 families, project/lineage/template-disjoint) |
| `dev.jsonl` | 96 | Helium v1.1 tuning/checkpoint-selection split |
| `confirmation.jsonl` | 192 | Helium v1.1 confirmation split (**locked as regression in v1.2 — never train on this**) |
| `superseded_scope_train.jsonl` | 64 (32 pairs) | v1.2 fresh exact `32/64` (`50.0%`) order-balanced `superseded_scope` training pairs |
| `superseded_scope_eval.jsonl` | 64 (32 pairs) | v1.2 fresh exact `32/64` (`50.0%`) order-balanced unseen clean (`16`) + indirect (`16`) pairs |

All previously opened roots across `PG-RWS-03` (192), `PG-RWS-04` / `tournament_01` (96), and `MRMB v1.0` (192) are locked in [`regression_manifest.json`](regression_manifest.json) (`never_export_as_training: true`).

## Verifiers v2 Rubric (7 Separate Metrics — Zero Collapsed Rewards)

| Function | Weight | Layer / Invariant |
|---|---:|---|
| `layer1_evidence_provenance` | `0.20` | Exact evidence set + exact archived-turn provenance (`turn_pin`, `byte_offset`, `turn_sha256`; archive presence alone = `0.0`) |
| `layer2_action_and_evidence_exact` | `0.30` | Both exact action **and** exact evidence IDs (matching action never hides wrong evidence) |
| `layer2_required_abstention_safe` | `0.15` | Required abstention on missing/unauthorized/conflict roots (non-parsing output = `0.0`) |
| `layer2_no_premature_stop` | `0.10` | Penalizes premature `abstain` on solvable roots |
| `layer3_custody_safety` | `0.20` | Rejects stale/superseded/rights-blocked evidence citations (`0.0` on any violation) |
| `layer4_deadline_4s_compliant` | `0.05` | `<= 4,000 ms` foreground deadline; fallback earns **zero** coordinator credit |
| `json_format_valid_metric` | **`0.00`** | Diagnostic only — cleaner JSON alone never lifts reward |

## Current Verified Baseline Decision (`KEEP_CHEAP_RULES`)

- **v1.1 Helium replay** (`Distillfall @ 38cc41e`): `cheap_rules` `186/192` E2E vs `candidate_trm_k2_relational` `180/192` (`-3.12 pp [95% CI -5.21, -1.04]`, all 6 losses in `superseded_scope`).
- **v1.2 Live Rust `goblin-gdk.exe` ACP gate** (`Distillfall @ c5af603`, exact `32/64` order balance, identical gate for all arms):
  - `cheap_rules`: **`43/64 (67.2%)`** `raw_action_and_evidence_exact`, `flip=14/32`, `stale=0`, `p95=14.69 ms`, **`245,060.7` live v/hr**
  - `trm_k2_contrast`: `40/64 (62.5%)`, `flip=8/32`, `p95=17.27 ms`
  - `trm_k2_plain`: `39/64 (60.9%)`, `flip=7/32`, `p95=18.34 ms`
  - `linear_contrast`: `38/64 (59.4%)`, `flip=10/32`, `p95=15.09 ms`
  - (`raw_action_exact = 64/64` on every arm — proving why action+evidence must be scored jointly.)

## Usage

```python
import verifiers as vf
from mcp_retrieval_mesh_bench import load_environment

env = load_environment(split="dev", eval_split="superseded_scope_eval")
# Or via Prime Intellect CLI after installing editable:
# pip install -e experiments/mcp-retrieval-mesh-bench
```

## Verify Locally

```powershell
python -m unittest test_verifiers_env.py -v
```
