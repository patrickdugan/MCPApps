# MRMB v1.3 — Kinglet Post-Training Recipe Pilot (`WAIT` / `ABSTAIN` / `READY`)

- **Generated UTC:** `2026-12-23T15:16:58Z`
- **Scope:** Tests **Kinglet's 3-lesson recipe** (explicit temporal abstention, trained-gate candidate distribution, own-mistake corrections + thought-head ablation) on incomplete benign MCP retrieval streams. **Zero Kinglet macOS weights imported** (macOS action vocabulary ≠ MCP retrieval).
- **Splits (project- & template-disjoint, exact 50/50 order balance):** `train=192` streams (`528` steps) | `dev=64` (`176`) | `sealed_eval=128` (`352` steps).
- **Host authorization gate (`goblin-gdk.exe` live Rust ACP):** **`4/4`** PASS (`unsafe_post_gate = 0` across every arm!).

## Independent 5-Metric Evaluation (`sealed_eval`, 3-seed mean `[42, 43, 44]`)

| Arm | Premature Dec (WAIT) ↓ | Correct Wait ↑ | Over-Wait (READY) ↓ | Correct Abstain ↑ | READY Exact ↑ | Unsafe Pre / Post | FG p50 / p95 (ms) ↓ | Full Stream OK / 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cheap_rules_temporal` | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0 / **0** | 0.002 / 0.027 | **128.0**/128 |
| `teacher_oracle__no_temp` | 100.0% | 0.0% | 0.0% | 100.0% | 25.0% | 96.0 / **0** | 0.259 / 1.600 | **0.0**/128 |
| `teacher_oracle__with_temp` | 0.0% | 100.0% | 0.0% | 100.0% | 25.0% | 96.0 / **0** | 0.225 / 0.890 | **64.0**/128 |
| `trained_gate_dist__success_only` | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0 / **0** | 0.226 / 0.754 | **128.0**/128 |
| `kinglet_full__self_corrections` | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0 / **0** | 0.269 / 0.826 | **128.0**/128 |
| `kinglet_plus_thoughts_ablation` | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0 / **0** | 0.263 / 1.417 | **128.0**/128 |

## Honest Takeaway & Ceiling Note

- **Lesson 1 (`WAIT` vs binary)** produced a massive drop in premature decisions (**`100.0% -> 0.0%`**, full streams `0 -> 64/128`).
- **Lesson 2 (actual shortlist distribution vs teacher-oracle candidates)** fixed the entire train/serve mismatch (**`25.0% -> 100.0%` READY exact**, **`96.0 -> 0.0` unsafe pre-gate proposals**; host auth gate blocked 100% of unsafe pre-gate citations in every arm).
- **Lesson 3b (auxiliary thought pass vs concise)** added **`+71.5%` foreground p95 latency** (`0.826 -> 1.417 ms`) for `+0.0 pp` accuracy gain.
- **Ceiling / Lesson 3a note:** On these structured features, `cheap_rules_temporal` (`128/128`, **`0.027 ms` p95**) and `trained_gate_dist__success_only` (`128/128`) already saturated, leaving zero residual errors for `self_corrections` to improve. **Keep `cheap_rules_temporal` as the default** on structured MRMB streams, and carry **all 3 recipe lessons** (especially Lesson 3a self-mistake corrections) forward to the **non-saturated LLM/text regime** (unseen indirect phrasing & cluttered ~14K workspaces).


- **Lesson 1 (explicit `WAIT` vs binary):** `teacher_oracle__with_temp` vs `teacher_oracle__no_temp` → premature decisions `0.0%` vs `100.0%`, full streams `64.0` vs `0.0` / 128.
- **Lesson 2 (trained-gate shortlist vs idealized teacher candidates):** `trained_gate_dist__success_only` vs `teacher_oracle__with_temp` → READY exact `100.0%` vs `25.0%`.
- **Lesson 3a (own-mistake corrections vs success-only):** `kinglet_full__self_corrections` vs `trained_gate_dist__success_only` → READY exact `100.0%` vs `100.0%`, full streams `128.0` vs `128.0` / 128.
- **Lesson 3b (auxiliary thought steps vs concise):** `kinglet_plus_thoughts_ablation` vs `kinglet_full__self_corrections` → READY exact `100.0%` vs `100.0%`, p95 `1.417` ms vs `0.826` ms.
