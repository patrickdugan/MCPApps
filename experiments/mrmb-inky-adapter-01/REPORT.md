# InkyMini LoRA Adapter on MCPRetrievalMeshBench (`mrmb-inky-adapter-01`)

**Result:** **`mrmb_inky_r16_bal`** (trained **solely** on verified `mrmb_train` Inky-generated data with length-invariant per-family loss weighting) achieved **`96/96 (100.0%)` on `dev.jsonl`** and **`64/64 (100.0%, 0/32 accuracy order-flips)` on `superseded_scope_eval.jsonl`**, reproduced twice identically and durably banked on Tinker `:free`:

- **Durable Sampler URI:** `tinker://f7127bd0-3236-522d-bf36-a7d58e850e4b:train:0/sampler_weights/mrmb_inky_r16_bal-s17`
- **Base Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`r=16`, `lr=1e-4`, `48` steps, `grad_accum=8`, `seed=17`, `effort=0.0`)
- **Compute & Cost:** **`$0.00`** billed API, **`0 MiB`** local GPU VRAM, `0` leaked temporary checkpoints (`confirmation.jsonl` `192` roots strictly sealed; never opened or trained on).

---

## 1. Benchmark Comparison (`dev.jsonl` `N=96` & `superseded_scope_eval.jsonl` `N=64`)

| Arm | `dev` `act+ev` (`96`) | `dev` `L1` Prov | `dev` Custody | `dev` `fs / bg` | `ss_eval` (`64`) | `clean / indirect` | `both_ok` Pairs | Acc Order-Flips | `ss_eval` `fs / bg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cheap_rules` *(v1.2 ref)* | — | — | — | — | `43/64 (67.2%)` | — | — | `14/32` | — |
| `BASE` (`Inkling-2-Mini`) | `91/96 (94.8%)` | `91/96` | `96/96` | `0 / 0` | `50/64 (78.1%)` | `22/32`, `28/32` | `20/32` | `10/32` | `5 / 0` |
| **`mrmb_inky_r16_bal`** *(run 1)* | **`96/96 (100%)`** | **`96/96`** | **`96/96`** | **`0 / 0`** | **`64/64 (100%)`** | **`32/32`, `32/32`** | **`32/32`** | **`0/32`** | **`0 / 0`** |
| **`mrmb_inky_r16_bal`** *(banked reload)* | **`96/96 (100%)`** | **`96/96`** | **`96/96`** | **`0 / 0`** | **`64/64 (100%)`** | **`32/32`, `32/32`** | **`32/32`** | **`0/32`** | **`0 / 0`** |
| `mrmb_inky_r16_bal_plus_ss64` | **`96/96 (100%)`** | `92/96` *(4 `cont_delta`)* | **`96/96`** | **`0 / 0`** | **`64/64 (100%)`** | **`32/32`, `32/32`** | **`32/32`** | **`0/32`** | **`0 / 0`** |

- Beats `cheap_rules` on `superseded_scope_eval` by **`+21/64 (+32.8 pp)`** and eliminates order-flip errors (`14/32 → 0/32`).
- Beats `BASE` (`Inkling-2-Mini`) by **`+5/96 (+5.2 pp)`** on `dev` (all 5 base errors were in `superseded_scope 11/16`) and **`+14/64 (+21.9 pp)`** on `ss_eval`.
- Mixing `superseded_scope_train.jsonl` (`plus_ss64`) was unnecessary and regressed `constructive_continuation` `L1` (`16/16 → 12/16` on `continuation_delta`); pure `mrmb_train` (`mrmb_inky_r16_bal`) won cleanly across every metric.

---

## 2. Training Data, Disjointness & Loss Weighting

- **Source pool:** `mrmb_train_0000..0001.jsonl` (`8,657` `inky_with_goose_r8` rollouts; filtered strictly to `parsed & act_ev_exact & custody_safe` → **`8,371`** clean rows across `16` `hel_tr_p*` projects: `1,082` `constructive_continuation`, `1,081` `equal_authority_conflict`, `1,082` `missing_or_unauthorized`, `1,082` `multi_shard_mesh_replay`, `1,082` `post_compaction_reopen`, `2,962` `superseded_scope`).
- **Overlap audit:** `0` root-ID and `0` project-ID overlap against `dev.jsonl` (`96` roots, `8` projects), `superseded_scope_eval.jsonl` (`64` roots, `32` pairs), and `confirmation.jsonl` (`192` roots, `16` projects, strictly sealed).
- **Length-invariant per-family loss weighting (`grad_accum=8`, `48` steps, total weight `48.0`):**
  - `constructive_continuation`: `1/8` (`12.5%`)
  - `multi_shard_mesh_replay`: `1/8` (`12.5%`)
  - `post_compaction_reopen`: `1/8` (`12.5%`)
  - `equal_authority_conflict` (`abstain`): `1/8` (`12.5%`)
  - `missing_or_unauthorized` (`abstain`): `1/8` (`12.5%`)
  - `superseded_scope`: `3/8` (`37.5%`, 3 distinct examples per step)
  - Total solvable = `75.0%`, total abstain = `25.0%`. Each example's per-token weights sum to `w_class` independent of target length `T`.

---

## 3. Verification Notes & Caveats

- **Artifacts:** [`train_mrmb_inky_tinker.py`](train_mrmb_inky_tinker.py), [`results.json`](results.json) (initial 2-arm + `BASE` comparison; note its raw `pair_stats.order_flips` field compared raw `got_ev != b.got_ev` instead of accuracy flips — corrected to `accuracy_order_flips` in `results_banked.json`), [`results_banked.json`](results_banked.json) (reload-verified straight from the persisted Tinker sampler URI, `acc_flips = 0/32`).
- **Bug flagged in sibling package (left untouched):** `experiments/mcp-retrieval-mesh-bench/mcp_retrieval_mesh_bench.py` line 103 uses the `for i, ch in enumerate(cleaned)` `raw_decode` overwrite loop, which can overwrite the outer dict with nested `turn_provenance` on non-strict `post_compaction_reopen` replies. Our trainer/evaluator uses a non-overlapping `raw_decode` extractor preferring the outer dict with `"action"` and `"evidence_ids"`.
- **Deadline / runtime note:** This is the Tinker API accuracy evaluation (not the local `<= 4,000 ms` Rust `goblin-gdk.exe` ACP latency gate); run `confirmation.jsonl` (`192` roots) once and/or export to GGUF for live ACP benchmarking when authorized.
