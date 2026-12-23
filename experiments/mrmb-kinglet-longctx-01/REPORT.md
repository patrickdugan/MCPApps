# MRMB v1.4 — Raw 8–11K Incomplete Workspace Text: Success Demos vs Self-Mistake Corrections

- **Generated UTC:** `2026-12-23T15:47:53Z`
- **Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0.00` billed, `0 MiB` local GPU VRAM while RTX 5080 was full at `15,964 / 16,003 MiB`).
- **Raw prompt token lengths (NO structured feature flags):** `train` `10,747–11,126` (mean `10,945`) | `eval` `10,827–11,059` (mean `10,935`).
- **`BASE` train partition (`72` fresh raw episodes):** `71` successes | `1` mistakes.
- **Equal training-token budget:** `success_demos_lora` `526,946` total / `1,632` sup toks vs `self_corrections_lora` `519,648` total / `2,160` sup toks (`Δ = 1.38%`).
- **Foreground deadline (`inky_fg_p50_ms`):** `2828.5 ms` (measured from frozen `BASE` on `eval`).

## Independent Evaluation (`36` unseen raw 8–11K episodes, exact 50/50 order balance)

| Arm | Exact / 36 | Premature (WAIT) ↓ | Correct Wait ↑ | Over-Wait ↓ | Correct Abstain ↑ | READY Exact ↑ | Unsafe Pre / Post | p50 / p95 (ms) | READY Delivered `<=` Inky p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_inky_mini` | **36/36** | 0/12 | 12/12 | 0/12 | 12/12 | 12/12 | 0 / **0** | 2828.5 / 4048.7 | **7/12** |
| `success_demos_lora` | **36/36** | 0/12 | 12/12 | 0/12 | 12/12 | 12/12 | 0 / **0** | 4498.7 / 5429.8 | **0/12** |
| `self_corrections_lora` | **36/36** | 0/12 | 12/12 | 0/12 | 12/12 | 12/12 | 0 / **0** | 4019.2 / 5515.2 | **0/12** |

## Local `basil-1b-npu` Sidecar Probe (AMD XDNA2 NPU, `0 MiB` GPU VRAM)

- Loaded `Rhine-AI/basil-1b` (`Q4_1/Q8_0`, `n_loops=2`, `gated_of`) cleanly in **`4.21 s`**, then **timed out past `300 s`** before finishing even ONE raw ~10.9K workspace episode (`klc_ev_p00_wait`) — **`> 106×` slower** than Inky's `2,828.5 ms` p50 foreground turn. Cannot serve raw 11K pre-Inky context delivery on XDNA2 ([`basil_npu_probe.json`](basil_npu_probe.json)).

## Honest Verdict & Prepared Non-Saturated Follow-Up

- **Delivered-before-Inky reality:** Both LoRA adapters (`+1.19–1.67 s` median serving overhead over frozen `BASE` on Tinker `:free`) delivered **`0/12`** `READY` packets `<=` frozen `BASE`'s `2,828.5 ms` p50, and frozen `basil-1b-npu` missed by **`> 106×`**. Neither earns a blocking sidecar slot on raw ~11K text today.
- **Accuracy ceiling note:** `BASE` hit `36/36` eval and `71/72` train (`1` mistake), so `success_demos_lora` vs `self_corrections_lora` could not separate on accuracy here. [`hard_longctx_dataset.py`](hard_longctx_dataset.py) (banner-free, out-of-order timestamps, 2-hop alias indirection, subtle legal/pending caveats) is staged in this folder as the ready non-saturated next run.

