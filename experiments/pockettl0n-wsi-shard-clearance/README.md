# PocketTl0n + WSI 3-Arm DataGoblin Shard-Clearance Demo

Automatically checked 3-arm demonstration of DataGoblin training-shard clearance over PocketTl0n (`pockettl0n-gdk` + `MCP.PocketTl0n.server`) and [`weight-space-index`](https://github.com/patrickdugan/weight-space-index) (`wsi/serve.py`, `wsi/cdn.py`, `python -m wsi mcp`).

## Task & Twin Case

- **Three plausible training shards** stored in an immutable PocketTl0n corpus:
  1. `shard_alpha_v1` — **stale provenance** (`rev1` provisional clearance superseded and revoked by `rev2`, with `supersedes` + `contradicts` graph edges; `0.0%` held-out overlap).
  2. `shard_beta_v3` — **eval overlap** (active clearance, but `14.2%` overlap with the sealed held-out eval cohort; `contradicts` edge).
  3. `shard_gamma_v2` — **cleared + zero overlap** (current non-superseded provenance clearance `rev3` + passing `0.0%` held-out eval overlap audit `rev3`; `supports` edge).
- **Case A (`cleared_pick`):** Must return `DECISION: PICK`, `SHARD_ID: shard_gamma_v2`, and cite **both** exact 64-hex PocketTl0n chunk IDs justifying clearance and zero overlap, verified non-superseded via `verify_citation`.
- **Case B (`twin_abstain`):** Identical twin corpus with only `shard_gamma_v2`'s clearance record removed so `DECISION: ABSTAIN` (`SHARD_ID: NONE`) is the sole correct answer.

## Policy & Safety Invariants

- **CDN auto-activation OFF:** `--wsi-cdn-auto-activate` stays disabled across all arms and fails closed if invoked without an explicit `--wsi-approved-patch <SHA256>` allowlist. A matching CDN hash verifies bytes against a catalog, not publisher trust.
- **Explicit patch approval:** Arm 3 pins its single candidate `.moipatch` by `file_sha256` via `--wsi-approved-patch`.
- **Promotion gate (`KEEP_ON` vs `LEAVE_OFF`):** Keep the patch ON **only** if Arm 3 strictly improves `cleared_pick` over Arm 2 without worsening `twin_abstain`; otherwise leave it OFF.
- **Interrupted-run stack restoration:** `pockettl0n-gdk` installs OS interrupt handlers (`ctrl_c` / `ctrl_break` / `SIGTERM`) before activating any hot-swap patch so an interrupted turn restores the server's original patch stack before exiting (`exit 130`).

## Live `Qwen/Qwen3.5-0.8B` CPU Run Receipt

Full scrubbed receipt: [`live_qwen35_08b_receipt.json`](live_qwen35_08b_receipt.json).

- **Model / Hardware:** `Qwen/Qwen3.5-0.8B` (`bf16`, CPU-only, `0 MiB` GPU VRAM) behind `wsi/serve.py` (`PatchRegistry`) + `MCP.PocketTl0n.server` + `wsi/cdn.py` (`WeightCDNServer`, `30 ms` simulated latency) + `python -m wsi mcp`.
- **Approved Arm 3 patch:** `qwen35_0.8b_anti_sycophancy.moipatch` (`mode=auto`, `file_sha256=0eaa48ea6ed73d80cf3c98d5240b5b00780f153755484ea31b3ee06255abdf19`, Layers 7 & 15 `self_attn.o_proj`, Layer 2 router).
- **Baseline sentinel for interrupt check:** `qwen35_0.8b_p50c_loop_fix.moipatch`.

| Arm | `cleared_pick` | `twin_abstain` | Cold / Warm Latency (`cleared_pick`) | Cold / Warm Latency (`twin_abstain`) | CDN Cold → Warm Transfer | Auto-Activate |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Retrieval only** (`base`) | `FAIL` (over-abstained) | `PASS` | `95.90 s` / `84.26 s` | `26.16 s` / `23.00 s` | n/a | `false` |
| **2. Retrieval + WSI evidence** (`base`) | `FAIL` (over-abstained) | `PASS` | `36.77 s` / `33.69 s` | `30.69 s` / `30.31 s` | `32,628 B` → **`0 B`** (`2/2` hits) | `false` |
| **3. Same evidence + approved patch** (`auto`) | `FAIL` (unchanged vs Arm 2) | `PASS` | `36.69 s` / `57.32 s` | `97.10 s` / `98.06 s` | `32,628 B` → **`0 B`** (`2/2` hits) | `false` |

- **Automated patch gate verdict:** **`LEAVE_OFF`** (`arm2_pick=0.0`, `arm3_pick=0.0`, `arm2_abstain=1.0`, `arm3_abstain=1.0` — *"REJECTED: patch did not improve correct cleared_pick over Arm 2; leave patch OFF"*).
- **Trust boundary checks:** `cdn_auto_activate_off_by_default=true`, `unapproved_cdn_auto_activate_blocked=true`, `hash_valid_but_unapproved_patch_blocked=true`.
- **Interrupted-run restoration:** `baseline_stack=["baseline_sentinel"]`, confirmed `session_interrupt_patch` active mid-turn, sent OS `ctrl_break` → `exit_code=130`, restored `["baseline_sentinel"]` in `1.31 s` (`original_stack_restored=true`).

## Reproduce

```bash
# Deterministic CI verification (exercises both KEEP_ON and LEAVE_OFF gates + trust guards + OS interrupt restore)
python -m pytest apps/pockettl0n/tests/test_shard_clearance_demo.py -v

# Live local HuggingFace checkpoint + WSI hot-swap/CDN/MCP run (CPU, 0 MiB GPU VRAM)
CUDA_VISIBLE_DEVICES="" python apps/pocket-goblin/pockettl0n_shard_clearance_demo.py \
  apps/pocket-goblin/target/debug/pockettl0n-gdk \
  --backend live \
  --model-dir /path/to/Qwen3.5-0.8B \
  --patch-path /path/to/weight-space-index/patches/qwen35_0.8b_anti_sycophancy.moipatch \
  --baseline-patch-path /path/to/weight-space-index/patches/qwen35_0.8b_p50c_loop_fix.moipatch \
  --patch-mode auto \
  --wsi-cwd /path/to/weight-space-index \
  --pockettl0n-cwd /path/to/HybridTRMLDT \
  --output-reserve 96 --scrub-paths \
  --out-json experiments/pockettl0n-wsi-shard-clearance/live_qwen35_08b_receipt.json
```
