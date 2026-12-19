# Design Doc: Theta Weight-Space Foundation Models + Multi-Embedding Fabric in the PocketTl0n & Weight-Space Index (WSI) MCP Flow

**Status:** Implemented (`pockettl0n_wsi` extension + `pockettl0n-gdk` manifest inspection parity)  
**Scope:** [`MCPApps`](../../README.md) — `apps/pockettl0n/src/pockettl0n_wsi/` and `apps/pocket-goblin/src/wsi.rs`  
**External dependencies (kept external; `weights_committed_to_git = false`):**
- [`weight-space-index`](https://github.com/patrickdugan/weight-space-index) (`wsi` surgical interpretability, `.moipatch`, `.moimem`, hot-swap, streaming CDN, 22-tool MCP server)
- [`weightspacelabs/theta`](https://huggingface.co/weightspacelabs) (`theta-200M`, `theta-1B`, `theta-3B` conditional weight-space VAE)
- [`Dexys-NPU-Runners`](https://github.com/patrickdugan/Dexys-NPU-Runners) (`ThetaNPURunner`, `Qwen3EmbeddingNPURunner`, `Nemotron35EmbedNPURunner`, `npu_deli.openai_server` on AMD Ryzen AI XDNA2 NPU, `0 MiB` discrete GPU VRAM)
- PocketTl0n (`MCP.PocketTl0n.server` persistent research corpus, dense/hybrid retrieval, typed claims & citations)

---

## 1. Executive Summary & Core Problem

PocketTl0n, **Theta**, and the **Weight-Space Index (`wsi`)** operate at three complementary resolutions over research artifacts and neural network parameters:

| Layer | System | Resolution & Strength | Limitation Alone |
| --- | --- | --- | --- |
| **Knowledge & Provenance** | **PocketTl0n** (`MCP.PocketTl0n.server` + `pockettl0n-gdk`) | Immutable research corpus, lexical/dense/hybrid retrieval, typed claims, supersession tracking, exact citation verification, token-budgeted packets | Sees text/receipts only; cannot inspect, compare, or compress neural weights directly |
| **Macro Weight Space** | **Theta** (`theta-200M` / `1B` / `3B`, XDNA2 NPU or PyTorch) | Conditional weight-space VAE over `2048 × 256`-weight windows (`524,288` weights/window → `[N, 2048, 128]` latents); checkpoint zoo similarity search, latent interpolation/refinement, and description-conditioned weight decoding | Coarse reconstruction fidelity; does not localize single-neuron/head circuits, produce reversible rank-1 hot-swap patches, or verify byte-exact undo |
| **Micro Surgical Weight Space** | **Weight-Space Index (`wsi`)** | Exact circuit localization (`wsi_search_transduction`, `wsi_trace_circuit`), causal auditing (`wsi_diff_models`, `wsi_explain_edit`), reversible rank-1 `.moipatch` (`moipatch/1.1`), `.moimem` memory banks, hot-swap (`wsi/serve.py`), zero-GPU CDN (`wsi/cdn.py`) | Operates per-checkpoint / per-edit; lacks a learned global latent space across heterogeneous checkpoint zoos and lacks multimodal semantic routing across heterogeneous embedding models |

### Why Multi-Embedding Integration Is Non-Trivial (Empirical Finding)

Theta is **not** embedding-model agnostic. Both of Theta's conditioning channels expect **512-dimensional L2-normalized vectors in `Qwen/Qwen3-Embedding-8B[:512]` geometry**:

1. **LAPE (`lape-v1`):** Layer Architecture Positional Embedding encoding `"name: <param_key>, shape: <shape>"` prefixed with `THETA_LAYER_PROMPT`, truncated to the first 512 dimensions of `Qwen3-Embedding-8B` (Matryoshka prefix) and L2-normalized (`float16` stored in `lape.safetensors` + `lape_index.json`).
2. **Description conditioning (`description`):** Natural-language task/behavior intent embedded in `Qwen3-Embedding-8B[:512]` (unit norm) feeding Theta's decoder DiT `adaLN-Zero` `ConditionEmbedder`, with a learned null description (`[0.0] * 512`) fallback.

Meanwhile, a real PocketTl0n + WSI workspace uses **multiple embedding models** for different jobs:
- `Qwen3-Embedding-8B` (`4096-d`, XDNA2 NPU) for native Theta LAPE/description and high-precision text retrieval;
- `Nemotron-3.5-Embed-1B` / `8B` (`2048-d` / `4096-d`, XDNA2 NPU) for **multimodal** evidence retrieval (screenshots, charts, plots, PDFs, tables);
- `WeMM-Embedding-Omni` (`3584-d` / `4096-d`) for omni-modal retrieval;
- `BAAI/bge-small-en-v1.5` (`384-d`, CPU) for lightweight PocketTl0n dense indexing;
- `hash-384` (`384-d`, zero-dependency stdlib) for deterministic CI and offline smoke tests.

Passing a foreign embedder's raw vector directly into Theta causes **catastrophic geometric mismatch**. In a local single-root Theta comparison smoke (`theta-compare-v1`, BF16 execution with official bundled native Qwen3 LAPE rows for `fc.weight` and `fc.bias`, 64 held-out vectors):

| Condition | Description Vector Source | Cos to Native Qwen3 | Weight RSE | Functional RSE | Delta vs `T1` |
| --- | --- | ---: | ---: | ---: | ---: |
| `T0` | Learned null description (`0`) | — | `0.3797` | `0.3962` | baseline |
| `T1` | Native `Qwen3-Embedding-8B[:512]` | `1.0000` | `0.3969` | `0.4186` | `0.00%` |
| `T2` | **Unaligned direct `WeMM` vector** | **`0.0477`** | **`0.6765`** | **`0.6437`** | **`-53.75%` (collapse)** |
| `T3` | **Centered ridge bridge (`alpha=0.1`, 12 anchors)** | **`0.5861`** | **`0.3809`** | **`0.4049`** | **`+3.28%` (parity restored)** |
| `T0 + refine` | `T0` + 3-step latent refinement | — | `0.3577` | `0.3684` | improved |

**Design Principle #1 — Decouple Retrieval Geometry from Theta Conditioning Geometry:**  
PocketTl0n corpus retrieval may use *any* embedding model directly in its native space. Entering Theta's conditioning space (`theta-lape-v1:qwen3-embed-8b[:512]`), however, MUST either:
1. use **native pass-through** (`qwen3-embed-8b`, dim ≥ 512, truncated to `[:512]` and L2-normalized), OR
2. traverse a **calibrated, SHA-256-fingerprinted `EmbeddingAlignmentBridge`** (`centered_ridge` or `orthogonal_procrustes`) that passes a **fail-closed held-out / leave-one-out cosine gate** (`min_eval_cosine`), OR
3. explicitly degrade to Theta's **learned null description** (`[0.0] * 512`) for description conditioning (never for LAPE, which requires either bundled LAPE or a verified Qwen3/aligned LAPE source).

---

## 2. End-to-End Architecture & MCP Dataflow

```mermaid
flowchart TB
    subgraph L0["Layer 0: Local-First Multi-Embedding Fabric (0 MiB GPU VRAM on XDNA2 NPU)"]
        E_QWEN["Qwen3-Embedding-8B<br/>(4096-d -> 512-d native)<br/>XDNA2 NPU /v1/embeddings"]
        E_NEM["Nemotron-3.5-Embed-1B/8B<br/>(2048/4096-d multimodal)<br/>XDNA2 NPU /v1/embeddings"]
        E_WEMM["WeMM-Embedding-Omni<br/>(3584/4096-d omni-modal)"]
        E_BGE["BAAI/bge-small-en-v1.5<br/>(384-d CPU dense index)"]
        E_HASH["hash-384<br/>(384-d stdlib CI)"]
    end

    subgraph L1["Layer 1: Alignment & Conditioning Gate (pockettl0n_wsi.alignment)"]
        PASS["Native Matryoshka Pass-Through<br/>vec[:512] / ||vec[:512]||"]
        BRIDGE["EmbeddingAlignmentBridge<br/>(theta-embedding-bridge/1)<br/>Centered Ridge / Procrustes<br/>Fail-closed min_eval_cosine gate"]
        NULL["Null Description Fallback<br/>([0.0] * 512, explicit receipt flag)"]
        LAPE_STORE["Bundled LAPEStore<br/>(lape.safetensors + lape_index.json)"]
    end

    subgraph L2["Layer 2: Macro Weight Space (Theta VAE + ThetaLatentIndex)"]
        THETA["Theta-200M / 1B / 3B<br/>(XDNA2 NPU ThetaNPURunner<br/>or PyTorch WeightSpacePipeline)"]
        ZOO["ThetaLatentIndex<br/>(theta-latent-index/1)<br/>Pooled 128-d latents + 512-d aligned desc<br/>(weights_committed_to_git=false)"]
    end

    subgraph L3["Layer 3: Micro Surgical Audit & Safe Execution (WSI)"]
        WSI_MCP["WSI 22-Tool MCP<br/>(wsi_diff_models, wsi_explain_edit,<br/>wsi_trace_circuit, wsi_audit_moipatch)"]
        PATCH["Surgical .moipatch / .moimem<br/>SHA-256 base binding + restore_exact_ok"]
        TRUST["Fail-Closed Trust & Promotion Gate<br/>Auto-activation OFF<br/>Explicit approved_patch_sha256s allowlist<br/>KEEP_ON / LEAVE_OFF (cleared pick + twin abstain)"]
        HOTSWAP["WSI Hot-Swap (wsi/serve.py)<br/>+ OS-interrupt stack restore"]
    end

    subgraph L4["Layer 4: PocketTl0n MCP + Goose GDK (pockettl0n_wsi.bridge & pockettl0n-gdk)"]
        PTL_CORPUS["PocketTl0n Corpus DB<br/>Immutable records + typed claims<br/>DataCorpusHandoff v1 external registry"]
        EVID["Bounded untrusted_weight_space_evidence<br/>with SHA-256 digests"]
        GDK["pockettl0n-gdk<br/>(--wsi-inspect, --wsi-approved-patch,<br/>exact preflight + citation verification)"]
    end

    E_QWEN --> PASS
    E_NEM --> BRIDGE
    E_WEMM --> BRIDGE
    E_BGE --> BRIDGE
    E_HASH --> BRIDGE
    E_HASH -. "explicit fallback" .-> NULL
    E_NEM -. "native multimodal corpus retrieval" .-> PTL_CORPUS
    E_BGE -. "native dense corpus retrieval" .-> PTL_CORPUS

    PASS --> THETA
    BRIDGE --> THETA
    NULL --> THETA
    LAPE_STORE --> THETA

    THETA --> ZOO
    ZOO --> WSI_MCP
    THETA -. "candidate weight delta" .-> WSI_MCP
    WSI_MCP --> PATCH
    PATCH --> TRUST
    TRUST -->|"approved + KEEP_ON"| HOTSWAP
    TRUST -->|"audit card + provenance"| PTL_CORPUS
    ZOO --> EVID
    BRIDGE --> EVID
    WSI_MCP --> EVID
    EVID --> GDK
    PTL_CORPUS --> GDK
```

### How the Five Stages Execute in One MCP Turn

1. **Multimodal & Text Corpus Retrieval (Layer 0 → Layer 4):** PocketTl0n retrieves relevant text records, receipts, claims, and (when `nemotron-3.5-embed-1b` or `wemm-embedding-omni` is configured) multimodal chart/table evidence in each embedder's native space.
2. **Conditioning & Alignment (Layer 0 → Layer 1):**
   - If the task needs to query the Theta latent zoo or condition Theta decoding using a query/evidence vector from a non-Qwen3 embedder (e.g., a multimodal `Nemotron-3.5-Embed-1B` embedding of a training-loss plot + provenance table), `theta_embed_and_align` routes it through the verified `EmbeddingAlignmentBridge` (`theta-embedding-bridge/1`) into `theta-lape-v1:qwen3-embed-8b[:512]`.
   - For LAPE parameter keys (`name: <key>, shape: <shape>`), `theta_build_lape_signals` resolves vectors in strict trust priority: **(a)** explicit pre-verified LAPE map → **(b)** bundled `LAPEStore` (`lape_index.json`) → **(c)** live `qwen3-embed-8b` with canonical `THETA_LAYER_PROMPT` → **(d)** live foreign embedder + verified `EmbeddingAlignmentBridge` passing `min_eval_cosine`.
3. **Macro Weight-Space Indexing & Retrieval (Layer 2):**
   - `theta_index_checkpoint_latent` records compact, weight-free latent summaries (`theta-latent-index/1`: pooled latent vector `z_pool`, per-window norms, checkpoint SHA-256, base-model SHA-256, LAPE embedder & bridge SHA-256, aligned description vector, optional linked `.moipatch` SHA-256).
   - `theta_search_latent_zoo` searches indexed checkpoints/adapters by latent cosine, aligned description cosine (cross-embedder!), or hybrid fusion `(alpha * latent_cos + (1 - alpha) * desc_cos)` with optional `base_model_sha256` and `theta_model_id` filters.
4. **Micro Surgical WSI Audit & Trust Gate (Layer 3):**
   - `theta_wsi_audit_bridge` bridges a Theta candidate (either an indexed checkpoint's linked `.moipatch` or a rank-1 `.moipatch` extracted from a Theta-decoded delta via WSI) into WSI inspection, base-model SHA-256 verification, optional live WSI MCP audit (`wsi_audit_moipatch`, `wsi_diff_models`, `wsi_explain_edit`), and the explicit publisher trust allowlist (`approved_patch_sha256s`).
   - **Auto-activation remains strictly OFF.** Even a matching SHA-256 hash verifies *bytes*, not *publisher trust*. Promotion to active hot-swap requires both an explicit allowlist entry and passing the DataGoblin `KEEP_ON`/`LEAVE_OFF` task + twin-abstain gate.
5. **Untrusted Evidence & Corpus Provenance (Layer 4):**
   - Every alignment receipt, latent search result, and WSI audit is serialized with deterministic SHA-256 digests into `<untrusted_weight_space_evidence>` blocks, DataCorpusHandoff v1 external registry cards (`weights_committed_to_git=false`, `raw_tensors_embedded=false`), and PocketTl0n corpus records + typed claims.

---

## 3. Multi-Embedding Model Matrix

All local NPU embedders are served via `Dexy-s-NPU-Runners` (`python -u -m npu_deli.openai_server --model <id> --mode fast`) exposing OpenAI-compatible `POST /v1/embeddings` on `127.0.0.1` (`0 MiB` discrete GPU VRAM, `< 1` host CPU core).

| Embedder ID | Native Dim | Modalities | Runtime Target | Prompt / Prefix Convention | Theta `512-d` Compatibility | Best Role in Flow |
| --- | ---: | --- | --- | --- | --- | --- |
| `qwen3-embed-8b` | `4096` (Matryoshka `[:512]`) | Text | AMD XDNA2 NPU (`210–229 tok/s`, `0 MiB` VRAM) or PyTorch | `THETA_LAYER_PROMPT` (`Instruct: ...\nQuery:`) for LAPE; raw or `Instruct:` for retrieval | **Native pass-through** (`[:512]` + L2 norm) | Canonical LAPE generator, Theta description encoder, high-accuracy text retrieval, calibration anchor teacher |
| `nemotron-3.5-embed-1b` | `2048` (Matryoshka) | Text + Image (`{text, image}`) | AMD XDNA2 NPU (`105–140 tok/s`, `0 MiB` VRAM) | `prefix="query:"` / `"passage:"` via `/v1/embeddings` | **Aligned via `EmbeddingAlignmentBridge`** (centered ridge) | Multimodal evidence retrieval (charts, eval plots, scanned tables) + cross-modal Theta zoo search |
| `nemotron-3.5-embed-8b` | `4096` (Matryoshka) | Text + Image (`{text, image}`) | Local GPU (`vramorama`) / NPU / OpenAI `/v1/embeddings` | `prefix="query:"` / `"passage:"` | **Aligned via `EmbeddingAlignmentBridge`** (centered ridge or Procrustes) | High-capacity multimodal retrieval & cross-modal description alignment |
| `wemm-embedding-omni` | `3584` / `4096` | Text + Image + Audio/Video | Local OpenAI `/v1/embeddings` or offline runner | Model-specific omni prompt | **Aligned via `EmbeddingAlignmentBridge`** (empirically verified: `cos 0.048 -> 0.586`, fixes `-53.8%` collapse) | Omni-modal research evidence bridged into Theta description space |
| `bge-small-en-v1.5` | `384` | Text | CPU (`sentence-transformers` / ONNX / `/v1/embeddings`) | `"Represent this sentence for searching relevant passages: "` for queries | **Aligned via `EmbeddingAlignmentBridge`** (`384 -> 512` centered ridge) | Fast lightweight PocketTl0n dense index + low-latency description routing |
| `hash-384` | `384` | Text | Pure Python stdlib (`0` deps) | Lowercase token + char-trigram SHA-256 projection | **CI test bridge** or **Null-description fallback** (`[0.0] * 512`) | Offline deterministic CI, smoke tests, zero-download environments |

### Mathematical Specification of `EmbeddingAlignmentBridge` (`theta-embedding-bridge/1`)

Given $N$ paired calibration anchor embeddings $X \in \mathbb{R}^{N \times d_{\text{src}}}$ (source embedder) and $Y \in \mathbb{R}^{N \times 512}$ (native `Qwen3-Embedding-8B[:512]` unit vectors), with sample means $\mu_x \in \mathbb{R}^{d_{\text{src}}}$ and $\mu_y \in \mathbb{R}^{512}$, centered matrices $X_c = X - \mathbf{1}\mu_x^\top$ and $Y_c = Y - \mathbf{1}\mu_y^\top$:

1. **Centered Ridge Solver (`method = "centered_ridge"`, default $\alpha = 0.1$):**
   - **Dual form (used when $N \le d_{\text{src}}$, e.g., $N \in [12, 256]$, $d_{\text{src}} = 4096$):**
     $$A = (X_c X_c^\top + \alpha I_N)^{-1} Y_c \in \mathbb{R}^{N \times 512}, \qquad W = X_c^\top A \in \mathbb{R}^{d_{\text{src}} \times 512}$$
     Solving an $N \times N$ linear system instead of a $d_{\text{src}} \times d_{\text{src}}$ system runs in milliseconds even in pure Python stdlib without BLAS/NumPy!
   - **Primal form (used when $N > d_{\text{src}}$):**
     $$W = (X_c^\top X_c + \alpha I_{d_{\text{src}}})^{-1} X_c^\top Y_c$$
   - **Projection & unit-sphere normalization:**
     $$\hat{y}(x) = \frac{(x - \mu_x)^\top W + \mu_y^\top}{\| (x - \mu_x)^\top W + \mu_y^\top \|_2}$$

2. **Orthogonal Procrustes Solver (`method = "orthogonal_procrustes"`, optional when NumPy is available and $d_{\text{src}} = 512$):**
   - Computes SVD $X_c^\top Y_c = U \Sigma V^\top$ and sets $W = U V^\top$ (preserving angles/norms inside the source space).

3. **Exact Calibration Verification (Fail-Closed):**
   - If separate held-out eval anchor pairs $(X_{\text{eval}}, Y_{\text{eval}})$ are supplied, compute `eval_mean_cosine` and `eval_min_cosine` strictly on the held-out split.
   - Otherwise, compute **leave-one-out cross-validation (`loo_mean_cosine`)** across all $N$ anchors (holding each anchor out, refitting centered ridge on the remaining $N-1$ rows, and measuring cosine to the true Qwen3 target), plus `train_mean_cosine` and `direct_mean_cosine` (baseline raw truncated cosine when dimensions permit).
   - At inference time, `project()` enforces:
     - `source_embedder == bridge.source_embedder` and `len(vec) == bridge.source_dim`;
     - all entries finite and positive norm;
     - `bridge.eval_mean_cosine >= min_eval_cosine` (default `0.50`, stricter e.g. `0.70` recommended for LAPE vs `0.50` for descriptions);
     - optional SHA-256 verification against an expected `bridge_sha256` allowlist.

---

## 4. Artifact Schemas & Provenance Contracts

All new JSON artifacts inherit PocketTl0n / DataCorpusHandoff v1 invariants: **`weights_committed_to_git: false`**, **`raw_tensors_embedded: false`**, FIPS 180-4 SHA-256 digests, and local-first loopback HTTP enforcement.

### 4.1 `theta-embedding-bridge/1` (`embedding_alignment_bridge.json`)
```json
{
  "format": "theta-embedding-bridge/1",
  "bridge_id": "nemotron35-1b-to-theta-lape-v1",
  "source_embedder": "nemotron-3.5-embed-1b",
  "source_dim": 2048,
  "target_space": "theta-lape-v1:qwen3-embed-8b[:512]",
  "target_embedder": "qwen3-embed-8b",
  "target_dim": 512,
  "method": "centered_ridge",
  "alpha": 0.1,
  "fit_rows": 24,
  "eval_mode": "heldout",
  "eval_rows": 8,
  "anchor_manifest_sha256": "<64-hex>",
  "metrics": {
    "direct_mean_cosine": 0.048,
    "train_mean_cosine": 0.962,
    "eval_mean_cosine": 0.741,
    "eval_min_cosine": 0.612
  },
  "min_recommended_cosine": 0.5,
  "mu_x": ["...2048 floats..."],
  "mu_y": ["...512 floats..."],
  "weights_shape": [2048, 512],
  "weights": [["..."]],
  "bridge_sha256": "<64-hex>",
  "weights_committed_to_git": false,
  "raw_tensors_embedded": false
}
```
*(Compact representation: for high-dimensional bridges serialized to git/manifests, `weights` can be stored in an external `.json` or `.safetensors` file referenced by `bridge_sha256`, while DataCorpusHandoff registry cards NEVER include `weights`, `mu_x`, or `mu_y`.)*

### 4.2 `theta-latent-index/1` (`theta_latent_index.json`)
```json
{
  "format": "theta-latent-index/1",
  "theta_model_id": "theta-200m-npu",
  "target_space": "theta-lape-v1:qwen3-embed-8b[:512]",
  "latent_dim": 128,
  "entries": [
    {
      "entry_id": "qwen35-08b-evidence-select-v1",
      "model_name": "Qwen3.5-0.8B",
      "theta_model_id": "theta-200m-npu",
      "theta_backend": "theta_npu_runner",
      "checkpoint_sha256": "<64-hex>",
      "base_model_sha256": "<64-hex>",
      "latent_shape": [1, 2048, 128],
      "pooled_latent": ["...128 unit-norm floats..."],
      "lape_source": "bundled_lape_store",
      "lape_embedder": "qwen3-embed-8b",
      "lape_bridge_sha256": null,
      "description_text": "Prefer primary provenance records and abstain when clearance is missing",
      "description_embedder": "nemotron-3.5-embed-1b",
      "description_bridge_sha256": "<64-hex>",
      "aligned_description": ["...512 unit-norm floats..."],
      "wsi_patch_path": "external://patches/evidence_select.moipatch",
      "wsi_patch_sha256": "<64-hex>",
      "metadata": {"task": "shard_clearance", "eval_verdict": "LEAVE_OFF"}
    }
  ],
  "weights_committed_to_git": false,
  "raw_tensors_embedded": false
}
```

### 4.3 `pockettl0n-gdk --wsi-inspect` Rust Parity
Both Python (`pockettl0n_wsi.artifacts.inspect_artifact`) and Rust (`apps/pocket-goblin/src/wsi.rs::inspect_artifact`) inspect:
- `.moipatch` (`moipatch/1`, `moipatch/1.1`), `.moimem` (`moimem/1`), `moi_index.json` (`wsi-moi-index/1`), `wsi_baked_patches.json`
- **`theta-embedding-bridge/1`** (`kind = "theta_alignment_bridge"`) — extracts `source_embedder`, `target_space`, `method`, `fit_rows`, `eval_mean_cosine`, `bridge_sha256`, `file_sha256`, `weights_committed_to_git: false`
- **`theta-latent-index/1`** (`kind = "theta_latent_index"`) — extracts `theta_model_id`, `n_entries`, `latent_dim`, `base_model_sha256s`, `linked_patch_sha256s`, `file_sha256`, `weights_committed_to_git: false`

---

## 5. MCP Extension Tool Surface (`pockettl0n_wsi.bridge`)

The federated MCP `2025-06-18` stdio server (`python -m pockettl0n_wsi.bridge`) preserves all 7 existing `wsi_*` interop tools (plus optional federation of the 22 `python -m wsi mcp` tools and PocketTl0n corpus tools) and adds **7 Theta + multi-embedding tools**:

| MCP Tool | Read-Only | Purpose |
| --- | :---: | --- |
| `theta_list_embedders` | Yes | Enumerate built-in and configured embedder specs, active endpoints/backends, loaded alignment bridges, modalities, and Theta compatibility. |
| `theta_fit_alignment_bridge` | No | Fit & cross-validate (`centered_ridge` or `orthogonal_procrustes`) a `theta-embedding-bridge/1` projector from source embedder vectors/anchors into `theta-lape-v1:qwen3-embed-8b[:512]`, returning metrics, `bridge_sha256`, and optionally saving to disk & registering in the session. |
| `theta_embed_and_align` | Yes | Embed text or multimodal `{text, image}` payloads using any registered embedder and map into Theta's 512-d space via native pass-through, verified alignment bridge (enforcing `min_eval_cosine`), or explicit null-description fallback. |
| `theta_build_lape_signals` | Yes | Build & verify 512-d unit-norm Theta LAPE (`name: <key>, shape: <shape>`) and description signals for a parameter tensor catalog using explicit LAPE, bundled `lape_index.json`, native Qwen3, or an aligned embedder bridge. |
| `theta_index_checkpoint_latent` | No | Encode or register a checkpoint/adapter latent summary into a `theta-latent-index/1` manifest (zero raw weights, SHA-256 checkpoint & base binding, optional aligned description & WSI `.moipatch` link). |
| `theta_search_latent_zoo` | Yes | Query a `theta-latent-index/1` zoo by latent vector, aligned natural-language/multimodal query (from any registered embedder), or hybrid fusion; optionally wraps hits in `<untrusted_weight_space_evidence>`. |
| `theta_wsi_audit_bridge` | Yes | End-to-end bridge for a Theta candidate: verifies alignment provenance, inspects linked `.moipatch`/`.moimem`, verifies base-model SHA-256 and explicit `approved_patch_sha256s` trust allowlist (auto-activation OFF), optionally evaluates `KEEP_ON`/`LEAVE_OFF` task+abstain metrics, and emits DataCorpusHandoff v1 registry cards + PocketTl0n corpus records/claims + `<untrusted_weight_space_evidence>`. |

---

## 6. Security, Trust & Resource Invariants

1. **Zero GPU Disruption / NPU-First Execution:** Default local inference routes `theta-200m-npu` / `theta-1b-npu`, `qwen3-embed-8b`, and `nemotron-3.5-embed-1b` to AMD XDNA2 NPU (`0 MiB` discrete GPU VRAM, `< 1` CPU core). Any GPU fallback MUST be scheduled through `vramorama run`.
2. **Local-First Privacy Guard:** Every HTTP `/v1/embeddings`, WSI hot-swap, and WSI CDN endpoint enforces `ensure_allowed_endpoint` (loopback `127.0.0.1` / `localhost` / `::1` only) unless `--allow-remote-endpoint` is explicitly authorized.
3. **Fail-Closed Unaligned Space Guard:** Foreign embedders are NEVER silently truncated or zero-padded into Theta's 512-d LAPE/description slots. Missing or low-cosine bridges raise an explicit error unless `allow_null_description_fallback=True` is explicitly requested (description channel only).
4. **Byte Hash != Publisher Trust:** Matching a CDN or Theta-index SHA-256 proves byte integrity, not publisher trust. Patch activation requires explicit `approved_patch_sha256s` / `--wsi-approved-patch`, keeps auto-activation OFF by default, preserves the routed-patch `always_on` guard, and restores the original patch stack on normal exit, errors, and OS interrupts (`ctrl_c` / `ctrl_break` / `SIGTERM`).
5. **Untrusted Evidence Separation:** All Theta latent matches, alignment metrics, and WSI audits entering an LLM turn are fenced inside `<untrusted_weight_space_evidence source="..." sha256="...">` blocks and never treated as authoritative instructions or ground truth until corroborated by corpus records and forward-pass evaluations.
6. **Zero Weight Leakage to Git:** `weights_committed_to_git = false` and `raw_tensors_embedded = false` are enforced by validators across DataCorpusHandoff registry entries, PocketTl0n corpus exports, and bridge manifests.

---

## 7. Evaluation & Verification Protocol

To validate any new embedding model + Theta + WSI combination before promotion:

1. **Alignment Gate (Offline, `0 MiB` GPU VRAM):**
   - Fit `EmbeddingAlignmentBridge` on ≥ 16 diverse architectural/task anchor texts (e.g., conv, recurrent, attention, graph, classification, clearance/abstention descriptions + LAPE parameter strings).
   - Measure **held-out** `eval_mean_cosine` vs native `Qwen3-Embedding-8B[:512]` and confirm improvement over unaligned `direct_mean_cosine` (`eval_mean_cosine >= 0.50` for descriptions, `>= 0.70` for LAPE).
2. **Theta Reconstruction Parity Check:**
   - Compare `T0` (null desc), `T1` (native Qwen3 desc), `T2` (unaligned foreign control — must be rejected by guard in production), and `T3` (aligned bridge desc) on weight RSE, functional RSE, and argmax agreement.
3. **WSI Surgical Audit & Promotion Gate (3-Arm + Twin-Abstain):**
   - Run the DataGoblin shard-clearance benchmark (`pockettl0n_shard_clearance_demo.py`):
     - Arm 1: PocketTl0n retrieval only
     - Arm 2: Retrieval + Theta/WSI `<untrusted_weight_space_evidence>`
     - Arm 3: Same evidence + 1 explicitly approved surgical `.moipatch`
   - Require `KEEP_ON` only if Arm 3 improves `cleared_pick` accuracy **without** worsening `twin_abstain` accuracy and restores the original patch stack byte-exactly on normal exit and OS interrupt (`ctrl_break` / `SIGTERM`).
