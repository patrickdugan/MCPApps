# PocketTl0n adapter & Weight-Space Index (`wsi`) interop

DataGoblin imports and targeted tests for research-memory skills (`src/datagoblin/`), plus the **`pockettl0n_wsi`** interoperability package (`src/pockettl0n_wsi/`) for [`weight-space-index`](https://github.com/patrickdugan/weight-space-index).

Use the [pinned DataGoblin checkout](https://github.com/MoralityLabAI/DataGoblin/tree/94c7a4a8b3048c09cba0d447e1be45ed7dca8f7b) for the DataGoblin Python package, provenance modules, and authorized development fixtures. No trajectory data, weight binaries, or credentials are committed here (`weights_committed_to_git=false`).

## Weight-Space Index (`wsi`) interop (`src/pockettl0n_wsi/`)

Pure-stdlib Python interoperability (no PyTorch or `safetensors` required for inspection, provenance, or HTTP/MCP clients; optional direct `wsi` hooks activate automatically when `weight-space-index` is importable):

| Module | Capability |
| --- | --- |
| `pockettl0n_wsi.artifacts` | Pure-stdlib `.moipatch` (`moipatch/1`, `moipatch/1.1`), `.moimem` (`moimem/1`), `moi_index.json` (`wsi-moi-index/1`), and `wsi_baked_patches.json` inspection, SHA-256 verification, DataCorpusHandoff v1 external-registry cards, PocketTl0n corpus evidence/claim export (`artifact_to_pockettl0n_evidence`), and `<untrusted_weight_space_evidence>` packet wrapping. |
| `pockettl0n_wsi.clients` | `WsiHotswapClient` (`wsi/serve.py` with scoped `activated(...)` restore-on-exit & routed-patch `always_on` guard), `WsiCdnClient` (`wsi/cdn.py` `api` + `static` modes with SHA-256 verification & LRU/disk cache), and `WsiMcpClient` (`python -m wsi mcp` 22-tool stdio JSON-RPC 2.0 client). All network clients enforce a local-first loopback guard unless `allow_remote=True`. |
| `pockettl0n_wsi.bridge` | MCP `2025-06-18` stdio server (`python -m pockettl0n_wsi.bridge`) exposing 7 WSI interop tools (`wsi_inspect_artifact`, `wsi_cdn_resolve`, `wsi_hotswap_status`, `wsi_hotswap_apply`, `wsi_build_evidence_packet`, `wsi_handoff_registry_entry`, `wsi_to_corpus_records`) plus optional federation of all 22 `wsi_*` tools (`--wsi-mcp`) and PocketTl0n corpus tools (`--pockettl0n-db`). |
| `pockettl0n_wsi.live` | Optional in-process hooks (`build_catalog_with_provenance`, `stream_wsi_for_turn`, `call_wsi_mcp_inprocess`) when `weight-space-index` is available. |

### Quickstart

```bash
# Run PocketTl0n <-> WSI interop tests (stdlib tests always run; live WSI tests run when `wsi` or WSI_REPO is available)
PYTHONPATH=apps/pockettl0n/src python -m pytest apps/pockettl0n/tests/test_wsi_interop.py -v

# Start the federated PocketTl0n + WSI MCP 2025-06-18 stdio bridge
PYTHONPATH=apps/pockettl0n/src python -m pockettl0n_wsi.bridge \
  --wsi-hotswap-url http://127.0.0.1:8000/v1/ \
  --wsi-cdn-url http://127.0.0.1:8080 --wsi-cdn-mode api \
  --wsi-mcp --wsi-cwd /path/to/weight-space-index \
  --pockettl0n-db /path/to/corpus.db --pockettl0n-cwd /path/to/HybridTRMLDT
```
