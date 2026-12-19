"""Federated PocketTl0n <-> Weight-Space Index (WSI) <-> Theta MCP 2025-06-18 stdio bridge.

Exposes 14 zero-GPU PocketTl0n-WSI-Theta interop tools directly over JSON-RPC 2.0 stdio
(returning both MCP 2025-06-18 `structuredContent` and MCP 2024-11-05 JSON text blocks):

  WSI interop tools (7):
    1. `wsi_inspect_artifact`       — pure-Python `.moipatch`/`.moimem`/`moi_index.json`/Theta manifest inspection + SHA-256
    2. `wsi_cdn_resolve`            — resolve & SHA-256-verify `.moimem`/`.moipatch` blobs from a WSI CDN
    3. `wsi_hotswap_status`         — query active/loaded patches on a WSI hot-swap server (`wsi/serve.py`)
    4. `wsi_hotswap_apply`          — SHA-256 verify + load/activate patches with routed-always_on & trust allowlist guards
    5. `wsi_build_evidence_packet`  — wrap WSI/Theta outputs in `<untrusted_weight_space_evidence>` with SHA-256 digests
    6. `wsi_handoff_registry_entry` — build & validate a DataCorpusHandoff v1 external registry card
    7. `wsi_to_corpus_records`      — convert WSI/Theta artifact provenance into PocketTl0n corpus records + claims

  Theta + multi-embedding interop tools (7):
    8.  `theta_list_embedders`          — enumerate built-in/registered embedders, loaded bridges, and Theta compatibility
    9.  `theta_fit_alignment_bridge`    — fit & cross-validate a `theta-embedding-bridge/1` map into Qwen3[:512] space
    10. `theta_embed_and_align`         — embed text/multimodal inputs and project into Theta 512-d space (fail-closed)
    11. `theta_build_lape_signals`      — build/verify Theta `lape-v1` tensor signals and aligned description vectors
    12. `theta_index_checkpoint_latent` — register a weight-free Theta latent summary into a `theta-latent-index/1` zoo
    13. `theta_search_latent_zoo`       — search a `theta-latent-index/1` zoo by latent, cross-embedder query, or hybrid fusion
    14. `theta_wsi_audit_bridge`        — Theta candidate -> WSI patch audit -> trust allowlist -> KEEP_ON/LEAVE_OFF -> PocketTl0n provenance

Optionally federates:
  - All 22 `wsi_*` tools from `python -m wsi mcp` (`--wsi-mcp` / `--wsi-cwd`)
  - All PocketTl0n corpus tools from `MCP.PocketTl0n.server` (`--pockettl0n-db` / `--pockettl0n-cwd`)

Run:
    python -m pockettl0n_wsi.bridge [--wsi-hotswap-url URL] [--wsi-cdn-url URL]
                                    [--wsi-cdn-mode api|static] [--wsi-mcp]
                                    [--wsi-cwd PATH] [--pockettl0n-db CORPUS.db]
                                    [--embedder NAME=URL_OR_HASH ...]
                                    [--alignment-bridge PATH ...]
                                    [--theta-latent-index PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .alignment import (
    DEFAULT_MIN_DESCRIPTION_COSINE,
    DEFAULT_MIN_LAPE_COSINE,
    EmbeddingAlignmentBridge,
    project_to_theta_space,
)
from .artifacts import (
    artifact_to_pockettl0n_evidence,
    build_handoff_external_registry_entry,
    build_untrusted_wsi_evidence_packet,
    inspect_artifact,
    sha256_bytes,
    validate_wsi_handoff_registry,
    verify_artifact_model_shas,
)
from .clients import WsiCdnClient, WsiHotswapClient, WsiMcpClient
from .embedders import THETA_SIGNAL_DIM, EmbedderRegistry
from .theta_ext import (
    ThetaLatentIndex,
    audit_theta_candidate_with_wsi,
    build_lape_signals,
    structural_sketch_latent,
)

PROTOCOL_VERSION = "2025-06-18"
SERVER_VERSION = "0.2.0-wsi-theta-interop"


def _tool_def(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
    *,
    read_only: bool = True,
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "annotations": {"readOnlyHint": read_only},
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


WSI_BRIDGE_TOOLS: list[dict[str, Any]] = [
    _tool_def(
        "wsi_inspect_artifact",
        "Inspect a WSI .moipatch, .moimem, moi_index.json, wsi_baked_patches.json, theta-embedding-bridge/1, or theta-latent-index/1 file without PyTorch or model weights, returning SHA-256 fingerprints and structural metadata.",
        {
            "path": {"type": "string", "description": "Path to WSI or Theta JSON/safetensors artifact"},
            "expected_model_shas": {"type": "array", "items": {"type": "string"}},
        },
        ["path"],
        read_only=True,
    ),
    _tool_def(
        "wsi_cdn_resolve",
        "Resolve and optionally download + SHA-256 verify matching .moimem/.moipatch payloads from a WSI Zero-GPU Streaming CDN (api or static mode).",
        {
            "query": {"type": "string"},
            "cdn_url": {"type": "string", "description": "Optional override for default CDN URL"},
            "mode": {"type": "string", "enum": ["api", "static"]},
            "kind": {"type": "string", "enum": ["memory", "patch", "all"]},
            "model_sha256": {"type": "array", "items": {"type": "string"}},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 32},
            "fetch_blobs": {"type": "boolean"},
            "cache_dir": {"type": "string"},
            "verify_sha256": {"type": "boolean"},
        },
        ["query"],
        read_only=True,
    ),
    _tool_def(
        "wsi_hotswap_status",
        "Query health, loaded patches, and active patch stack on a live WSI hot-swap server (wsi/serve.py).",
        {
            "hotswap_url": {"type": "string", "description": "Optional override for default hot-swap URL"},
        },
        [],
        read_only=True,
    ),
    _tool_def(
        "wsi_hotswap_apply",
        "Inspect, SHA-256 validate, load, and/or activate .moipatch files on a live WSI hot-swap server (rejects forcing routed patches into always_on unless allow_routed_always_on=true).",
        {
            "hotswap_url": {"type": "string"},
            "load": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["name", "path"],
                },
            },
            "activate": {"type": "array", "items": {"type": "string"}},
            "mode": {"type": "string", "enum": ["auto", "always_on", "off"]},
            "allow_routed_always_on": {"type": "boolean"},
            "expected_model_shas": {"type": "array", "items": {"type": "string"}},
            "approved_patch_sha256s": {"type": "array", "items": {"type": "string"}},
            "require_approval": {"type": "boolean"},
        },
        [],
        read_only=False,
    ),
    _tool_def(
        "wsi_build_evidence_packet",
        "Wrap WSI or Theta outputs/manifests into a token/char-bounded <untrusted_weight_space_evidence> packet with deterministic SHA-256 digests for PocketTl0n.",
        {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string"},
                        "payload": {},
                    },
                    "required": ["source", "payload"],
                },
            },
            "budget_chars": {"type": "integer", "minimum": 256, "maximum": 100000},
        },
        ["items"],
        read_only=True,
    ),
    _tool_def(
        "wsi_handoff_registry_entry",
        "Build and validate a DataCorpusHandoff v1 external checkpoint/patch/bridge registry card (weights_committed_to_git=false).",
        {
            "path": {"type": "string"},
            "source_uri": {"type": "string"},
        },
        ["path"],
        read_only=True,
    ),
    _tool_def(
        "wsi_to_corpus_records",
        "Convert a WSI or Theta artifact manifest into PocketTl0n corpus evidence records and typed claims ready for MCP.PocketTl0n.store.build_research_db.",
        {
            "path": {"type": "string"},
            "repo": {"type": "string"},
            "commit_sha": {"type": "string"},
            "revision": {"type": "string"},
            "source_path": {"type": "string"},
        },
        ["path"],
        read_only=True,
    ),
]

THETA_BRIDGE_TOOLS: list[dict[str, Any]] = [
    _tool_def(
        "theta_list_embedders",
        "List registered local embedding backends, built-in embedder specs (Qwen3, Nemotron-3.5 multimodal, WeMM, BGE, hash), loaded alignment bridges, and Theta 512-d conditioning compatibility.",
        {},
        [],
        read_only=True,
    ),
    _tool_def(
        "theta_fit_alignment_bridge",
        "Fit and cross-validate a SHA-256-verified theta-embedding-bridge/1 linear projector (centered_ridge or orthogonal_procrustes) from a source embedder into Theta's 512-d Qwen3-Embedding-8B[:512] conditioning space.",
        {
            "source_embedder": {"type": "string"},
            "target_embedder": {"type": "string"},
            "anchor_inputs": {"type": "array"},
            "eval_anchor_inputs": {"type": "array"},
            "source_vectors": {"type": "array"},
            "target_vectors": {"type": "array"},
            "eval_source_vectors": {"type": "array"},
            "eval_target_vectors": {"type": "array"},
            "anchor_ids": {"type": "array", "items": {"type": "string"}},
            "bridge_id": {"type": "string"},
            "method": {"type": "string", "enum": ["centered_ridge", "orthogonal_procrustes"]},
            "alpha": {"type": "number"},
            "target_dim": {"type": "integer", "minimum": 8, "maximum": 4096},
            "min_recommended_cosine": {"type": "number"},
            "save_path": {"type": "string"},
            "register": {"type": "boolean"},
        },
        ["source_embedder"],
        read_only=False,
    ),
    _tool_def(
        "theta_embed_and_align",
        "Embed text or multimodal {text, image} inputs with a registered embedder and route them into Theta's 512-d conditioning space via native pass-through, verified alignment bridge, or explicit null-description fallback.",
        {
            "embedder": {"type": "string"},
            "inputs": {"type": "array"},
            "channel": {"type": "string", "enum": ["description", "lape"]},
            "role": {"type": "string", "enum": ["description", "lape", "query", "passage"]},
            "prefix": {"type": "string"},
            "bridge_id": {"type": "string"},
            "bridge_path": {"type": "string"},
            "min_eval_cosine": {"type": "number"},
            "expected_bridge_sha256": {"type": "string"},
            "allow_null_description_fallback": {"type": "boolean"},
            "target_dim": {"type": "integer", "minimum": 8, "maximum": 4096},
            "include_vectors": {"type": "boolean"},
        },
        ["embedder", "inputs"],
        read_only=True,
    ),
    _tool_def(
        "theta_build_lape_signals",
        "Build and verify Theta 512-d unit-norm LAPE signals (name: <key>, shape: <shape>) and optional aligned description conditioning vectors for a parameter tensor catalog.",
        {
            "tensors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "shape": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["name", "shape"],
                },
            },
            "lape_embedder": {"type": "string"},
            "lape_bridge_id": {"type": "string"},
            "lape_bridge_path": {"type": "string"},
            "explicit_lape": {"type": "object"},
            "bundled_lape": {"type": "object"},
            "description_input": {},
            "description_embedder": {"type": "string"},
            "description_bridge_id": {"type": "string"},
            "description_bridge_path": {"type": "string"},
            "min_lape_cosine": {"type": "number"},
            "min_description_cosine": {"type": "number"},
            "allow_null_description_fallback": {"type": "boolean"},
            "target_dim": {"type": "integer", "minimum": 8, "maximum": 4096},
            "include_vectors": {"type": "boolean"},
        },
        ["tensors"],
        read_only=True,
    ),
    _tool_def(
        "theta_index_checkpoint_latent",
        "Register a weight-free Theta checkpoint/adapter latent summary into a theta-latent-index/1 zoo manifest with SHA-256 provenance and optional aligned description & WSI patch link.",
        {
            "entry_id": {"type": "string"},
            "model_name": {"type": "string"},
            "theta_model_id": {"type": "string"},
            "theta_backend": {"type": "string"},
            "checkpoint_sha256": {"type": "string"},
            "base_model_sha256": {"type": "string"},
            "pooled_latent": {"type": "array", "items": {"type": "number"}},
            "tensors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "shape": {"type": "array", "items": {"type": "integer"}},
                        "dtype": {"type": "string"},
                    },
                    "required": ["name", "shape"],
                },
            },
            "latent_dim": {"type": "integer", "minimum": 8, "maximum": 2048},
            "latent_shape": {"type": "array", "items": {"type": "integer"}},
            "lape_source": {"type": "string"},
            "lape_embedder": {"type": "string"},
            "lape_bridge_sha256": {"type": "string"},
            "description_text": {"type": "string"},
            "description_input": {},
            "description_embedder": {"type": "string"},
            "description_bridge_id": {"type": "string"},
            "description_bridge_path": {"type": "string"},
            "aligned_description": {"type": "array", "items": {"type": "number"}},
            "min_description_cosine": {"type": "number"},
            "allow_null_description_fallback": {"type": "boolean"},
            "wsi_patch_path": {"type": "string"},
            "wsi_patch_sha256": {"type": "string"},
            "metadata": {"type": "object"},
            "index_path": {"type": "string"},
        },
        ["entry_id"],
        read_only=False,
    ),
    _tool_def(
        "theta_search_latent_zoo",
        "Search a theta-latent-index/1 checkpoint/adapter zoo by latent vector, cross-embedder aligned natural-language/multimodal query, or hybrid fusion, returning ranked matches and untrusted evidence.",
        {
            "index_path": {"type": "string"},
            "query_latent": {"type": "array", "items": {"type": "number"}},
            "query_input": {},
            "query_embedder": {"type": "string"},
            "query_bridge_id": {"type": "string"},
            "query_bridge_path": {"type": "string"},
            "query_description_vec": {"type": "array", "items": {"type": "number"}},
            "min_eval_cosine": {"type": "number"},
            "latent_weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "theta_model_id": {"type": "string"},
            "base_model_sha256": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 64},
            "include_evidence_packet": {"type": "boolean"},
            "budget_chars": {"type": "integer", "minimum": 256, "maximum": 100000},
        },
        [],
        read_only=True,
    ),
    _tool_def(
        "theta_wsi_audit_bridge",
        "Audit a Theta latent candidate + linked WSI .moipatch/.moimem with base-model SHA-256 verification, explicit approved_patch_sha256s trust allowlist (auto-activation OFF), KEEP_ON/LEAVE_OFF promotion gate, DataCorpusHandoff registry cards, and PocketTl0n corpus records.",
        {
            "entry_id": {"type": "string"},
            "index_path": {"type": "string"},
            "theta_entry": {"type": "object"},
            "patch_path": {"type": "string"},
            "alignment_bridge_path": {"type": "string"},
            "expected_model_shas": {"type": "array", "items": {"type": "string"}},
            "approved_patch_sha256s": {"type": "array", "items": {"type": "string"}},
            "require_approval": {"type": "boolean"},
            "eval_metrics": {"type": "object"},
            "wsi_model_dir": {"type": "string"},
            "budget_chars": {"type": "integer", "minimum": 256, "maximum": 100000},
            "repo": {"type": "string"},
            "commit_sha": {"type": "string"},
            "revision": {"type": "string"},
        },
        [],
        read_only=True,
    ),
]

BRIDGE_TOOLS: list[dict[str, Any]] = [*WSI_BRIDGE_TOOLS, *THETA_BRIDGE_TOOLS]
_BRIDGE_TOOL_NAMES = frozenset(t["name"] for t in BRIDGE_TOOLS)


class PocketTl0nWsiBridge:
    """In-process and stdio JSON-RPC 2.0 bridge uniting PocketTl0n, WSI, Theta, and multi-embedders."""

    def __init__(
        self,
        *,
        hotswap_url: str | None = None,
        cdn_url: str | None = None,
        cdn_mode: str = "api",
        cdn_cache_dir: str | Path | None = None,
        allow_remote: bool = False,
        wsi_mcp_client: WsiMcpClient | None = None,
        pockettl0n_mcp_client: WsiMcpClient | None = None,
        embedder_registry: EmbedderRegistry | None = None,
        alignment_bridges: list[EmbeddingAlignmentBridge] | None = None,
        theta_latent_index: ThetaLatentIndex | None = None,
        theta_latent_index_path: str | Path | None = None,
    ) -> None:
        self.hotswap_url = hotswap_url
        self.cdn_url = cdn_url
        self.cdn_mode = cdn_mode
        self.cdn_cache_dir = Path(cdn_cache_dir) if cdn_cache_dir is not None else None
        self.allow_remote = bool(allow_remote)
        self._wsi_mcp = wsi_mcp_client
        self._ptl_mcp = pockettl0n_mcp_client
        self._cdn_clients: dict[tuple[str, str, str], WsiCdnClient] = {}
        self._wsi_tool_names: set[str] = set()
        self._ptl_tool_names: set[str] = set()
        self._federated_schemas: list[dict[str, Any]] = []

        self.embedders = embedder_registry or EmbedderRegistry(
            register_default_hash=True, allow_remote=self.allow_remote
        )
        self._bridges_by_id: dict[str, EmbeddingAlignmentBridge] = {}
        self._bridges_by_source: dict[str, EmbeddingAlignmentBridge] = {}
        for br in alignment_bridges or []:
            self.register_alignment_bridge(br)

        self.theta_latent_index_path = Path(theta_latent_index_path) if theta_latent_index_path else None
        if theta_latent_index is not None:
            self.theta_latent_index = theta_latent_index
        elif self.theta_latent_index_path is not None and self.theta_latent_index_path.is_file():
            self.theta_latent_index = ThetaLatentIndex.load(self.theta_latent_index_path)
        else:
            self.theta_latent_index = ThetaLatentIndex()

    def register_alignment_bridge(self, bridge: EmbeddingAlignmentBridge) -> None:
        self._bridges_by_id[bridge.bridge_id] = bridge
        self._bridges_by_source[bridge.source_embedder] = bridge

    def _resolve_bridge(
        self,
        *,
        source_embedder: str | None = None,
        bridge_id: str | None = None,
        bridge_path: str | None = None,
    ) -> EmbeddingAlignmentBridge | None:
        if bridge_path:
            return EmbeddingAlignmentBridge.load(bridge_path, verify_integrity=True)
        if bridge_id:
            if bridge_id not in self._bridges_by_id:
                raise KeyError(
                    f"Alignment bridge {bridge_id!r} not loaded (loaded: {sorted(self._bridges_by_id.keys())})"
                )
            return self._bridges_by_id[bridge_id]
        if source_embedder and source_embedder in self._bridges_by_source:
            return self._bridges_by_source[source_embedder]
        return None

    def _load_or_default_index(self, index_path: str | None) -> tuple[ThetaLatentIndex, Path | None]:
        if index_path:
            p = Path(index_path)
            if p.is_file():
                return ThetaLatentIndex.load(p), p
            return ThetaLatentIndex(), p
        return self.theta_latent_index, self.theta_latent_index_path

    def start_upstreams(self) -> None:
        self._wsi_tool_names.clear()
        self._ptl_tool_names.clear()
        self._federated_schemas.clear()
        seen = set(_BRIDGE_TOOL_NAMES)

        if self._wsi_mcp is not None:
            self._wsi_mcp.start()
            for t in self._wsi_mcp.list_tools():
                nm = str(t.get("name") or "")
                if nm and nm not in seen:
                    seen.add(nm)
                    self._wsi_tool_names.add(nm)
                    self._federated_schemas.append(t)

        if self._ptl_mcp is not None:
            self._ptl_mcp.start()
            for t in self._ptl_mcp.list_tools():
                nm = str(t.get("name") or "")
                if nm and nm not in seen:
                    seen.add(nm)
                    self._ptl_tool_names.add(nm)
                    self._federated_schemas.append(t)

    def close(self) -> None:
        if self._wsi_mcp is not None:
            self._wsi_mcp.close()
        if self._ptl_mcp is not None:
            self._ptl_mcp.close()

    def __enter__(self) -> "PocketTl0nWsiBridge":
        self.start_upstreams()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def list_tools(self) -> list[dict[str, Any]]:
        return [*BRIDGE_TOOLS, *self._federated_schemas]

    def _get_cdn_client(self, url: str, mode: str, cache_dir: str | None) -> WsiCdnClient:
        eff_cache = Path(cache_dir) if cache_dir else self.cdn_cache_dir
        key = (url, mode, str(eff_cache or ""))
        if key not in self._cdn_clients:
            self._cdn_clients[key] = WsiCdnClient(
                url,
                mode=mode,
                allow_remote=self.allow_remote,
                cache_dir=eff_cache,
            )
        return self._cdn_clients[key]

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        a = dict(args or {})

        # ---- WSI interop tools ----
        if name == "wsi_inspect_artifact":
            manifest = inspect_artifact(a["path"])
            verify_artifact_model_shas(manifest, a.get("expected_model_shas"))
            return manifest

        if name == "wsi_cdn_resolve":
            url = str(a.get("cdn_url") or self.cdn_url or "")
            if not url:
                raise ValueError("Provide `cdn_url` or configure `--wsi-cdn-url`")
            mode = str(a.get("mode") or self.cdn_mode)
            client = self._get_cdn_client(url, mode, a.get("cache_dir"))
            model_shas = a.get("model_sha256")
            kind = a.get("kind")
            top_k = int(a.get("top_k", 4))
            if bool(a.get("fetch_blobs", True)):
                return client.resolve_and_fetch(
                    str(a["query"]),
                    model_sha256=model_shas,
                    kind=kind,
                    top_k=top_k,
                    verify_sha256=bool(a.get("verify_sha256", True)),
                )
            matches = client.resolve(
                str(a["query"]), model_sha256=model_shas, kind=kind, top_k=top_k
            )
            return {"mode": mode, "query": str(a["query"]), "matched_count": len(matches), "matches": matches}

        if name == "wsi_hotswap_status":
            url = str(a.get("hotswap_url") or self.hotswap_url or "")
            if not url:
                raise ValueError("Provide `hotswap_url` or configure `--wsi-hotswap-url`")
            cli = WsiHotswapClient(url, allow_remote=self.allow_remote)
            return {"health": cli.health(), "patches": cli.list_patches()}

        if name == "wsi_hotswap_apply":
            url = str(a.get("hotswap_url") or self.hotswap_url or "")
            if not url:
                raise ValueError("Provide `hotswap_url` or configure `--wsi-hotswap-url`")
            cli = WsiHotswapClient(url, allow_remote=self.allow_remote)
            mode = str(a.get("mode") or "auto")
            allow_routed = bool(a.get("allow_routed_always_on", False))
            expected_shas = a.get("expected_model_shas")
            approved_shas = a.get("approved_patch_sha256s")
            require_approval = bool(a.get("require_approval", False))
            loaded: list[dict[str, Any]] = []
            for spec in a.get("load") or []:
                loaded.append(
                    cli.load_patch(
                        str(spec["name"]),
                        str(spec["path"]),
                        mode=mode,
                        activate=False,
                        allow_routed_always_on=allow_routed,
                        expected_model_shas=expected_shas,
                        approved_patch_sha256s=approved_shas,
                        require_approval=require_approval,
                    )
                )
            act_res = None
            if a.get("activate") is not None:
                act_res = cli.activate(
                    [str(x) for x in a["activate"]],
                    mode=mode,
                    allow_routed_always_on=allow_routed,
                )
            elif loaded:
                act_res = cli.activate(
                    [str(spec["name"]) for spec in (a.get("load") or [])],
                    mode=mode,
                    allow_routed_always_on=allow_routed,
                )
            return {
                "loaded": loaded,
                "activated": act_res,
                "status": cli.list_patches(),
            }

        if name == "wsi_build_evidence_packet":
            pairs = [(str(it["source"]), it.get("payload")) for it in (a.get("items") or [])]
            pkt, meta = build_untrusted_wsi_evidence_packet(
                pairs, budget_chars=int(a.get("budget_chars", 8192))
            )
            return {"packet_text": pkt, "meta": meta}

        if name == "wsi_handoff_registry_entry":
            manifest = inspect_artifact(a["path"])
            entry = build_handoff_external_registry_entry(manifest, source_uri=a.get("source_uri"))
            violations = validate_wsi_handoff_registry(entry)
            return {"registry_entry": entry, "valid": len(violations) == 0, "violations": violations}

        if name == "wsi_to_corpus_records":
            manifest = inspect_artifact(a["path"])
            return artifact_to_pockettl0n_evidence(
                manifest,
                repo=str(a.get("repo") or "weight-space-index"),
                commit_sha=str(a.get("commit_sha") or "external"),
                revision=str(a.get("revision") or "wsi-v1"),
                source_path=a.get("source_path"),
            )

        # ---- Theta + multi-embedding interop tools ----
        if name == "theta_list_embedders":
            cat = self.embedders.list_catalog()
            cat["loaded_alignment_bridges"] = [
                br.summary() for _, br in sorted(self._bridges_by_id.items())
            ]
            cat["theta_latent_index"] = {
                "path": str(self.theta_latent_index_path) if self.theta_latent_index_path else None,
                "theta_model_id": self.theta_latent_index.theta_model_id,
                "n_entries": len(self.theta_latent_index.entries()),
            }
            return cat

        if name == "theta_fit_alignment_bridge":
            src_name = str(a["source_embedder"])
            tgt_name = str(a.get("target_embedder") or "qwen3-embed-8b")
            target_dim = int(a.get("target_dim", THETA_SIGNAL_DIM))
            src_vecs = a.get("source_vectors")
            tgt_vecs = a.get("target_vectors")
            eval_src = a.get("eval_source_vectors")
            eval_tgt = a.get("eval_target_vectors")
            anchor_ids = a.get("anchor_ids")

            if src_vecs is None or tgt_vecs is None:
                anchors = a.get("anchor_inputs")
                if not anchors:
                    raise ValueError(
                        "Provide either (source_vectors + target_vectors) or anchor_inputs with registered source/target embedders"
                    )
                src_backend = self.embedders.get(src_name)
                tgt_backend = self.embedders.get(tgt_name)
                src_vecs = src_backend.embed(anchors, normalize=True)
                tgt_vecs = tgt_backend.embed(anchors, normalize=True)
                if anchor_ids is None:
                    anchor_ids = [json.dumps(x, sort_keys=True) if isinstance(x, dict) else str(x) for x in anchors]
                if a.get("eval_anchor_inputs"):
                    eval_anchors = a["eval_anchor_inputs"]
                    eval_src = src_backend.embed(eval_anchors, normalize=True)
                    eval_tgt = tgt_backend.embed(eval_anchors, normalize=True)

            bridge = EmbeddingAlignmentBridge.fit(
                source_embedder=src_name,
                source_vectors=src_vecs,
                target_vectors=tgt_vecs,
                anchor_ids=anchor_ids,
                bridge_id=a.get("bridge_id"),
                target_embedder=tgt_name,
                target_dim=target_dim,
                method=str(a.get("method") or "centered_ridge"),
                alpha=float(a.get("alpha", 0.1)),
                eval_source_vectors=eval_src,
                eval_target_vectors=eval_tgt,
                min_recommended_cosine=float(a.get("min_recommended_cosine", DEFAULT_MIN_DESCRIPTION_COSINE)),
            )
            saved_path = None
            if a.get("save_path"):
                saved_path = str(bridge.save(a["save_path"]))
            registered = bool(a.get("register", True))
            if registered:
                self.register_alignment_bridge(bridge)
            return {
                "summary": bridge.summary(),
                "saved_path": saved_path,
                "registered": registered,
            }

        if name == "theta_embed_and_align":
            emb_name = str(a["embedder"])
            inputs = list(a["inputs"])
            channel = str(a.get("channel") or "description")
            role = str(a.get("role") or ("lape" if channel == "lape" else "query"))
            prefix = a["prefix"] if "prefix" in a else self.embedders.format_prefix(emb_name, role=role)
            target_dim = int(a.get("target_dim", THETA_SIGNAL_DIM))
            backend = self.embedders.get(emb_name)
            raw_vecs = backend.embed(inputs, prefix=prefix or None, normalize=True)
            bridge = self._resolve_bridge(
                source_embedder=emb_name,
                bridge_id=a.get("bridge_id"),
                bridge_path=a.get("bridge_path"),
            )
            aligned_vecs: list[list[float]] = []
            receipts: list[dict[str, Any]] = []
            vec_shas: list[str] = []
            for rv in raw_vecs:
                av, rc = project_to_theta_space(
                    rv,
                    embedder_id=emb_name,
                    channel=channel,
                    target_dim=target_dim,
                    bridge=bridge,
                    min_eval_cosine=a.get("min_eval_cosine"),
                    expected_bridge_sha256=a.get("expected_bridge_sha256"),
                    allow_null_description_fallback=bool(a.get("allow_null_description_fallback", False)),
                )
                aligned_vecs.append(av)
                receipts.append(rc)
                vec_shas.append(
                    sha256_bytes(json.dumps([round(x, 7) for x in av], separators=(",", ":")).encode("utf-8"))
                )
            out: dict[str, Any] = {
                "embedder": emb_name,
                "channel": channel,
                "count": len(aligned_vecs),
                "alignment_receipts": receipts,
                "vector_sha256s": vec_shas,
            }
            if bool(a.get("include_vectors", True)):
                out["vectors"] = aligned_vecs
            return out

        if name == "theta_build_lape_signals":
            lape_emb = a.get("lape_embedder")
            desc_emb = a.get("description_embedder") or lape_emb
            lape_bridge = self._resolve_bridge(
                source_embedder=lape_emb,
                bridge_id=a.get("lape_bridge_id"),
                bridge_path=a.get("lape_bridge_path"),
            )
            desc_bridge = self._resolve_bridge(
                source_embedder=desc_emb,
                bridge_id=a.get("description_bridge_id"),
                bridge_path=a.get("description_bridge_path"),
            )
            res = build_lape_signals(
                a["tensors"],
                registry=self.embedders,
                lape_embedder=lape_emb,
                lape_bridge=lape_bridge,
                explicit_lape=a.get("explicit_lape"),
                bundled_lape=a.get("bundled_lape"),
                description_input=a.get("description_input"),
                description_embedder=desc_emb,
                description_bridge=desc_bridge,
                min_lape_cosine=float(a.get("min_lape_cosine", DEFAULT_MIN_LAPE_COSINE)),
                min_description_cosine=float(a.get("min_description_cosine", DEFAULT_MIN_DESCRIPTION_COSINE)),
                allow_null_description_fallback=bool(a.get("allow_null_description_fallback", False)),
                target_dim=int(a.get("target_dim", THETA_SIGNAL_DIM)),
            )
            if not bool(a.get("include_vectors", True)):
                res = {k: v for k, v in res.items() if k not in ("lape_vectors", "description_vector")}
            return res

        if name == "theta_index_checkpoint_latent":
            idx, save_target = self._load_or_default_index(a.get("index_path"))
            pooled = a.get("pooled_latent")
            theta_backend = a.get("theta_backend")
            if pooled is None:
                tensors = a.get("tensors")
                if not tensors:
                    raise ValueError("Provide either pooled_latent or tensors (for structural_sketch CI mode)")
                pooled = structural_sketch_latent(tensors, dim=int(a.get("latent_dim", idx.latent_dim)))
                theta_backend = theta_backend or "structural_sketch"
            else:
                theta_backend = theta_backend or "external_theta"

            aligned_desc = a.get("aligned_description")
            desc_bridge_sha = None
            desc_text = str(a.get("description_text") or "")
            desc_input = a.get("description_input") if "description_input" in a else (desc_text or None)
            desc_emb = a.get("description_embedder")
            desc_receipt = None
            if aligned_desc is None and desc_input is not None and desc_emb:
                d_backend = self.embedders.get(str(desc_emb))
                d_prefix = self.embedders.format_prefix(str(desc_emb), role="passage")
                raw_d = d_backend.embed([desc_input], prefix=d_prefix or None, normalize=True)[0]
                d_bridge = self._resolve_bridge(
                    source_embedder=str(desc_emb),
                    bridge_id=a.get("description_bridge_id"),
                    bridge_path=a.get("description_bridge_path"),
                )
                aligned_desc, desc_receipt = project_to_theta_space(
                    raw_d,
                    embedder_id=str(desc_emb),
                    channel="description",
                    bridge=d_bridge,
                    min_eval_cosine=a.get("min_description_cosine"),
                    allow_null_description_fallback=bool(a.get("allow_null_description_fallback", False)),
                )
                desc_bridge_sha = desc_receipt.get("bridge_sha256")
                if not desc_text:
                    desc_text = str(desc_input.get("text") if isinstance(desc_input, dict) else desc_input)

            entry = idx.upsert(
                {
                    "entry_id": str(a["entry_id"]),
                    "model_name": a.get("model_name") or str(a["entry_id"]),
                    "theta_model_id": a.get("theta_model_id") or idx.theta_model_id,
                    "theta_backend": theta_backend,
                    "checkpoint_sha256": a.get("checkpoint_sha256") or "",
                    "base_model_sha256": a.get("base_model_sha256") or "",
                    "latent_shape": a.get("latent_shape") or [1, 1, len(pooled)],
                    "pooled_latent": pooled,
                    "lape_source": a.get("lape_source") or "unknown",
                    "lape_embedder": a.get("lape_embedder"),
                    "lape_bridge_sha256": a.get("lape_bridge_sha256"),
                    "description_text": desc_text,
                    "description_embedder": desc_emb,
                    "description_bridge_sha256": desc_bridge_sha,
                    "aligned_description": aligned_desc,
                    "wsi_patch_path": a.get("wsi_patch_path"),
                    "wsi_patch_sha256": a.get("wsi_patch_sha256"),
                    "metadata": a.get("metadata") or {},
                }
            )
            saved_path = None
            if save_target is not None:
                saved_path = str(idx.save(save_target))
            compact = {k: v for k, v in entry.items() if k not in ("pooled_latent", "aligned_description")}
            return {
                "entry": compact,
                "description_alignment_receipt": desc_receipt,
                "n_entries": len(idx.entries()),
                "saved_path": saved_path,
                "weights_committed_to_git": False,
            }

        if name == "theta_search_latent_zoo":
            idx, _ = self._load_or_default_index(a.get("index_path"))
            q_desc = a.get("query_description_vec")
            q_receipt = None
            if q_desc is None and a.get("query_input") is not None:
                q_emb = str(a.get("query_embedder") or "")
                if not q_emb:
                    raise ValueError("query_input requires query_embedder")
                q_backend = self.embedders.get(q_emb)
                q_prefix = self.embedders.format_prefix(q_emb, role="query")
                raw_q = q_backend.embed([a["query_input"]], prefix=q_prefix or None, normalize=True)[0]
                q_bridge = self._resolve_bridge(
                    source_embedder=q_emb,
                    bridge_id=a.get("query_bridge_id"),
                    bridge_path=a.get("query_bridge_path"),
                )
                q_desc, q_receipt = project_to_theta_space(
                    raw_q,
                    embedder_id=q_emb,
                    channel="description",
                    bridge=q_bridge,
                    min_eval_cosine=a.get("min_eval_cosine"),
                    allow_null_description_fallback=False,
                )
            matches = idx.search(
                query_latent=a.get("query_latent"),
                query_description_vec=q_desc,
                latent_weight=float(a.get("latent_weight", 0.5)),
                theta_model_id=a.get("theta_model_id"),
                base_model_sha256=a.get("base_model_sha256"),
                top_k=int(a.get("top_k", 5)),
            )
            out_s: dict[str, Any] = {
                "matched_count": len(matches),
                "matches": matches,
                "query_alignment_receipt": q_receipt,
            }
            if bool(a.get("include_evidence_packet", True)):
                pkt, meta = build_untrusted_wsi_evidence_packet(
                    [("theta:latent_zoo_search", {"matches": matches, "query_alignment_receipt": q_receipt})],
                    budget_chars=int(a.get("budget_chars", 4096)),
                )
                out_s["evidence_packet"] = pkt
                out_s["evidence_meta"] = meta
            return out_s

        if name == "theta_wsi_audit_bridge":
            theta_entry = a.get("theta_entry")
            if theta_entry is None and a.get("entry_id"):
                idx, _ = self._load_or_default_index(a.get("index_path"))
                theta_entry = idx.get(str(a["entry_id"]))
            wsi_call = (
                (lambda tname, targs: self._wsi_mcp.call_tool(tname, targs))
                if (self._wsi_mcp is not None and "wsi_audit_moipatch" in self._wsi_tool_names)
                else None
            )
            return audit_theta_candidate_with_wsi(
                theta_entry=theta_entry,
                patch_path=a.get("patch_path"),
                alignment_bridge_path=a.get("alignment_bridge_path"),
                expected_model_shas=a.get("expected_model_shas"),
                approved_patch_sha256s=a.get("approved_patch_sha256s"),
                require_approval=bool(a.get("require_approval", True)),
                eval_metrics=a.get("eval_metrics"),
                wsi_mcp_call=wsi_call,
                wsi_model_dir=a.get("wsi_model_dir"),
                budget_chars=int(a.get("budget_chars", 8192)),
                repo=str(a.get("repo") or "MCPApps"),
                commit_sha=str(a.get("commit_sha") or "external"),
                revision=str(a.get("revision") or "theta-wsi-v1"),
            )

        if name in self._wsi_tool_names and self._wsi_mcp is not None:
            res = self._wsi_mcp.call_tool(name, a)
            return res if isinstance(res, dict) else {"result": res}

        if name in self._ptl_tool_names and self._ptl_mcp is not None:
            res = self._ptl_mcp.call_tool(name, a)
            return res if isinstance(res, dict) else {"result": res}

        raise ValueError(f"Unknown PocketTl0n-WSI bridge tool: {name!r}")

    def handle_rpc_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        msg_id = msg.get("id")

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "pockettl0n-wsi-bridge", "version": SERVER_VERSION},
                },
            }
        if method == "notifications/initialized":
            return None
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": self.list_tools()},
            }
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                output = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "structuredContent": output,
                        "content": [{"type": "text", "text": json.dumps(output, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:  # noqa: BLE001
                err_obj = {"error": str(exc), "tool": tool_name}
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "structuredContent": err_obj,
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }
        if msg_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return None

    def run_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_rpc_message(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pockettl0n_wsi.bridge",
        description="PocketTl0n <-> Weight-Space Index (WSI) <-> Theta MCP 2025-06-18 stdio bridge.",
    )
    ap.add_argument("--wsi-hotswap-url", default=None, help="Default WSI hot-swap server URL (wsi/serve.py)")
    ap.add_argument("--wsi-cdn-url", default=None, help="Default WSI CDN URL (wsi/cdn.py)")
    ap.add_argument("--wsi-cdn-mode", choices=["api", "static"], default="api")
    ap.add_argument("--wsi-cdn-cache-dir", default=None)
    ap.add_argument("--allow-remote-endpoint", action="store_true")
    ap.add_argument("--wsi-mcp", action="store_true", help="Federate all 22 wsi_* tools via `python -m wsi mcp`")
    ap.add_argument("--wsi-python", default=sys.executable)
    ap.add_argument("--wsi-cwd", default=None, help="Path to weight-space-index checkout (added to PYTHONPATH)")
    ap.add_argument("--pockettl0n-db", default=None, help="Optional PocketTl0n corpus SQLite DB to federate")
    ap.add_argument("--pockettl0n-cwd", default=None, help="Path to HybridTRMLDT checkout for MCP.PocketTl0n.server")
    ap.add_argument("--pockettl0n-session-db", default=None)
    ap.add_argument(
        "--embedder",
        action="append",
        default=[],
        help="Register an embedder as NAME=http://127.0.0.1:PORT/v1 or NAME=hash[:DIM[:SEED]] (repeatable)",
    )
    ap.add_argument(
        "--alignment-bridge",
        action="append",
        default=[],
        help="Preload a verified theta-embedding-bridge/1 JSON file (repeatable)",
    )
    ap.add_argument(
        "--theta-latent-index",
        default=None,
        help="Default theta-latent-index/1 JSON file for latent zoo indexing/search",
    )
    args = ap.parse_args(argv)

    registry = EmbedderRegistry(register_default_hash=True, allow_remote=args.allow_remote_endpoint)
    for spec_str in args.embedder:
        if "=" not in spec_str:
            raise SystemExit(f"Invalid --embedder {spec_str!r}: expected NAME=URL_OR_HASH")
        name, target = spec_str.split("=", 1)
        registry.register_from_spec(name, target)

    bridges = [EmbeddingAlignmentBridge.load(p, verify_integrity=True) for p in args.alignment_bridge]

    wsi_cli = (
        WsiMcpClient(python_exe=args.wsi_python, wsi_cwd=args.wsi_cwd, client_name="pockettl0n-wsi-bridge")
        if args.wsi_mcp
        else None
    )
    ptl_cli = None
    if args.pockettl0n_db:
        ptl_cmd = [sys.executable, "-m", "MCP.PocketTl0n.server", args.pockettl0n_db]
        if args.pockettl0n_session_db:
            ptl_cmd.extend(["--session-db", args.pockettl0n_session_db])
        ptl_cli = WsiMcpClient(cmd=ptl_cmd, wsi_cwd=args.pockettl0n_cwd, client_name="pockettl0n-wsi-bridge")

    with PocketTl0nWsiBridge(
        hotswap_url=args.wsi_hotswap_url,
        cdn_url=args.wsi_cdn_url,
        cdn_mode=args.wsi_cdn_mode,
        cdn_cache_dir=args.wsi_cdn_cache_dir,
        allow_remote=args.allow_remote_endpoint,
        wsi_mcp_client=wsi_cli,
        pockettl0n_mcp_client=ptl_cli,
        embedder_registry=registry,
        alignment_bridges=bridges,
        theta_latent_index_path=args.theta_latent_index,
    ) as bridge:
        bridge.run_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
