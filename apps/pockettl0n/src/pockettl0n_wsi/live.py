"""Optional live `weight-space-index` (`wsi`) library hooks for PocketTl0n.

Uses `wsi` directly in-process when installed (or pointed to via `wsi_repo_path`) without
making `torch` or `weight-space-index` a hard import-time dependency of `pockettl0n_wsi`.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

from .artifacts import (
    artifact_to_pockettl0n_evidence,
    build_handoff_external_registry_entry,
    inspect_artifact,
    validate_wsi_handoff_registry,
)


def _ensure_wsi_importable(wsi_repo_path: str | Path | None = None):
    if wsi_repo_path is not None:
        p = str(Path(wsi_repo_path).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("wsi")


def wsi_available(wsi_repo_path: str | Path | None = None) -> bool:
    if wsi_repo_path is not None:
        p = Path(wsi_repo_path).resolve()
        if (p / "wsi" / "__init__.py").is_file():
            return True
    return importlib.util.find_spec("wsi") is not None


def build_catalog_with_provenance(
    out_dir: str | Path,
    *,
    memory_banks: list[Any] | None = None,
    moipatches: list[tuple[str | Path, list[str] | None]] | None = None,
    shard_dtype: str = "bf16",
    repo: str = "weight-space-index",
    commit_sha: str = "external",
    wsi_repo_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a WSI CDN catalog (`moi_index.json` + `/blobs/`) plus a PocketTl0n provenance receipt."""
    wsi = _ensure_wsi_importable(wsi_repo_path)
    out_root = Path(out_dir)
    cat = wsi.build_cdn_catalog(
        out_root,
        memory_banks=memory_banks,
        moipatches=moipatches,
        shard_dtype=shard_dtype,
    )
    index_path = out_root / "moi_index.json"
    idx_manifest = inspect_artifact(index_path)
    idx_registry = build_handoff_external_registry_entry(idx_manifest)
    violations = validate_wsi_handoff_registry(idx_registry)
    if violations:
        raise ValueError(f"Generated CDN index registry failed validation: {violations}")

    corpus_bundle = artifact_to_pockettl0n_evidence(
        idx_manifest, repo=repo, commit_sha=commit_sha, revision=f"cdn-{idx_manifest['file_sha256'][:12]}"
    )
    provenance = {
        "schema_version": "pockettl0n-wsi-cdn-provenance/1",
        "index_manifest": idx_manifest,
        "registry_entry": idx_registry,
        "pockettl0n_corpus_records": corpus_bundle["records"],
        "pockettl0n_corpus_claims": corpus_bundle["claims"],
        "weights_committed_to_git": False,
    }
    prov_path = out_root / "pockettl0n_wsi_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "catalog": cat,
        "index_path": str(index_path),
        "provenance_path": str(prov_path),
        "provenance": provenance,
    }


@contextmanager
def stream_wsi_for_turn(
    stream_client: Any,
    prompt: str,
    model: Any,
    *,
    model_sha256: str | set[str] | list[str] | tuple[str, ...] | None = None,
    kind: str | None = None,
    top_k: int = 4,
    gated: bool = True,
    verify_sha256: bool = True,
    verify_model_fingerprint: bool = True,
) -> Iterator[dict[str, Any]]:
    """Wrap `wsi.cdn.WeightStreamClient.stream_for(...)` and yield a PocketTl0n receipt dict."""
    with stream_client.stream_for(
        prompt,
        model,
        model_sha256=model_sha256,
        kind=kind,
        top_k=top_k,
        gated=gated,
        verify_sha256=verify_sha256,
        verify_model_fingerprint=verify_model_fingerprint,
    ) as stats:
        yield {
            "source": "wsi.cdn.WeightStreamClient",
            "mode": getattr(stream_client, "mode", "api"),
            "stats": asdict(stats),
            "weights_committed_to_git": False,
        }


def call_wsi_mcp_inprocess(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    wsi_repo_path: str | Path | None = None,
) -> dict[str, Any]:
    """Invoke a WSI MCP tool directly via `wsi.mcp_server.handle_rpc_message` in-process."""
    _ensure_wsi_importable(wsi_repo_path)
    mcp = importlib.import_module("wsi.mcp_server")
    resp = mcp.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    )
    if resp is None:
        raise RuntimeError(f"Empty RPC response from wsi.mcp_server for {tool_name}")
    res = resp.get("result") or {}
    txt = (res.get("content") or [{}])[0].get("text", "")
    if res.get("isError"):
        raise RuntimeError(f"WSI MCP tool {tool_name!r} failed: {txt}")
    return json.loads(txt)
