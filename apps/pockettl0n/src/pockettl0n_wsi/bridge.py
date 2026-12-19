"""Federated PocketTl0n <-> Weight-Space Index (WSI) MCP 2025-06-18 stdio bridge.

Exposes 7 zero-GPU PocketTl0n-WSI interop tools directly over JSON-RPC 2.0 stdio
(returning both MCP 2025-06-18 `structuredContent` and MCP 2024-11-05 JSON text blocks):
  1. `wsi_inspect_artifact`       — pure-Python `.moipatch`/`.moimem`/`moi_index.json` inspection + SHA-256
  2. `wsi_cdn_resolve`            — resolve & SHA-256-verify `.moimem`/`.moipatch` blobs from a WSI CDN
  3. `wsi_hotswap_status`         — query active/loaded patches on a WSI hot-swap server (`wsi/serve.py`)
  4. `wsi_hotswap_apply`          — SHA-256 verify + load/activate patches with routed-always_on guard
  5. `wsi_build_evidence_packet`  — wrap WSI outputs in `<untrusted_weight_space_evidence>` with SHA-256 digests
  6. `wsi_handoff_registry_entry` — build & validate a DataCorpusHandoff v1 external registry card
  7. `wsi_to_corpus_records`      — convert WSI artifact provenance into PocketTl0n corpus records + claims

Optionally federates:
  - All 22 `wsi_*` tools from `python -m wsi mcp` (`--wsi-mcp` / `--wsi-cwd`)
  - All PocketTl0n corpus tools from `MCP.PocketTl0n.server` (`--pockettl0n-db` / `--pockettl0n-cwd`)

Run:
    python -m pockettl0n_wsi.bridge [--wsi-hotswap-url URL] [--wsi-cdn-url URL]
                                    [--wsi-cdn-mode api|static] [--wsi-mcp]
                                    [--wsi-cwd PATH] [--pockettl0n-db CORPUS.db]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .artifacts import (
    artifact_to_pockettl0n_evidence,
    build_handoff_external_registry_entry,
    build_untrusted_wsi_evidence_packet,
    inspect_artifact,
    validate_wsi_handoff_registry,
    verify_artifact_model_shas,
)
from .clients import WsiCdnClient, WsiHotswapClient, WsiMcpClient

PROTOCOL_VERSION = "2025-06-18"
SERVER_VERSION = "0.1.0-wsi-interop"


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


BRIDGE_TOOLS: list[dict[str, Any]] = [
    _tool_def(
        "wsi_inspect_artifact",
        "Inspect a WSI .moipatch, .moimem, moi_index.json, or wsi_baked_patches.json file without PyTorch or model weights, returning SHA-256 fingerprints and structural metadata.",
        {
            "path": {"type": "string", "description": "Path to .moipatch, .moimem, moi_index.json, or wsi_baked_patches.json"},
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
        "Wrap WSI tool outputs or manifests into a token/char-bounded <untrusted_weight_space_evidence> packet with deterministic SHA-256 digests for PocketTl0n.",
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
        "Build and validate a DataCorpusHandoff v1 external checkpoint/patch registry card for a WSI artifact (weights_committed_to_git=false).",
        {
            "path": {"type": "string"},
            "source_uri": {"type": "string"},
        },
        ["path"],
        read_only=True,
    ),
    _tool_def(
        "wsi_to_corpus_records",
        "Convert a WSI artifact manifest into PocketTl0n corpus evidence records and typed claims ready for MCP.PocketTl0n.store.build_research_db.",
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

_BRIDGE_TOOL_NAMES = frozenset(t["name"] for t in BRIDGE_TOOLS)


class PocketTl0nWsiBridge:
    """In-process and stdio JSON-RPC 2.0 bridge uniting PocketTl0n and Weight-Space Index."""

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
        description="PocketTl0n <-> Weight-Space Index (WSI) MCP 2025-06-18 stdio bridge.",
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
    args = ap.parse_args(argv)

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
    ) as bridge:
        bridge.run_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
