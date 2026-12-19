"""CPU-only end-to-end smoke test for `pockettl0n-gdk` <-> Weight-Space Index (`wsi`) interop.

Verifies the compiled Rust `pockettl0n-gdk` binary end-to-end across all four WSI interop lanes:
  1. Standalone offline `--wsi-inspect` on `.moipatch`, `.moimem`, and `moi_index.json` (zero model load).
  2. Live WSI Hot-Swap HTTP server (`wsi/serve.py` protocol) with `--wsi-patch`, `--wsi-mode auto`,
     WSI preflight estimation fallback, routed-patch `always_on` refusal guard, and automatic
     restoration of the server's prior active patch stack on exit.
  3. Live Zero-GPU WSI Streaming CDN (`api` mode AND `static` mode) with `--wsi-cdn-url`,
     `--wsi-model-sha`, `--wsi-cdn-auto-activate`, warm disk cache hit (0 bytes downloaded),
     and fail-closed SHA-256 tamper rejection.
  4. Live WSI MCP stdio server (`python -m wsi mcp` when available, or deterministic protocol server)
     via `--wsi-mcp`, `--wsi-tool`, `--wsi-audit-patches`, injecting `<untrusted_weight_space_evidence>`
     into the Goose GDK inference prompt.

Usage:
    python apps/pocket-goblin/pockettl0n_wsi_smoke.py apps/pocket-goblin/target/debug/pockettl0n-gdk[.exe]
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_safetensors(path: Path, metadata: dict[str, str], tensors: dict[str, Any], payload: bytes) -> Path:
    header = {"__metadata__": metadata, **tensors}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)
    return path


def _make_mock_wsi_artifacts(root: Path) -> dict[str, Any]:
    model_sha_l0 = "1" * 64
    model_sha_l1 = "2" * 64

    static_patch = _write_safetensors(
        root / "loop_fix.moipatch",
        {
            "moipatch": json.dumps(
                {
                    "format": "moipatch/1",
                    "edits": [
                        {
                            "module": "layers.15.mlp.down_proj",
                            "alpha": 6.0,
                            "has_idx": True,
                            "base_sha256": model_sha_l1,
                            "base_dtype": "bfloat16",
                            "shape": [1024, 3072],
                        }
                    ],
                    "router": None,
                    "gates": [],
                    "meta": {"name": "loop_fix", "description": "surgical loop fix", "base_model": "mock-qwen"},
                }
            )
        },
        {"edit.0.u": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]}},
        b"\x00" * 16,
    )

    routed_patch = _write_safetensors(
        root / "abliterated_sfw.moipatch",
        {
            "moipatch": json.dumps(
                {
                    "format": "moipatch/1",
                    "edits": [
                        {
                            "module": "layers.24.mlp.down_proj",
                            "alpha": 4.0,
                            "has_idx": True,
                            "base_sha256": model_sha_l1,
                            "base_dtype": "bfloat16",
                            "shape": [2048, 7680],
                        }
                    ],
                    "router": {"layer": 24, "readout": "last_token", "thr": 0.4, "has_veto": True, "veto_thr": 0.8},
                    "gates": [],
                    "meta": {"name": "abliterated_sfw", "description": "routed safety veto", "base_model": "mock-lfm3"},
                }
            )
        },
        {
            "edit.0.u": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]},
            "router.dir": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
            "router.veto_dir": {"dtype": "F32", "shape": [2], "data_offsets": [24, 32]},
        },
        b"\x00" * 32,
    )

    mem_shard = _write_safetensors(
        root / "alice_vorn.moimem",
        {
            "moimem": json.dumps(
                {
                    "format": "moimem/1",
                    "layer": 0,
                    "thr": 0.5,
                    "names": ["Alice Vorn"],
                    "meta": {
                        "base_model": "mock-lfm3",
                        "down_proj_sha256": model_sha_l0,
                        "down_proj_dtype": "bfloat16",
                    },
                }
            )
        },
        {
            "c": {"dtype": "BF16", "shape": [1, 4], "data_offsets": [0, 8]},
            "r": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [8, 12]},
            "ck": {"dtype": "F32", "shape": [1], "data_offsets": [12, 16]},
        },
        b"\x00" * 16,
    )

    # Build a WSI CDN directory (`moi_index.json` + `blobs/`)
    cdn_dir = root / "cdn"
    blobs_dir = cdn_dir / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    mem_bytes = mem_shard.read_bytes()
    patch_bytes = static_patch.read_bytes()
    (blobs_dir / "mem_alice.moimem").write_bytes(mem_bytes)
    (blobs_dir / "patch_loop_fix.moipatch").write_bytes(patch_bytes)

    index_doc = {
        "format": "wsi-moi-index/1",
        "n_entries": 2,
        "total_blob_bytes": len(mem_bytes) + len(patch_bytes),
        "entries": [
            {
                "id": "mem_alice",
                "kind": "memory",
                "name": "Alice Vorn",
                "keywords": ["alice vorn"],
                "blob_relpath": "mem_alice.moimem",
                "size_bytes": len(mem_bytes),
                "sha256": _sha256_bytes(mem_bytes),
                "layer": 0,
                "model_sha256": model_sha_l0,
                "base_model": "mock-lfm3",
                "meta": {},
            },
            {
                "id": "patch_loop_fix",
                "kind": "patch",
                "name": "cdn_loop_fix",
                "keywords": ["surgical loop fix"],
                "blob_relpath": "patch_loop_fix.moipatch",
                "size_bytes": len(patch_bytes),
                "sha256": _sha256_bytes(patch_bytes),
                "layer": None,
                "model_sha256": model_sha_l1,
                "base_model": "mock-qwen",
                "meta": {"n_edits": 1, "has_router": False},
            },
        ],
    }
    index_path = cdn_dir / "moi_index.json"
    index_path.write_text(json.dumps(index_doc, indent=2), encoding="utf-8")

    return {
        "model_sha_l0": model_sha_l0,
        "model_sha_l1": model_sha_l1,
        "static_patch": static_patch,
        "routed_patch": routed_patch,
        "mem_shard": mem_shard,
        "cdn_dir": cdn_dir,
        "index_path": index_path,
        "index_doc": index_doc,
    }


def _start_wsi_hotswap_mock():
    """HTTP server matching `wsi/serve.py` exactly (no /apply-template, full /v1/wsi/patches/*)."""
    state: dict[str, Any] = {
        "patches": {
            "baseline_guard": {
                "name": "baseline_guard",
                "patch_name": "baseline_guard",
                "mode": "auto",
                "active": True,
                "has_router": True,
                "has_veto": False,
                "edited_modules": ["layers.0.mlp.down_proj"],
            }
        },
        "active": ["baseline_guard"],
        "activate_history": [],
        "prompts_seen": [],
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                return self._send(200, {"status": "ok", "active_patches": list(state["active"])})
            if self.path == "/v1/wsi/patches":
                rows = []
                for nm, info in state["patches"].items():
                    r = dict(info)
                    r["active"] = nm in state["active"]
                    rows.append(r)
                return self._send(200, {"patches": rows, "active": list(state["active"])})
            return self._send(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            if self.path == "/v1/wsi/patches/load":
                nm = str(body["name"])
                entry = {
                    "name": nm,
                    "patch_name": nm,
                    "path": str(body["path"]),
                    "mode": str(body.get("mode", "auto")),
                    "active": bool(body.get("activate", False)),
                    "has_router": "sfw" in nm,
                    "has_veto": "sfw" in nm,
                    "edited_modules": ["layers.15.mlp.down_proj"],
                }
                state["patches"][nm] = entry
                if entry["active"] and nm not in state["active"]:
                    state["active"].append(nm)
                return self._send(200, {"patch": entry, "active": list(state["active"])})
            if self.path == "/v1/wsi/patches/activate":
                names = [str(x) for x in body.get("patches", [])]
                state["active"] = names
                state["activate_history"].append({"patches": names, "mode": body.get("mode")})
                return self._send(200, {"active": names, "patches": [state["patches"][n] for n in names if n in state["patches"]]})
            if self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                joined = "\n".join(str(m.get("content", "")) for m in msgs)
                state["prompts_seen"].append(joined)
                has_wsi_ev = "<untrusted_weight_space_evidence" in joined
                ans = f"WSI active={state['active']} has_wsi_evidence={has_wsi_ev}"
                return self._send(
                    200,
                    {
                        "id": "chatcmpl-wsi-1",
                        "object": "chat.completion",
                        "model": body.get("model", "auto"),
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 12, "total_tokens": 54},
                        "wsi": {"active_patches": list(state["active"]), "telemetry": {}},
                    },
                )
            return self._send(404, {"error": f"Unknown endpoint {self.path}"})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, srv.server_address[1], state


def _start_wsi_cdn_api_mock(cdn_dir: Path, index_doc: dict[str, Any]):
    blobs_dir = cdn_dir / "blobs"

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/v1/health":
                return self._send_json(200, {"status": "ok", "entries": len(index_doc["entries"])})
            if parsed.path == "/v1/resolve":
                qs = urllib.parse.parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0].lower()
                kind = (qs.get("kind") or [None])[0]
                msha = set((qs.get("model_sha") or [""])[0].split(",")) - {""}
                hits = []
                for e in index_doc["entries"]:
                    if kind and e["kind"] != kind:
                        continue
                    if msha and e["model_sha256"] not in msha:
                        continue
                    if any(kw in q for kw in e["keywords"]):
                        d = dict(e)
                        d["blob_url"] = f"/v1/blobs/{urllib.parse.quote(e['blob_relpath'])}"
                        hits.append(d)
                return self._send_json(200, {"query": q, "matches": hits})
            if parsed.path.startswith("/v1/blobs/"):
                rel = urllib.parse.unquote(parsed.path[len("/v1/blobs/") :]).lstrip("/")
                target = blobs_dir / rel
                if not target.is_file():
                    return self._send_json(404, {"error": "not found"})
                raw = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("X-WSI-SHA256", _sha256_bytes(raw))
                self.end_headers()
                self.wfile.write(raw)
                return
            return self._send_json(404, {"error": "not found"})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, srv.server_address[1]


def _write_mock_wsi_mcp_script(path: Path) -> Path:
    """Tiny stdio MCP server speaking exact `wsi/mcp_server.py` MCP 2024-11-05 JSON-in-text wire format."""
    code = r'''
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    m = msg.get("method")
    mid = msg.get("id")
    if m == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "weight-space-index", "version": "0.2.0"}}}
    elif m == "notifications/initialized":
        continue
    elif m == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "wsi_overview"}, {"name": "wsi_audit_moipatch"}]}}
    elif m == "tools/call":
        p = msg.get("params") or {}
        tn = p.get("name")
        ta = p.get("arguments") or {}
        if tn == "wsi_overview":
            out = {"model_dir": ta.get("model_dir"), "layers": 24, "hidden_size": 1024, "top_circuits": ["L15:loop"]}
        elif tn == "wsi_audit_moipatch":
            out = {"patch_path": ta.get("patch_path"), "fingerprint_ok": True, "restore_exact_ok": True, "n_edited_modules": 1}
        else:
            out = {"tool": tn, "echo": ta}
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps(out)}], "isError": False}}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown {m}"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''
    path.write_text(code.strip() + "\n", encoding="utf-8")
    return path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: pockettl0n_wsi_smoke.py PATH_TO_POCKETTL0N_GDK_BIN", file=sys.stderr)
        return 2
    binary = Path(sys.argv[1]).resolve()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        art = _make_mock_wsi_artifacts(root)
        mock_mcp_py = _write_mock_wsi_mcp_script(root / "mock_wsi_mcp.py")
        hs_srv, hs_port, hs_state = _start_wsi_hotswap_mock()
        cdn_srv, cdn_port = _start_wsi_cdn_api_mock(art["cdn_dir"], art["index_doc"])

        class _QuietStatic(http.server.SimpleHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

        static_srv = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(_QuietStatic, directory=str(art["cdn_dir"]))
        )
        st_th = threading.Thread(target=static_srv.serve_forever, daemon=True)
        st_th.start()
        static_port = static_srv.server_address[1]

        try:
            # 1. Standalone offline `--wsi-inspect` on `.moipatch`, `.moimem`, and `moi_index.json`
            r_insp = subprocess.run(
                [
                    str(binary),
                    "--wsi-inspect", str(art["routed_patch"]),
                    "--wsi-inspect", str(art["mem_shard"]),
                    "--wsi-inspect", str(art["index_path"]),
                ],
                capture_output=True, text=True, check=True, timeout=30,
            )
            insp_out = json.loads(r_insp.stdout)
            assert insp_out["mode"] == "wsi_inspect" and insp_out["count"] == 3
            assert [a["kind"] for a in insp_out["artifacts"]] == ["moipatch", "moimem", "cdn_index"]
            assert insp_out["artifacts"][0]["has_router"] is True
            assert insp_out["artifacts"][0]["has_veto"] is True
            assert insp_out["artifacts"][1]["names"] == ["Alice Vorn"]

            # 2. Routed patch `always_on` guard must fail closed without `--wsi-allow-routed-always-on`
            r_guard = subprocess.run(
                [
                    str(binary),
                    "--no-context",
                    "--task", "test routed guard",
                    "--base-url", f"http://127.0.0.1:{hs_port}/v1/",
                    "--wsi-patch", f"sfw={art['routed_patch']}",
                    "--wsi-mode", "always_on",
                ],
                capture_output=True, text=True, timeout=30,
            )
            assert r_guard.returncode != 0, "expected routed patch in always_on mode to be rejected"
            assert "always_on" in r_guard.stderr

            # 2b. --wsi-cdn-auto-activate WITHOUT --wsi-approved-patch must fail closed
            r_unapproved_cdn = subprocess.run(
                [
                    str(binary),
                    "--no-context",
                    "--task", "test unapproved cdn auto-activate",
                    "--base-url", f"http://127.0.0.1:{hs_port}/v1/",
                    "--wsi-cdn-url", f"http://127.0.0.1:{cdn_port}",
                    "--wsi-cdn-auto-activate",
                ],
                capture_output=True, text=True, timeout=30,
            )
            assert r_unapproved_cdn.returncode != 0, "expected unapproved --wsi-cdn-auto-activate to fail closed"
            assert "approved" in r_unapproved_cdn.stderr.lower()

            # 3. Full WSI interop turn: Hot-Swap + API CDN (explicitly approved SHAs) + WSI MCP + audit + restore-on-exit
            cache_dir = root / "cdn_cache"
            approved_routed_sha = _sha256_bytes(art["routed_patch"].read_bytes())
            approved_static_sha = _sha256_bytes(art["static_patch"].read_bytes())
            r_turn1 = subprocess.run(
                [
                    str(binary),
                    "--no-context",
                    "--task", "Check Alice Vorn and apply surgical loop fix",
                    "--base-url", f"http://127.0.0.1:{hs_port}/v1/",
                    "--model", "auto",
                    "--wsi-patch", f"sfw={art['routed_patch']}",
                    "--wsi-approved-patch", approved_routed_sha,
                    "--wsi-approved-patch", approved_static_sha,
                    "--wsi-mode", "auto",
                    "--wsi-cdn-url", f"http://127.0.0.1:{cdn_port}",
                    "--wsi-cdn-mode", "api",
                    "--wsi-cdn-cache-dir", str(cache_dir),
                    "--wsi-cdn-auto-activate",
                    "--wsi-model-sha", art["model_sha_l0"],
                    "--wsi-model-sha", art["model_sha_l1"],
                    "--wsi-mcp-cmd", sys.executable,
                    "--wsi-mcp-arg", str(mock_mcp_py),
                    "--wsi-model-dir", str(root / "mock_ckpt"),
                    "--wsi-tool", "wsi_overview={}",
                    "--wsi-audit-patches",
                ],
                capture_output=True, text=True, check=True, timeout=60,
            )
            out1 = json.loads(r_turn1.stdout)
            assert out1["preflight_method"] == "wsi-hotswap-estimate"
            assert "has_wsi_evidence=True" in out1["answer"]
            wsi_block = out1["wsi"]
            assert wsi_block["cdn"]["matched_count"] == 2
            assert wsi_block["cdn"]["cache_misses"] == 2 and wsi_block["cdn"]["bytes_downloaded"] > 0
            assert len(wsi_block["patch_audits"]) == 2
            assert len(wsi_block["mcp_tools"]) == 1 and wsi_block["mcp_tools"][0]["tool"] == "wsi_overview"
            assert set(wsi_block["hotswap"]["active_during_turn"]) == {"cdn_loop_fix", "sfw"}
            assert wsi_block["hotswap"]["restore_on_exit"]["restored"] is True
            # Server's original active stack must be restored!
            assert hs_state["active"] == ["baseline_guard"]

            # 4. Static CDN mode + warm cache hit (0 bytes downloaded)
            r_turn2 = subprocess.run(
                [
                    str(binary),
                    "--no-context",
                    "--task", "Where does Alice Vorn live?",
                    "--base-url", f"http://127.0.0.1:{hs_port}/v1/",
                    "--model", "auto",
                    "--wsi-cdn-url", f"http://127.0.0.1:{static_port}",
                    "--wsi-cdn-mode", "static",
                    "--wsi-cdn-kind", "memory",
                    "--wsi-cdn-cache-dir", str(cache_dir),
                    "--wsi-model-sha", art["model_sha_l0"],
                ],
                capture_output=True, text=True, check=True, timeout=60,
            )
            out2 = json.loads(r_turn2.stdout)
            assert out2["wsi"]["cdn"]["mode"] == "static"
            assert out2["wsi"]["cdn"]["matched_count"] == 1
            assert out2["wsi"]["cdn"]["cache_hits"] == 1
            assert out2["wsi"]["cdn"]["bytes_downloaded"] == 0

            # 5. Tampered blob on static CDN fails SHA-256 verification on cold cache
            (art["cdn_dir"] / "blobs" / "mem_alice.moimem").write_bytes(b"tampered-blob")
            r_tamper = subprocess.run(
                [
                    str(binary),
                    "--no-context",
                    "--task", "Where does Alice Vorn live?",
                    "--base-url", f"http://127.0.0.1:{hs_port}/v1/",
                    "--wsi-cdn-url", f"http://127.0.0.1:{static_port}",
                    "--wsi-cdn-mode", "static",
                    "--wsi-cdn-kind", "memory",
                    "--wsi-cdn-cache-dir", str(root / "fresh_cache"),
                ],
                capture_output=True, text=True, timeout=30,
            )
            assert r_tamper.returncode != 0, "expected tampered CDN blob to fail SHA-256 check"
            assert "SHA-256 mismatch" in r_tamper.stderr

            print(
                json.dumps(
                    {
                        "status": "ok",
                        "inspect_kinds": [a["kind"] for a in insp_out["artifacts"]],
                        "routed_always_on_guard_blocked": True,
                        "turn1_cdn_matched": wsi_block["cdn"]["matched_count"],
                        "turn1_patch_audits": len(wsi_block["patch_audits"]),
                        "turn1_hotswap_restored": hs_state["active"] == ["baseline_guard"],
                        "turn2_static_cdn_warm_cache_bytes": out2["wsi"]["cdn"]["bytes_downloaded"],
                        "tampered_blob_rejected": True,
                    }
                )
            )
        finally:
            hs_srv.shutdown()
            cdn_srv.shutdown()
            static_srv.shutdown()
            st_th.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
