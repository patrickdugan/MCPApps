"""Pure-stdlib runtime clients for Weight-Space Index (`wsi`) services:

  1. `WsiHotswapClient` — `wsi/serve.py` OpenAI-compatible + `/v1/wsi/patches/*` live hot-swap server.
  2. `WsiCdnClient` — `wsi/cdn.py` Zero-GPU Weight & Memory Streaming CDN (`api` and `static` modes)
     with strict SHA-256 verification and content-addressed LRU/disk caching.
  3. `WsiMcpClient` — `python -m wsi mcp` stdio JSON-RPC 2.0 client supporting all 22 `wsi_*` tools.

All network clients enforce PocketTl0n's local-first loopback privacy guard unless
`allow_remote=True` is explicitly passed.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .artifacts import (
    inspect_artifact,
    sha256_bytes,
    sha256_file,
    verify_artifact_approved,
    verify_artifact_model_shas,
)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_endpoint(url: str) -> bool:
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS


def ensure_allowed_endpoint(url: str, *, allow_remote: bool = False, label: str = "endpoint") -> None:
    if not allow_remote and not is_loopback_endpoint(url):
        raise ValueError(
            f"local-first privacy guard blocked external {label} {url!r}; "
            "pass allow_remote=True only with explicit authorization"
        )


def _normalize_base_url(base_url: str, *, strip_v1: bool) -> str:
    url = base_url.strip().rstrip("/")
    if strip_v1 and url.endswith("/v1"):
        url = url[:-3]
    return url


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            body = {"error": raw}
        return int(err.code), body


class WsiHotswapClient:
    """Client for `wsi/serve.py` (`python -m wsi moipatch serve`)."""

    def __init__(
        self,
        base_url: str,
        *,
        allow_remote: bool = False,
        timeout_s: float = 30.0,
    ) -> None:
        ensure_allowed_endpoint(base_url, allow_remote=allow_remote, label="wsi_hotswap_url")
        self.base_url = _normalize_base_url(base_url, strip_v1=True)
        self.timeout_s = float(timeout_s)

    def health(self) -> dict[str, Any]:
        status, body = _http_json("GET", f"{self.base_url}/health", timeout_s=self.timeout_s)
        if status != 200:
            raise RuntimeError(f"WSI /health failed (HTTP {status}): {body}")
        return body

    def list_models(self) -> dict[str, Any]:
        status, body = _http_json("GET", f"{self.base_url}/v1/models", timeout_s=self.timeout_s)
        if status != 200:
            raise RuntimeError(f"WSI /v1/models failed (HTTP {status}): {body}")
        return body

    def list_patches(self) -> dict[str, Any]:
        status, body = _http_json("GET", f"{self.base_url}/v1/wsi/patches", timeout_s=self.timeout_s)
        if status != 200:
            raise RuntimeError(f"WSI /v1/wsi/patches failed (HTTP {status}): {body}")
        return body

    def load_patch(
        self,
        name: str,
        path: str | Path,
        *,
        mode: str = "auto",
        activate: bool = False,
        allow_routed_always_on: bool = False,
        expected_model_shas: list[str] | set[str] | str | None = None,
        approved_patch_sha256s: list[str] | set[str] | str | None = None,
        require_approval: bool = False,
    ) -> dict[str, Any]:
        if mode not in ("auto", "always_on", "off"):
            raise ValueError(f"Unsupported WSI mode {mode!r}; expected 'auto', 'always_on', or 'off'")
        p = Path(path)
        manifest = inspect_artifact(p)
        if manifest.get("kind") != "moipatch":
            raise ValueError(f"Expected .moipatch file, got kind={manifest.get('kind')!r} at {p}")
        verify_artifact_model_shas(manifest, expected_model_shas)
        verify_artifact_approved(manifest, approved_patch_sha256s, require_approval=require_approval)
        if manifest.get("has_router") and mode == "always_on" and not allow_routed_always_on:
            raise ValueError(
                f"Refusing to force routed .moipatch {name!r} into mode='always_on' "
                "without allow_routed_always_on=True"
            )
        status, body = _http_json(
            "POST",
            f"{self.base_url}/v1/wsi/patches/load",
            {"name": name, "path": str(p), "mode": mode, "activate": bool(activate)},
            timeout_s=self.timeout_s,
        )
        if status != 200:
            raise RuntimeError(f"WSI load_patch({name!r}) failed (HTTP {status}): {body}")
        return {"response": body, "manifest": manifest}

    def activate(
        self,
        patches: list[str],
        *,
        mode: str | None = None,
        allow_routed_always_on: bool = False,
    ) -> dict[str, Any]:
        if mode is not None and mode not in ("auto", "always_on", "off"):
            raise ValueError(f"Unsupported WSI mode {mode!r}")
        if mode == "always_on" and not allow_routed_always_on and patches:
            current = self.list_patches()
            by_name = {p["name"]: p for p in (current.get("patches") or [])}
            for nm in patches:
                if by_name.get(nm, {}).get("has_router"):
                    raise ValueError(
                        f"Refusing to activate routed patch {nm!r} in mode='always_on' "
                        "without allow_routed_always_on=True"
                    )
        payload: dict[str, Any] = {"patches": list(patches)}
        if mode is not None:
            payload["mode"] = mode
        status, body = _http_json(
            "POST",
            f"{self.base_url}/v1/wsi/patches/activate",
            payload,
            timeout_s=self.timeout_s,
        )
        if status != 200:
            raise RuntimeError(f"WSI activate({patches!r}) failed (HTTP {status}): {body}")
        return body

    def unload_patch(self, name: str) -> dict[str, Any]:
        status, body = _http_json(
            "POST",
            f"{self.base_url}/v1/wsi/patches/unload",
            {"name": name},
            timeout_s=self.timeout_s,
        )
        if status != 200:
            raise RuntimeError(f"WSI unload_patch({name!r}) failed (HTTP {status}): {body}")
        return body

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "auto",
        patches: list[str] | None = None,
        mode: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if patches is not None:
            payload["patches"] = list(patches)
        if mode is not None:
            payload["mode"] = mode
        status, body = _http_json(
            "POST",
            f"{self.base_url}/v1/chat/completions",
            payload,
            timeout_s=self.timeout_s,
        )
        if status != 200:
            raise RuntimeError(f"WSI /v1/chat/completions failed (HTTP {status}): {body}")
        return body

    @contextmanager
    def activated(
        self,
        patches: list[str],
        *,
        mode: str | None = None,
        allow_routed_always_on: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Temporarily activate `patches` for a PocketTl0n turn and restore the previous stack on exit."""
        before = self.list_patches()
        prev_active = list(before.get("active") or [])
        activated_res = self.activate(
            patches, mode=mode, allow_routed_always_on=allow_routed_always_on
        )
        try:
            yield activated_res
        finally:
            self.activate(prev_active)


def _resolve_static_entries(
    entries: list[dict[str, Any]],
    query: str,
    *,
    model_sha256: str | set[str] | list[str] | tuple[str, ...] | None = None,
    kind: str | None = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    q_norm = re.sub(r"\s+", " ", (query or "").strip().lower())
    if not q_norm:
        return []
    if model_sha256 is None:
        want_shas: set[str] = set()
    elif isinstance(model_sha256, str):
        want_shas = {s.strip() for s in model_sha256.split(",") if s.strip()}
    else:
        want_shas = {str(s).strip() for s in model_sha256 if str(s).strip()}

    eff_kind = None if kind in (None, "", "all") else kind
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, entry in enumerate(entries):
        ekind = str(entry.get("kind") or "")
        if eff_kind and ekind != eff_kind:
            continue
        emsha = str(entry.get("model_sha256") or "")
        if want_shas and emsha and emsha not in want_shas:
            continue

        phrases = [str(p).strip().lower() for p in (entry.get("keywords") or []) if str(p).strip()]
        if not phrases:
            nm = str(entry.get("name") or "").strip().lower()
            if nm:
                phrases = [nm]

        best = 0.0
        if ekind == "memory":
            for ph in phrases:
                if re.search(rf"(?<!\w){re.escape(ph)}(?!\w)", q_norm):
                    best = max(best, 100.0 + len(ph))
        else:
            for ph in phrases:
                if " " in ph and ph in q_norm:
                    best = max(best, 80.0 + len(ph))
                elif re.search(rf"(?<!\w){re.escape(ph)}(?!\w)", q_norm):
                    best = max(best, 40.0 + len(ph))

        if best > 0.0:
            scored.append((best, -idx, entry))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [dict(item[2]) for item in scored[: max(1, int(top_k))]]


class WsiCdnClient:
    """Zero-GPU Weight & Memory Streaming CDN client (`api` and `static` modes, SHA-256 verified)."""

    def __init__(
        self,
        base_url: str,
        *,
        mode: str = "api",
        index_filename: str = "moi_index.json",
        allow_remote: bool = False,
        cache_dir: str | Path | None = None,
        max_cache_entries: int = 64,
        timeout_s: float = 15.0,
    ) -> None:
        if mode not in ("api", "static"):
            raise ValueError(f"Unsupported CDN mode {mode!r}; expected 'api' or 'static'")
        ensure_allowed_endpoint(base_url, allow_remote=allow_remote, label="wsi_cdn_url")
        self.base_url = _normalize_base_url(base_url, strip_v1=(mode == "api"))
        self.mode = mode
        self.index_filename = index_filename.lstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_cache_entries = max(1, int(max_cache_entries))
        self.timeout_s = float(timeout_s)
        self._mem_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._static_index: list[dict[str, Any]] | None = None

    def clear_cache(self) -> None:
        self._mem_cache.clear()

    def health(self) -> dict[str, Any]:
        if self.mode != "api":
            entries = self.refresh_index()
            return {"status": "ok", "mode": "static", "entries": len(entries)}
        status, body = _http_json("GET", f"{self.base_url}/v1/health", timeout_s=self.timeout_s)
        if status != 200:
            raise RuntimeError(f"WSI CDN /v1/health failed (HTTP {status}): {body}")
        return body

    def refresh_index(self) -> list[dict[str, Any]]:
        status, body = _http_json(
            "GET", f"{self.base_url}/{self.index_filename}", timeout_s=self.timeout_s
        )
        if status != 200:
            raise RuntimeError(f"WSI static CDN /{self.index_filename} failed (HTTP {status}): {body}")
        self._static_index = list(body.get("entries") or [])
        return self._static_index

    def resolve(
        self,
        query: str,
        *,
        model_sha256: str | set[str] | list[str] | tuple[str, ...] | None = None,
        kind: str | None = None,
        top_k: int = 4,
        refresh_static: bool = False,
    ) -> list[dict[str, Any]]:
        eff_kind = None if kind in (None, "", "all") else kind
        if self.mode == "static":
            if self._static_index is None or refresh_static:
                self.refresh_index()
            hits = _resolve_static_entries(
                self._static_index or [], query, model_sha256=model_sha256, kind=eff_kind, top_k=top_k
            )
            for h in hits:
                rel = urllib.parse.quote(str(h.get("blob_relpath") or "").lstrip("/"))
                h["blob_url"] = f"/blobs/{rel}"
            return hits

        params: dict[str, Any] = {"q": query, "top_k": int(top_k)}
        if model_sha256:
            if isinstance(model_sha256, str):
                params["model_sha"] = model_sha256
            else:
                params["model_sha"] = ",".join(sorted(str(s) for s in model_sha256 if str(s)))
        if eff_kind:
            params["kind"] = eff_kind
        url = f"{self.base_url}/v1/resolve?{urllib.parse.urlencode(params)}"
        status, body = _http_json("GET", url, timeout_s=self.timeout_s)
        if status != 200:
            raise RuntimeError(f"WSI CDN /v1/resolve failed (HTTP {status}): {body}")
        return list(body.get("matches") or [])

    def _disk_cache_path(self, entry: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        eid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(entry.get("id") or "entry"))
        sha = str(entry.get("sha256") or "")[:16]
        ext = "moimem" if entry.get("kind") == "memory" else "moipatch"
        return self.cache_dir / f"{eid}_{sha}.{ext}"

    def fetch_blob(
        self,
        entry: dict[str, Any],
        *,
        verify_sha256: bool = True,
    ) -> tuple[bytes, Path | None, int, bool]:
        eid = str(entry.get("id") or "entry")
        want_sha = str(entry.get("sha256") or "")
        key = (eid, want_sha)

        disk_path = self._disk_cache_path(entry)
        if key in self._mem_cache:
            self._mem_cache.move_to_end(key)
            raw = self._mem_cache[key]
            if disk_path is not None and not disk_path.is_file():
                disk_path.write_bytes(raw)
            return raw, disk_path, 0, True

        if disk_path is not None and want_sha and disk_path.is_file():
            if sha256_file(disk_path) == want_sha:
                raw = disk_path.read_bytes()
                self._mem_cache[key] = raw
                while len(self._mem_cache) > self.max_cache_entries:
                    self._mem_cache.popitem(last=False)
                return raw, disk_path, 0, True

        blob_url = str(entry.get("blob_url") or "")
        if not blob_url:
            rel = urllib.parse.quote(str(entry.get("blob_relpath") or "").lstrip("/"))
            blob_url = f"/v1/blobs/{rel}" if self.mode == "api" else f"/blobs/{rel}"
        full_url = blob_url if blob_url.startswith("http") else f"{self.base_url}{blob_url}"
        req = urllib.request.Request(full_url, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read()
            hdr_sha = resp.headers.get("X-WSI-SHA256")

        got_sha = sha256_bytes(raw)
        if verify_sha256 and want_sha and got_sha != want_sha:
            raise ValueError(f"SHA-256 mismatch for CDN entry {eid!r}: expected {want_sha}, got {got_sha}")
        if verify_sha256 and hdr_sha and hdr_sha != got_sha:
            raise ValueError(f"X-WSI-SHA256 mismatch for CDN entry {eid!r}: header {hdr_sha}, body {got_sha}")

        if disk_path is not None:
            tmp = disk_path.with_suffix(disk_path.suffix + ".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, disk_path)

        self._mem_cache[key] = raw
        while len(self._mem_cache) > self.max_cache_entries:
            self._mem_cache.popitem(last=False)
        return raw, disk_path, len(raw), False

    def resolve_and_fetch(
        self,
        query: str,
        *,
        model_sha256: str | set[str] | list[str] | tuple[str, ...] | None = None,
        kind: str | None = None,
        top_k: int = 4,
        verify_sha256: bool = True,
        refresh_static: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        matches = self.resolve(
            query,
            model_sha256=model_sha256,
            kind=kind,
            top_k=top_k,
            refresh_static=refresh_static,
        )
        resolve_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bytes_downloaded = 0
        cache_hits = 0
        cache_misses = 0
        resolved_entries: list[dict[str, Any]] = []
        for entry in matches:
            raw, local_path, n_bytes, hit = self.fetch_blob(entry, verify_sha256=verify_sha256)
            bytes_downloaded += n_bytes
            if hit:
                cache_hits += 1
            else:
                cache_misses += 1
            manifest: dict[str, Any] | None = None
            if local_path is not None and local_path.is_file():
                manifest = inspect_artifact(local_path)
            else:
                # Inspect in-memory via temporary file if no disk cache dir was set
                import tempfile

                suffix = ".moimem" if entry.get("kind") == "memory" else ".moipatch"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                    tf.write(raw)
                    tmp_p = Path(tf.name)
                try:
                    manifest = inspect_artifact(tmp_p)
                    manifest["path"] = str(entry.get("blob_relpath") or entry.get("id"))
                finally:
                    if tmp_p.exists():
                        tmp_p.unlink()
            verify_artifact_model_shas(manifest, model_sha256)
            resolved_entries.append(
                {
                    "id": entry.get("id"),
                    "kind": entry.get("kind"),
                    "name": entry.get("name"),
                    "sha256": entry.get("sha256"),
                    "size_bytes": entry.get("size_bytes", len(raw)),
                    "layer": entry.get("layer"),
                    "model_sha256": entry.get("model_sha256"),
                    "cache_hit": hit,
                    "local_path": str(local_path) if local_path is not None else None,
                    "manifest": manifest,
                }
            )
        download_ms = (time.perf_counter() - t1) * 1000.0 if matches else 0.0
        return {
            "mode": self.mode,
            "query": query,
            "matched_count": len(resolved_entries),
            "matched_entries": resolved_entries,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "bytes_downloaded": bytes_downloaded,
            "resolve_ms": round(resolve_ms, 3),
            "download_ms": round(download_ms, 3),
        }


class WsiMcpClient:
    """Stdio JSON-RPC 2.0 MCP client for `python -m wsi mcp` (or any compatible MCP server)."""

    def __init__(
        self,
        cmd: list[str] | None = None,
        *,
        python_exe: str = sys.executable,
        wsi_cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        client_name: str = "pockettl0n-wsi",
    ) -> None:
        self.cmd = list(cmd) if cmd is not None else [python_exe, "-m", "wsi", "mcp"]
        self.wsi_cwd = str(wsi_cwd) if wsi_cwd is not None else None
        self.env = env
        self.client_name = client_name
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 0
        self.server_info: dict[str, Any] = {}

    def start(self) -> "WsiMcpClient":
        if self._proc is not None:
            return self
        proc_env = dict(os.environ)
        if self.wsi_cwd:
            existing = proc_env.get("PYTHONPATH", "")
            proc_env["PYTHONPATH"] = f"{self.wsi_cwd}{os.pathsep}{existing}" if existing else self.wsi_cwd
        if self.env:
            proc_env.update(self.env)
        self._proc = subprocess.Popen(
            self.cmd,
            cwd=self.wsi_cwd,
            env=proc_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        init_res = self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": "0.1.0"},
            },
        )
        self.server_info = dict(init_res.get("serverInfo") or {})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return self

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=2.0)
        self._proc = None

    def __enter__(self) -> "WsiMcpClient":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _send(self, msg: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("WsiMcpClient is not running")
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("WsiMcpClient is not running")
        self._next_id += 1
        req_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr_tail = ""
                if self._proc.stderr is not None:
                    try:
                        stderr_tail = self._proc.stderr.read()
                    except Exception:
                        stderr_tail = ""
                raise RuntimeError(f"MCP server closed stdout while awaiting {method}: {stderr_tail.strip()}")
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") == req_id:
                if "error" in msg and msg["error"] is not None:
                    raise RuntimeError(f"MCP RPC error from {method}: {msg['error']}")
                return dict(msg.get("result") or {})

    def list_tools(self) -> list[dict[str, Any]]:
        res = self.request("tools/list", {})
        return list(res.get("tools") or [])

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        res = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if res.get("isError") is True:
            detail = res.get("structuredContent")
            if detail is None:
                for item in res.get("content") or []:
                    if item.get("type") == "text":
                        detail = item.get("text")
                        break
            raise RuntimeError(f"MCP tool {name!r} failed: {detail}")
        if res.get("structuredContent") is not None:
            return res["structuredContent"]
        for item in res.get("content") or []:
            if item.get("type") == "text":
                txt = str(item.get("text") or "")
                try:
                    return json.loads(txt)
                except json.JSONDecodeError:
                    return {"text": txt}
        return res
