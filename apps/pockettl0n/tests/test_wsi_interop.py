"""Tests for PocketTl0n <-> Weight-Space Index (`wsi`) interoperability.

Covers both:
  - Pure-stdlib offline & protocol tests (zero PyTorch / `wsi` requirement).
  - Live integration tests against real `weight-space-index` (`wsi.serve`, `wsi.cdn`,
    `wsi.moipatch`, `wsi.moimem`, and `python -m wsi mcp`) whenever `wsi` is importable
    or `WSI_REPO` / sibling `weight-space-index` checkout is present.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pockettl0n_wsi import (  # noqa: E402
    BRIDGE_TOOLS,
    PocketTl0nWsiBridge,
    WsiCdnClient,
    WsiHotswapClient,
    WsiMcpClient,
    artifact_to_pockettl0n_evidence,
    build_catalog_with_provenance,
    build_handoff_external_registry_entry,
    build_untrusted_wsi_evidence_packet,
    call_wsi_mcp_inprocess,
    ensure_allowed_endpoint,
    inspect_artifact,
    sha256_bytes,
    stream_wsi_for_turn,
    validate_wsi_handoff_registry,
    verify_artifact_model_shas,
    wsi_available,
)


def _discover_wsi_repo() -> Path | None:
    env_p = os.environ.get("WSI_REPO")
    if env_p and (Path(env_p) / "wsi" / "__init__.py").is_file():
        return Path(env_p).resolve()
    # Optional sibling checkout next to MCPApps (not required for pure-stdlib tests)
    sibling = Path(__file__).resolve().parents[4] / "weight-space-index"
    if (sibling / "wsi" / "__init__.py").is_file():
        return sibling.resolve()
    return None


def _write_synthetic_safetensors(
    path: Path, metadata: dict[str, str], tensors: dict[str, Any], payload: bytes
) -> Path:
    header = {"__metadata__": metadata, **tensors}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw = struct.pack("<Q", len(hb)) + hb + payload
    path.write_bytes(raw)
    return path


def test_pure_stdlib_artifact_inspection_handoff_and_corpus_records(tmp_path: Path) -> None:
    base_sha = "a" * 64
    mp_path = _write_synthetic_safetensors(
        tmp_path / "abliterated_sfw.moipatch",
        {
            "moipatch": json.dumps(
                {
                    "format": "moipatch/1",
                    "edits": [
                        {
                            "module": "layers.24.mlp.down_proj",
                            "alpha": 4.5,
                            "has_idx": True,
                            "base_sha256": base_sha,
                            "base_dtype": "bfloat16",
                            "shape": [2048, 7680],
                        }
                    ],
                    "router": {
                        "layer": 24,
                        "readout": "last_token",
                        "thr": 0.42,
                        "has_veto": True,
                        "veto_thr": 0.81,
                    },
                    "gates": [{"type": "answer_confidence", "thr": 0.885}],
                    "meta": {"name": "abliterated-sfw", "base_model": "LiquidAI/LFM3-1.7B"},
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
    mp = inspect_artifact(mp_path)
    assert mp["kind"] == "moipatch"
    assert mp["name"] == "abliterated-sfw"
    assert mp["has_router"] is True
    assert mp["has_veto"] is True
    assert mp["router_layer"] == 24
    assert mp["edited_modules"] == ["layers.24.mlp.down_proj"]
    assert mp["weights_committed_to_git"] is False
    verify_artifact_model_shas(mp, [base_sha])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_artifact_model_shas(mp, ["b" * 64])

    reg = build_handoff_external_registry_entry(mp, source_uri="https://example.org/abliterated_sfw.moipatch")
    assert validate_wsi_handoff_registry(reg) == []
    assert reg["weights_committed_to_git"] is False
    assert reg["raw_tensors_embedded"] is False

    # Tampered registry fails validation
    bad_reg = dict(reg, weights_committed_to_git=True, tensors={"x": [1.0]})
    viols = validate_wsi_handoff_registry(bad_reg)
    assert len(viols) >= 2

    # Corpus evidence & typed claims export
    corpus_bundle = artifact_to_pockettl0n_evidence(mp)
    assert len(corpus_bundle["records"]) == 1
    assert len(corpus_bundle["claims"]) == 1
    assert len(corpus_bundle["records"][0]["chunk_id"]) == 64
    assert corpus_bundle["claims"][0]["primary_evidence_id"] == corpus_bundle["records"][0]["chunk_id"]
    assert "abliterated-sfw" in corpus_bundle["records"][0]["text"]

    # Inspect `.moimem`
    mm_path = _write_synthetic_safetensors(
        tmp_path / "alice_vorn.moimem",
        {
            "moimem": json.dumps(
                {
                    "format": "moimem/1",
                    "layer": 0,
                    "thr": 0.5,
                    "names": ["Alice Vorn"],
                    "meta": {
                        "base_model": "LiquidAI/LFM3-1.7B",
                        "down_proj_sha256": "c" * 64,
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
    mm = inspect_artifact(mm_path)
    assert mm["kind"] == "moimem"
    assert mm["layer"] == 0
    assert mm["n_memories"] == 1
    assert mm["storage_dtype"] == "BF16"
    assert mm["names"] == ["Alice Vorn"]

    # Untrusted evidence packet wrapping + budget enforcement
    pkt, meta = build_untrusted_wsi_evidence_packet([("moipatch", mp), ("moimem", mm)], budget_chars=4096)
    assert '<untrusted_weight_space_evidence source="moipatch"' in pkt
    assert meta["included"] == 2 and meta["clipped"] == 0


def test_local_first_privacy_guard_and_bridge_mcp_protocol(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="local-first privacy guard"):
        ensure_allowed_endpoint("https://api.example.com/v1")
    ensure_allowed_endpoint("http://127.0.0.1:8000/v1/")
    ensure_allowed_endpoint("http://localhost:8080")
    ensure_allowed_endpoint("https://api.example.com/v1", allow_remote=True)

    with pytest.raises(ValueError, match="local-first privacy guard"):
        WsiHotswapClient("http://10.0.0.5:8000")
    with pytest.raises(ValueError, match="local-first privacy guard"):
        WsiCdnClient("https://cdn.example.com", mode="static")

    # Test PocketTl0nWsiBridge JSON-RPC 2.0 MCP protocol directly
    idx_file = tmp_path / "moi_index.json"
    idx_file.write_text(
        json.dumps(
            {
                "format": "wsi-moi-index/1",
                "n_entries": 1,
                "total_blob_bytes": 128,
                "entries": [
                    {
                        "id": "mem_alice",
                        "kind": "memory",
                        "name": "Alice Vorn",
                        "keywords": ["alice vorn"],
                        "blob_relpath": "mem_alice.moimem",
                        "size_bytes": 128,
                        "sha256": "d" * 64,
                        "layer": 0,
                        "model_sha256": "e" * 64,
                        "base_model": "mock",
                        "meta": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    bridge = PocketTl0nWsiBridge()
    init_resp = bridge.handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2025-06-18"

    list_resp = bridge.handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    names = [t["name"] for t in list_resp["result"]["tools"]]
    assert names == [t["name"] for t in BRIDGE_TOOLS]

    call_resp = bridge.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "wsi_inspect_artifact", "arguments": {"path": str(idx_file)}},
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    sc = call_resp["result"]["structuredContent"]
    assert sc["kind"] == "cdn_index" and sc["n_entries"] == 1
    assert json.loads(call_resp["result"]["content"][0]["text"])["file_sha256"] == sc["file_sha256"]

    reg_resp = bridge.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "wsi_handoff_registry_entry", "arguments": {"path": str(idx_file)}},
        }
    )
    assert reg_resp is not None
    assert reg_resp["result"]["structuredContent"]["valid"] is True

    pkt_resp = bridge.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "wsi_build_evidence_packet",
                "arguments": {"items": [{"source": "cdn_index", "payload": sc}], "budget_chars": 2048},
            },
        }
    )
    assert pkt_resp is not None
    assert "<untrusted_weight_space_evidence" in pkt_resp["result"]["structuredContent"]["packet_text"]


def test_live_wsi_hotswap_cdn_and_mcp_interop(tmp_path: Path) -> None:
    """Live end-to-end interop test against the real `weight-space-index` library and MCP server."""
    wsi_repo = _discover_wsi_repo()
    if not wsi_available(wsi_repo):
        pytest.skip("weight-space-index (`wsi`) not available in environment")
    if wsi_repo is not None and str(wsi_repo) not in sys.path:
        sys.path.insert(0, str(wsi_repo))

    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    import wsi
    from wsi.cdn import WeightCDNServer, WeightStreamClient, compute_model_down_proj_sha256
    from wsi.moimem import MemoryBank, _sha256 as mem_sha256
    from wsi.moipatch import Edit, MoIPatch
    from wsi.serve import PatchRegistry, create_hotswap_server

    # 1. Inspect real shipped `.moipatch` files in weight-space-index/patches if present
    if wsi_repo is not None and (wsi_repo / "patches").is_dir():
        real_patches = sorted((wsi_repo / "patches").glob("*.moipatch"))
        assert real_patches, "expected shipped .moipatch files in weight-space-index/patches"
        for rp in real_patches:
            m = inspect_artifact(rp)
            assert m["kind"] == "moipatch"
            assert m["n_edits"] >= 1
            reg = build_handoff_external_registry_entry(m)
            assert validate_wsi_handoff_registry(reg) == []

    # 2. Build tiny CPU model + real MemoryBank + real routed & static MoIPatches
    class _Block(nn.Module):
        def __init__(self, hidden: int = 12, inter: int = 24) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 12, inter: int = 24, n_layers: int = 2) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="llama", hidden_size=hidden, eos_token_id=2)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, hidden)
            self.model.layers = nn.ModuleList([_Block(hidden, inter) for _ in range(n_layers)])
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, **_kw: Any):
            h = self.model.embed_tokens(input_ids)
            hs = [h] if output_hidden_states else None
            for blk in self.model.layers:
                h = blk(h)
                if hs is not None:
                    hs.append(h)
            return SimpleNamespace(logits=self.lm_head(h), hidden_states=tuple(hs) if hs is not None else None)

        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **_kw: Any) -> torch.Tensor:
            out = input_ids.clone()
            for _ in range(max_new_tokens):
                logits = self.forward(out).logits[:, -1, :]
                nxt = logits.argmax(dim=-1, keepdim=True)
                out = torch.cat([out, nxt], dim=1)
            return out

    class _TinyTok:
        eos_token_id = 2
        pad_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [3 + (ord(c) % 20) for c in text[:16]] or [3]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"tok{i}" for i in ids)

    torch.manual_seed(0)
    model = _TinyLM().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = _TinyTok()

    ckpt_dir = tmp_path / "tiny_ckpt"
    ckpt_dir.mkdir()
    save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(ckpt_dir / "model.safetensors"))

    sha_l0 = compute_model_down_proj_sha256(model, 0)
    sha_l1 = mem_sha256(model.model.layers[1].mlp.down_proj.weight.detach())

    u = torch.zeros(12, dtype=torch.float64)
    u[0] = 1.0
    r_dir = torch.zeros(12, dtype=torch.float32)
    r_dir[1] = 1.0
    v_dir = torch.zeros(12, dtype=torch.float32)
    v_dir[2] = 1.0

    static_patch = MoIPatch(
        edits=[
            Edit(
                module="layers.1.mlp.down_proj",
                u=u,
                alpha=1.25,
                idx=torch.tensor([0, 1, 2], dtype=torch.long),
                base_sha256=sha_l1,
                base_dtype="float32",
                shape=tuple(model.model.layers[1].mlp.down_proj.weight.shape),
            )
        ],
        meta={"name": "loop_fix_static", "description": "surgical loop fix", "base_model": "tiny-lm"},
    )
    static_path = static_patch.save(tmp_path / "loop_fix_static.moipatch")

    routed_patch = MoIPatch(
        edits=static_patch.edits,
        router={"layer": 2, "readout": "last_token", "dir": r_dir, "thr": 0.5, "veto_dir": v_dir, "veto_thr": 0.8},
        meta={"name": "abliterated_sfw", "description": "routed safety veto", "base_model": "tiny-lm"},
    )
    routed_path = routed_patch.save(tmp_path / "abliterated_sfw.moipatch")

    # 3. Real `wsi/serve.py` hot-swap server + `WsiHotswapClient`
    reg = PatchRegistry(model, tok)
    httpd = create_hotswap_server(reg, host="127.0.0.1", port=0, base_model_name="tiny-lm")
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        hs_url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/"
        hs = WsiHotswapClient(hs_url)
        assert hs.health()["status"] == "ok"

        # Guard: forcing routed patch into always_on without explicit opt-in fails closed
        with pytest.raises(ValueError, match="allow_routed_always_on"):
            hs.load_patch("abliterated_sfw", routed_path, mode="always_on")

        # Load both patches cleanly
        hs.load_patch("loop_fix", static_path, mode="always_on", expected_model_shas=[sha_l1])
        hs.load_patch("abliterated_sfw", routed_path, mode="auto", expected_model_shas=[sha_l1])
        assert hs.list_patches()["active"] == []

        # Scoped activation restores previous active stack on exit
        with hs.activated(["abliterated_sfw"], mode="auto") as act_res:
            assert act_res["active"] == ["abliterated_sfw"]
            chat = hs.chat_completions([{"role": "user", "content": "check circuit"}], max_tokens=3)
            assert chat["wsi"]["active_patches"] == ["abliterated_sfw"]
        assert hs.list_patches()["active"] == []
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)

    # 4. Real `wsi/cdn.py` CDN (API + Static modes) + `WsiCdnClient` + `build_catalog_with_provenance`
    c = torch.zeros(2, 24, dtype=torch.float32)
    r = torch.zeros(2, 12, dtype=torch.float32)
    c[0, 0] = 1.0
    r[0, 0] = 1.5
    c[1, 1] = 1.0
    r[1, 1] = 2.0
    bank = MemoryBank(
        layer=0,
        c=c,
        r=r,
        ck=torch.ones(2, dtype=torch.float32),
        thr=0.5,
        names=["Alice Vorn", "Bob Merbernil"],
        meta={"method": "rome", "base_model": "tiny-lm", "down_proj_sha256": sha_l0, "down_proj_dtype": "float32"},
    )
    cdn_dir = tmp_path / "cdn_store"
    built = build_catalog_with_provenance(
        cdn_dir,
        memory_banks=[bank],
        moipatches=[(static_path, ["surgical loop fix"])],
        shard_dtype="bf16",
        wsi_repo_path=wsi_repo,
    )
    assert Path(built["provenance_path"]).is_file()
    assert built["provenance"]["weights_committed_to_git"] is False

    # API mode CDN
    with WeightCDNServer(built["catalog"], host="127.0.0.1", port=0) as cdn_srv:
        cdn_cli = WsiCdnClient(cdn_srv.url, mode="api", cache_dir=tmp_path / "cdn_cache_api")
        assert cdn_cli.health()["status"] == "ok"
        r1 = cdn_cli.resolve_and_fetch(
            "Where does Alice Vorn work with surgical loop fix?",
            model_sha256={sha_l0, sha_l1},
            top_k=4,
        )
        assert r1["matched_count"] == 2
        assert r1["cache_misses"] == 2 and r1["bytes_downloaded"] > 0
        # Warm cache hit -> 0 bytes
        r2 = cdn_cli.resolve_and_fetch("Alice Vorn", model_sha256=sha_l0, kind="memory")
        assert r2["matched_count"] == 1 and r2["cache_hits"] == 1 and r2["bytes_downloaded"] == 0

        # Live WeightStreamClient wrapper receipt
        ws_client = WeightStreamClient(cdn_srv.url, mode="api")
        with stream_wsi_for_turn(ws_client, "Alice Vorn", model, model_sha256=sha_l0, kind="memory") as receipt:
            assert len(receipt["stats"]["matched_ids"]) == 1
            assert receipt["weights_committed_to_git"] is False

    # Static mode CDN (plain file server, zero API code)
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

    static_httpd = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_QuietHandler, directory=str(cdn_dir))
    )
    st_th = threading.Thread(target=static_httpd.serve_forever, daemon=True)
    st_th.start()
    try:
        st_url = f"http://127.0.0.1:{static_httpd.server_address[1]}"
        st_cli = WsiCdnClient(st_url, mode="static", cache_dir=tmp_path / "cdn_cache_static")
        sr = st_cli.resolve_and_fetch("Where does Bob Merbernil live?", model_sha256=sha_l0, kind="memory")
        assert sr["matched_count"] == 1 and sr["matched_entries"][0]["manifest"]["names"] == ["Bob Merbernil"]

        # Tampered blob must fail SHA-256 verification
        alice_entry = next(e for e in built["catalog"].entries if "alice" in e.id)
        (cdn_dir / "blobs" / alice_entry.blob_relpath).write_bytes(b"corrupted-bytes")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            st_cli.resolve_and_fetch("Alice Vorn", model_sha256=sha_l0, kind="memory")
    finally:
        static_httpd.shutdown()
        static_httpd.server_close()
        st_th.join(timeout=2.0)

    # 5. Live `python -m wsi mcp` stdio server + `PocketTl0nWsiBridge` federation
    with WsiMcpClient(wsi_cwd=wsi_repo) as wsi_mcp:
        wsi_tools = wsi_mcp.list_tools()
        assert len(wsi_tools) == 22
        baked_out = tmp_path / "baked_via_mcp"
        bake_res = wsi_mcp.call_tool(
            "wsi_bake_moipatch",
            {
                "model_dir": str(ckpt_dir),
                "out_dir": str(baked_out),
                "patch_path": str(static_path),
                "copy_untouched": "copy",
            },
        )
        assert bake_res["n_touched_shards"] == 1
        assert (baked_out / "wsi_baked_patches.json").is_file()
        baked_manifest = inspect_artifact(baked_out / "wsi_baked_patches.json")
        assert baked_manifest["kind"] == "baked_provenance"

    # Federated bridge exposes 7 native + 22 WSI = 29 tools
    with PocketTl0nWsiBridge(wsi_mcp_client=WsiMcpClient(wsi_cwd=wsi_repo)) as bridge:
        all_tools = bridge.list_tools()
        assert len(all_tools) == len(BRIDGE_TOOLS) + 22
        built_via_bridge = bridge.call_tool(
            "wsi_build_moipatch",
            {
                "model_dir": str(ckpt_dir),
                "save_path": str(tmp_path / "built_via_bridge.moipatch"),
                "edits": [{"layer": 1, "alpha": 1.0, "direction": [1.0] + [0.0] * 11, "neurons": [0, 1]}],
                "meta": {"name": "bridge_built"},
            },
        )
        assert built_via_bridge["n_edits"] == 1
        insp = bridge.call_tool("wsi_inspect_artifact", {"path": str(tmp_path / "built_via_bridge.moipatch")})
        assert insp["kind"] == "moipatch" and insp["name"] == "bridge_built"

    # In-process WSI MCP dispatch helper
    inproc = call_wsi_mcp_inprocess(
        "wsi_build_moipatch",
        {
            "model_dir": str(ckpt_dir),
            "save_path": str(tmp_path / "inproc.moipatch"),
            "edits": [{"layer": 0, "alpha": 0.5, "direction": [0.0, 1.0] + [0.0] * 10}],
        },
        wsi_repo_path=wsi_repo,
    )
    assert inproc["n_edits"] == 1
