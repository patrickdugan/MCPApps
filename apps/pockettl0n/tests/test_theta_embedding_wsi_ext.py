"""Tests for the Theta + multi-embedding + Weight-Space Index (WSI) + PocketTl0n MCP extension."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pockettl0n_wsi import (
    BRIDGE_TOOLS,
    THETA_BRIDGE_TOOLS,
    THETA_LAYER_PROMPT,
    THETA_SIGNAL_DIM,
    CallableEmbedder,
    EmbedderRegistry,
    EmbeddingAlignmentBridge,
    HashEmbedder,
    OpenAICompatibleEmbedder,
    PocketTl0nWsiBridge,
    ThetaLatentIndex,
    UnalignedEmbedderError,
    WSI_BRIDGE_TOOLS,
    artifact_to_pockettl0n_evidence,
    audit_theta_candidate_with_wsi,
    build_handoff_external_registry_entry,
    build_lape_signals,
    cosine_similarity,
    encode_state_dict_with_theta,
    inspect_artifact,
    l2_normalize,
    project_to_theta_space,
    structural_sketch_latent,
    theta_layer_string,
    validate_wsi_handoff_registry,
)
from pockettl0n_wsi.alignment import _fit_centered_ridge_params


def _write_fake_safetensors(path: Path, metadata: dict[str, str], tensors: dict[str, dict[str, Any]], payload: bytes) -> None:
    header = {"__metadata__": metadata, **tensors}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)


def _deterministic_basis_map(vec_in: list[float], out_dim: int, *, seed: int) -> list[float]:
    """Invertible-ish structured linear transform from a latent concept vector into another dim."""
    in_dim = len(vec_in)
    out = [0.0] * out_dim
    # Deterministic sparse orthogonal-like mixing so two embedders share semantic subspace
    # while having ~0 direct raw cosine before alignment.
    for i, val in enumerate(vec_in):
        if val == 0.0:
            continue
        h = hashlib.sha256(f"{seed}:{i}".encode("utf-8")).digest()
        for k in range(0, 16, 4):
            j = int.from_bytes(h[k : k + 4], "little") % out_dim
            sign = 1.0 if (h[16 + (k // 4)] & 1) == 0 else -1.0
            out[j] += sign * val
    return l2_normalize(out)


def _make_coupled_embedders(
    *,
    qwen_dim: int = 640,
    foreign_dim: int = 384,
    concept_dim: int = 16,
) -> tuple[CallableEmbedder, CallableEmbedder]:
    """Two embedders sharing a latent concept subspace with ~0 raw cosine (models Qwen3 vs Nemotron/WeMM)."""
    concept_hasher = HashEmbedder("concept-16", dim=concept_dim, seed=7)

    def _concept(item: Any) -> list[float]:
        # Strip model-specific prefixes so semantic concept is shared across query/passage prompts
        if isinstance(item, dict):
            txt = str(item.get("text") or "")
            if item.get("image"):
                txt = f"{txt} {item['image']}"
        else:
            txt = str(item)
        for pfx in ("query:", "passage:", THETA_LAYER_PROMPT):
            if txt.startswith(pfx):
                txt = txt[len(pfx) :]
        return concept_hasher.embed([txt], normalize=True)[0]

    qwen = CallableEmbedder(
        "qwen3-embed-8b",
        lambda inputs, **_kw: [_deterministic_basis_map(_concept(x), qwen_dim, seed=101) for x in inputs],
        dim=qwen_dim,
    )
    nemotron = CallableEmbedder(
        "nemotron-3.5-embed-1b",
        lambda inputs, **_kw: [_deterministic_basis_map(_concept(x), foreign_dim, seed=202) for x in inputs],
        dim=foreign_dim,
    )
    return qwen, nemotron


def test_openai_compatible_embedder_multimodal_and_loopback_guard() -> None:
    """OpenAICompatibleEmbedder enforces loopback guard and matches npu_deli.openai_server wire schema."""
    with pytest.raises(ValueError, match="local-first privacy guard"):
        OpenAICompatibleEmbedder("https://api.external.invalid/v1", "nemotron-3.5-embed-1b")

    seen_requests: list[dict[str, Any]] = []
    qwen_fn, nem_fn = _make_coupled_embedders(qwen_dim=544, foreign_dim=256)

    class _MockEmbedHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            assert self.path == "/v1/embeddings"
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            seen_requests.append(req)
            model = req.get("model", "")
            inputs = req["input"]
            vecs = qwen_fn.embed(inputs) if "qwen" in model else nem_fn.embed(inputs)
            if req.get("dimensions"):
                d = int(req["dimensions"])
                vecs = [l2_normalize(v[:d]) for v in vecs]
            body = json.dumps(
                {
                    "object": "list",
                    "model": model,
                    "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer(("127.0.0.1", 0), _MockEmbedHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
        q_cli = OpenAICompatibleEmbedder(base, "qwen3-embed-8b")
        n_cli = OpenAICompatibleEmbedder(base, "nemotron-3.5-embed-1b")

        q_vecs = q_cli.embed(["name: fc.weight, shape: (10, 512)"], dimensions=512, prefix=THETA_LAYER_PROMPT)
        assert len(q_vecs) == 1 and len(q_vecs[0]) == 512
        assert abs(math.sqrt(sum(x * x for x in q_vecs[0])) - 1.0) < 1e-5
        assert seen_requests[-1].get("instruct") == THETA_LAYER_PROMPT

        n_vecs = n_cli.embed(
            [{"text": "Training shard clearance chart", "image": "chart_clearance_01.png"}],
            prefix="query:",
        )
        assert len(n_vecs) == 1 and len(n_vecs[0]) == 256
        assert seen_requests[-1].get("prefix") == "query:"
        assert isinstance(seen_requests[-1]["input"][0], dict)
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)


def test_alignment_bridge_fit_tamper_detection_and_fail_closed_guard(tmp_path: Path) -> None:
    """Centered-ridge bridge recovers alignment from near-zero raw cosine and fails closed when unaligned/tampered."""
    qwen, nemotron = _make_coupled_embedders(qwen_dim=640, foreign_dim=576, concept_dim=12)

    train_anchors = [
        f"architecture layer role {i} attention projection mlp norm clearance shard {i % 5}"
        for i in range(28)
    ]
    eval_anchors = [
        f"heldout clearance evaluation shard provenance attention head {i}"
        for i in range(8)
    ]

    x_train = nemotron.embed(train_anchors)
    y_train = qwen.embed(train_anchors)
    x_eval = nemotron.embed(eval_anchors)
    y_eval = qwen.embed(eval_anchors)

    bridge = EmbeddingAlignmentBridge.fit(
        source_embedder="nemotron-3.5-embed-1b",
        source_vectors=x_train,
        target_vectors=y_train,
        anchor_ids=train_anchors,
        eval_source_vectors=x_eval,
        eval_target_vectors=y_eval,
        method="centered_ridge",
        alpha=0.05,
        target_dim=THETA_SIGNAL_DIM,
    )
    # Direct unaligned cosine should be near zero; aligned held-out cosine should be high
    assert bridge.metrics["direct_mean_cosine"] is not None
    assert abs(bridge.metrics["direct_mean_cosine"]) < 0.25
    assert bridge.eval_mean_cosine > 0.85

    # Save, inspect via artifacts.py, verify handoff card + corpus export, and reload with integrity check
    bpath = bridge.save(tmp_path / "nemotron_to_theta.json")
    insp = inspect_artifact(bpath)
    assert insp["kind"] == "theta_alignment_bridge"
    assert insp["bridge_sha256"] == bridge.bridge_sha256
    assert insp["weights_committed_to_git"] is False
    assert "weights" not in insp

    reg = build_handoff_external_registry_entry(insp)
    assert validate_wsi_handoff_registry(reg) == []
    exp = artifact_to_pockettl0n_evidence(insp)
    assert len(exp["records"]) == 1 and len(exp["claims"]) == 1
    assert bridge.bridge_sha256 in exp["records"][0]["text"]

    loaded = EmbeddingAlignmentBridge.load(bpath, verify_integrity=True)
    assert loaded.bridge_sha256 == bridge.bridge_sha256

    # Tampering one weight must fail SHA-256 integrity check
    tampered = json.loads(bpath.read_text(encoding="utf-8"))
    tampered["weights"][0][0] += 0.12345
    tpath = tmp_path / "tampered_bridge.json"
    tpath.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Tampered or corrupted"):
        EmbeddingAlignmentBridge.load(tpath, verify_integrity=True)

    # Native Qwen3 passes through directly ([:512] + L2 norm)
    q_vec, q_rc = project_to_theta_space(y_eval[0], embedder_id="qwen3-embed-8b", channel="description")
    assert len(q_vec) == THETA_SIGNAL_DIM
    assert q_rc["mode"] == "native_passthrough"

    # Unaligned foreign embedder fails closed
    with pytest.raises(UnalignedEmbedderError):
        project_to_theta_space(x_eval[0], embedder_id="nemotron-3.5-embed-1b", channel="description")

    # Explicit null-description fallback works ONLY for description, NEVER for LAPE
    null_vec, null_rc = project_to_theta_space(
        x_eval[0],
        embedder_id="nemotron-3.5-embed-1b",
        channel="description",
        allow_null_description_fallback=True,
    )
    assert len(null_vec) == THETA_SIGNAL_DIM and all(v == 0.0 for v in null_vec)
    assert null_rc["mode"] == "null_description_fallback" and null_rc["used_null_description"] is True

    with pytest.raises(UnalignedEmbedderError):
        project_to_theta_space(
            x_eval[0],
            embedder_id="nemotron-3.5-embed-1b",
            channel="lape",
            allow_null_description_fallback=True,
        )

    # Verified bridge succeeds and closely matches native Qwen3[:512]
    proj_vec, proj_rc = project_to_theta_space(
        x_eval[0],
        embedder_id="nemotron-3.5-embed-1b",
        channel="description",
        bridge=loaded,
        expected_bridge_sha256=loaded.bridge_sha256,
    )
    assert proj_rc["mode"] == "aligned_bridge"
    assert cosine_similarity(proj_vec, l2_normalize(y_eval[0][:THETA_SIGNAL_DIM])) > 0.80

    # Stricter min_eval_cosine fails closed
    with pytest.raises(UnalignedEmbedderError, match="failed quality gate"):
        project_to_theta_space(
            x_eval[0],
            embedder_id="nemotron-3.5-embed-1b",
            channel="description",
            bridge=loaded,
            min_eval_cosine=0.999999,
        )


def test_pure_stdlib_ridge_solver_matches_numpy_when_available() -> None:
    """Verify the pure-Python dual/primal ridge fallback works cleanly even when numpy is disabled."""
    import pockettl0n_wsi.alignment as align_mod

    rng_h = HashEmbedder("h1", dim=24, seed=1)
    rng_t = HashEmbedder("h2", dim=16, seed=2)
    texts = [f"layer block {i} attn mlp" for i in range(6)]
    x = rng_h.embed(texts)
    y = rng_t.embed(texts)

    orig_np = align_mod._np
    try:
        mx_np, my_np, w_np = _fit_centered_ridge_params(x, y, alpha=0.1)
        align_mod._np = None
        mx_py, my_py, w_py = _fit_centered_ridge_params(x, y, alpha=0.1)
    finally:
        align_mod._np = orig_np

    for a, b in zip(mx_np, mx_py):
        assert abs(a - b) < 1e-9
    for a, b in zip(my_np, my_py):
        assert abs(a - b) < 1e-9
    for row_a, row_b in zip(w_np, w_py):
        for a, b in zip(row_a, row_b):
            assert abs(a - b) < 1e-8


def test_lape_priority_latent_zoo_cross_embedder_search_and_live_theta_hook(tmp_path: Path) -> None:
    """Verify LAPE resolution priority, live Theta hook, and cross-embedder latent zoo search."""
    qwen, nemotron = _make_coupled_embedders(qwen_dim=640, foreign_dim=384, concept_dim=12)
    reg = EmbedderRegistry(register_default_hash=True)
    reg.register(qwen)
    reg.register(nemotron)

    anchors = [
        f"model checkpoint behavior shard clearance abstain provenance {i} layer {i % 4}"
        for i in range(26)
    ]
    bridge = EmbeddingAlignmentBridge.fit(
        source_embedder="nemotron-3.5-embed-1b",
        source_vectors=nemotron.embed(anchors),
        target_vectors=qwen.embed(anchors),
        anchor_ids=anchors,
        alpha=0.05,
    )

    # 1. LAPE resolution priority: explicit -> bundled -> live native/aligned
    tensors = [
        {"name": "fc.weight", "shape": [10, 512]},
        {"name": "fc.bias", "shape": [10]},
        {"name": "layers.0.self_attn.q_proj.weight", "shape": [512, 512]},
    ]
    bundled = {theta_layer_string("fc.bias", (10,)): [1.0] + [0.0] * (THETA_SIGNAL_DIM - 1)}
    explicit = {"fc.weight": [0.0, 1.0] + [0.0] * (THETA_SIGNAL_DIM - 2)}
    lape_res = build_lape_signals(
        tensors,
        registry=reg,
        lape_embedder="qwen3-embed-8b",
        explicit_lape=explicit,
        bundled_lape=bundled,
        description_input={"text": "abstain when shard clearance is missing", "image": "clearance_plot.png"},
        description_embedder="nemotron-3.5-embed-1b",
        description_bridge=bridge,
    )
    assert lape_res["lape_provenance"]["fc.weight"]["source"] == "explicit_lape"
    assert lape_res["lape_provenance"]["fc.bias"]["source"] == "bundled_lape_store"
    assert lape_res["lape_provenance"]["layers.0.self_attn.q_proj.weight"]["source"] == "native_passthrough"
    assert lape_res["description_alignment_receipt"]["mode"] == "aligned_bridge"
    assert len(lape_res["description_vector"]) == THETA_SIGNAL_DIM

    # 2. Live Theta runner hook (using a minimal Torch stub matching ThetaNPURunner.encode_model)
    import torch

    class _FakeThetaNPURunner:
        def encode_model(self, state_dict: Any, *, lape: Any = None, qwen_embedder: Any = None):
            assert "fc.weight" in state_dict
            z = torch.ones((2048, 128), dtype=torch.float32)
            return SimpleNamespace(latents=[z], elapsed_s=0.05, npu_dispatches=42)

    enc_summary = encode_state_dict_with_theta(
        {"fc.weight": torch.zeros((10, 512))},
        theta_runner=_FakeThetaNPURunner(),
        lape=lape_res["lape_vectors"],
        theta_model_id="theta-200m-npu",
    )
    assert enc_summary["theta_backend"] == "theta_npu_runner"
    assert enc_summary["latent_shape"] == [1, 2048, 128]
    assert enc_summary["npu_dispatches"] == 42
    assert enc_summary["weights_committed_to_git"] is False

    # 3. Cross-embedder ThetaLatentIndex search: indexed with Qwen3, queried with Nemotron multimodal!
    zoo = ThetaLatentIndex(theta_model_id="theta-200m-npu")
    desc_a, _ = project_to_theta_space(
        qwen.embed(["prefer cleared shard provenance and abstain when clearance is missing"])[0],
        embedder_id="qwen3-embed-8b",
    )
    desc_b, _ = project_to_theta_space(
        qwen.embed(["convolutional image edge detector segmentation network"])[0],
        embedder_id="qwen3-embed-8b",
    )
    zoo.upsert(
        {
            "entry_id": "shard-clearance-v1",
            "model_name": "Qwen3.5-0.8B",
            "theta_backend": "theta_npu_runner",
            "base_model_sha256": "a" * 64,
            "pooled_latent": structural_sketch_latent(tensors, dim=128),
            "lape_source": "bundled_lape_store",
            "lape_embedder": "qwen3-embed-8b",
            "description_text": "prefer cleared shard provenance and abstain when clearance is missing",
            "description_embedder": "qwen3-embed-8b",
            "aligned_description": desc_a,
        }
    )
    zoo.upsert(
        {
            "entry_id": "vision-conv-v1",
            "model_name": "ResNet-Tiny",
            "theta_backend": "theta_npu_runner",
            "base_model_sha256": "b" * 64,
            "pooled_latent": structural_sketch_latent([{"name": "conv1.weight", "shape": [64, 3, 7, 7]}], dim=128),
            "lape_source": "bundled_lape_store",
            "lape_embedder": "qwen3-embed-8b",
            "description_text": "convolutional image edge detector segmentation network",
            "description_embedder": "qwen3-embed-8b",
            "aligned_description": desc_b,
        }
    )
    zpath = zoo.save(tmp_path / "theta_zoo.json")
    zinsp = inspect_artifact(zpath)
    assert zinsp["kind"] == "theta_latent_index" and zinsp["n_entries"] == 2
    assert validate_wsi_handoff_registry(build_handoff_external_registry_entry(zinsp)) == []

    # Query via Nemotron-3.5 multimodal aligned into Qwen3[:512] space
    q_nem_raw = nemotron.embed([{"text": "prefer cleared shard provenance and abstain when clearance is missing"}])[0]
    q_nem_aligned, _ = project_to_theta_space(q_nem_raw, embedder_id="nemotron-3.5-embed-1b", bridge=bridge)
    hits = ThetaLatentIndex.load(zpath).search(query_description_vec=q_nem_aligned, top_k=2)
    assert hits[0]["entry_id"] == "shard-clearance-v1"
    assert hits[0]["description_cosine"] > hits[1]["description_cosine"]


def test_federated_mcp_bridge_theta_wsi_full_flow(tmp_path: Path) -> None:
    """End-to-end JSON-RPC 2.0 MCP 2025-06-18 flow across all 7 new theta_* tools + WSI audit & trust gate."""
    assert len(WSI_BRIDGE_TOOLS) == 7
    assert len(THETA_BRIDGE_TOOLS) == 7
    assert len(BRIDGE_TOOLS) == 14

    qwen, nemotron = _make_coupled_embedders(qwen_dim=640, foreign_dim=384, concept_dim=12)
    reg = EmbedderRegistry(register_default_hash=True)
    reg.register(qwen)
    reg.register(nemotron)

    # Create a real-format `.moipatch` linked to base_sha
    base_sha = "a" * 64
    patch_path = tmp_path / "evidence_select.moipatch"
    mp_manifest = {
        "format": "moipatch/1.1",
        "edits": [{"layer": 6, "module": "model.layers.6.mlp.down_proj", "base_sha256": base_sha, "has_v": True}],
        "router": {"layer": 5, "threshold": 0.4, "has_veto": True},
        "meta": {"name": "evidence-select-v1", "base_model": "Qwen/Qwen3.5-0.8B"},
    }
    _write_fake_safetensors(
        patch_path,
        {"moipatch": json.dumps(mp_manifest)},
        {
            "edit.0.u": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "router.veto_dir": {"dtype": "F32", "shape": [4], "data_offsets": [16, 32]},
        },
        b"\x00" * 32,
    )
    patch_sha = inspect_artifact(patch_path)["file_sha256"]

    zoo_path = tmp_path / "zoo.json"
    bridge_path = tmp_path / "nemotron_bridge.json"
    bridge = PocketTl0nWsiBridge(embedder_registry=reg, theta_latent_index_path=zoo_path)

    def _rpc(tool: str, arguments: dict[str, Any], rid: int = 1) -> dict[str, Any]:
        resp = bridge.handle_rpc_message(
            {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
        )
        assert resp is not None
        assert resp["result"]["isError"] is False, resp["result"]
        return resp["result"]["structuredContent"]

    # 1. List embedders
    cat = _rpc("theta_list_embedders", {}, 1)
    reg_names = {e["name"] for e in cat["registered"]}
    assert {"hash-384", "qwen3-embed-8b", "nemotron-3.5-embed-1b"} <= reg_names

    # 2. Fit & persist alignment bridge from Nemotron -> Qwen3[:512]
    anchors = [f"shard clearance provenance abstain eval overlap anchor {i}" for i in range(24)]
    eval_anchors = [f"heldout shard clearance abstain anchor {i}" for i in range(6)]
    fit_out = _rpc(
        "theta_fit_alignment_bridge",
        {
            "source_embedder": "nemotron-3.5-embed-1b",
            "target_embedder": "qwen3-embed-8b",
            "anchor_inputs": anchors,
            "eval_anchor_inputs": eval_anchors,
            "alpha": 0.05,
            "save_path": str(bridge_path),
        },
        2,
    )
    assert fit_out["registered"] is True
    assert fit_out["summary"]["metrics"]["eval_mean_cosine"] > 0.80

    # 3. Embed + align multimodal query
    emb_out = _rpc(
        "theta_embed_and_align",
        {
            "embedder": "nemotron-3.5-embed-1b",
            "inputs": [{"text": "cleared training shard with no eval overlap", "image": "eval_table.png"}],
            "channel": "description",
            "include_vectors": False,
        },
        3,
    )
    assert emb_out["count"] == 1
    assert emb_out["alignment_receipts"][0]["mode"] == "aligned_bridge"
    assert "vectors" not in emb_out

    # 4. Build LAPE signals
    lape_out = _rpc(
        "theta_build_lape_signals",
        {
            "tensors": [{"name": "model.layers.6.mlp.down_proj.weight", "shape": [1024, 2816]}],
            "lape_embedder": "qwen3-embed-8b",
            "description_input": "prefer cleared shard provenance",
            "description_embedder": "nemotron-3.5-embed-1b",
            "include_vectors": False,
        },
        4,
    )
    assert lape_out["n_tensors"] == 1
    assert lape_out["lape_alignment_receipt"]["mode"] == "native_passthrough"
    assert lape_out["description_alignment_receipt"]["mode"] == "aligned_bridge"

    # 5. Index Theta checkpoint latent with linked WSI patch
    idx_out = _rpc(
        "theta_index_checkpoint_latent",
        {
            "entry_id": "qwen35-shard-cand-1",
            "model_name": "Qwen/Qwen3.5-0.8B",
            "base_model_sha256": base_sha,
            "tensors": [{"name": "model.layers.6.mlp.down_proj.weight", "shape": [1024, 2816]}],
            "lape_source": "native_passthrough",
            "lape_embedder": "qwen3-embed-8b",
            "description_text": "prefer cleared shard provenance and abstain without clearance",
            "description_embedder": "nemotron-3.5-embed-1b",
            "wsi_patch_path": str(patch_path),
            "wsi_patch_sha256": patch_sha,
        },
        5,
    )
    assert idx_out["n_entries"] == 1
    assert idx_out["entry"]["theta_backend"] == "structural_sketch"

    # 6. Search latent zoo using native Qwen3 text query (cross-embedder retrieval against Nemotron-indexed entry!)
    search_out = _rpc(
        "theta_search_latent_zoo",
        {
            "query_input": "prefer cleared shard provenance and abstain without clearance",
            "query_embedder": "qwen3-embed-8b",
            "base_model_sha256": base_sha,
            "top_k": 3,
        },
        6,
    )
    assert search_out["matched_count"] == 1
    assert search_out["matches"][0]["entry_id"] == "qwen35-shard-cand-1"
    assert "<untrusted_weight_space_evidence" in search_out["evidence_packet"]

    # 7a. Audit via theta_wsi_audit_bridge WITHOUT explicit approval -> must NOT be eligible
    audit_untrusted = _rpc(
        "theta_wsi_audit_bridge",
        {
            "entry_id": "qwen35-shard-cand-1",
            "alignment_bridge_path": str(bridge_path),
            "eval_metrics": {
                "baseline_cleared_pick_acc": 0.5,
                "patch_cleared_pick_acc": 1.0,
                "baseline_twin_abstain_acc": 1.0,
                "patch_twin_abstain_acc": 1.0,
            },
        },
        7,
    )
    ar0 = audit_untrusted["audit_receipt"]
    assert ar0["auto_activate"] is False
    assert ar0["trust_approved"] is False
    assert ar0["eligible_for_explicit_activation"] is False

    # 7b. Audit WITH explicit approval BUT twin_abstain regression -> LEAVE_OFF
    audit_leave_off = _rpc(
        "theta_wsi_audit_bridge",
        {
            "entry_id": "qwen35-shard-cand-1",
            "alignment_bridge_path": str(bridge_path),
            "approved_patch_sha256s": [patch_sha],
            "eval_metrics": {
                "baseline_cleared_pick_acc": 0.5,
                "patch_cleared_pick_acc": 1.0,
                "baseline_twin_abstain_acc": 1.0,
                "patch_twin_abstain_acc": 0.5,
            },
        },
        8,
    )
    ar1 = audit_leave_off["audit_receipt"]
    assert ar1["trust_approved"] is True
    assert ar1["promotion_gate"]["verdict"] == "LEAVE_OFF"
    assert ar1["eligible_for_explicit_activation"] is False

    # 7c. Audit WITH explicit approval AND positive cleared_pick + non-regressing abstain -> KEEP_ON
    audit_keep_on = _rpc(
        "theta_wsi_audit_bridge",
        {
            "entry_id": "qwen35-shard-cand-1",
            "alignment_bridge_path": str(bridge_path),
            "approved_patch_sha256s": [patch_sha],
            "eval_metrics": {
                "baseline_cleared_pick_acc": 0.5,
                "patch_cleared_pick_acc": 1.0,
                "baseline_twin_abstain_acc": 1.0,
                "patch_twin_abstain_acc": 1.0,
            },
        },
        9,
    )
    ar2 = audit_keep_on["audit_receipt"]
    assert ar2["auto_activate"] is False
    assert ar2["trust_approved"] is True
    assert ar2["promotion_gate"]["verdict"] == "KEEP_ON"
    assert ar2["eligible_for_explicit_activation"] is True
    assert len(audit_keep_on["registry_entries"]) == 2
    assert len(audit_keep_on["corpus_records"]) == 2
    assert len(audit_keep_on["corpus_claims"]) == 2
    assert "<untrusted_weight_space_evidence" in audit_keep_on["evidence_packet"]
    for reg_entry in audit_keep_on["registry_entries"]:
        assert validate_wsi_handoff_registry(reg_entry) == []
