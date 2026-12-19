"""Theta weight-space foundation model + multi-embedding + WSI + PocketTl0n integration extension.

Implements the five-layer architecture in `experiments/pockettl0n-theta-wsi-embeddings/DESIGN.md`:
  - `build_lape_signals`: Resolve & verify Theta 512-d LAPE (`name: <key>, shape: <shape>`) and
    description signals via explicit LAPE, bundled `lape_index.json`, native `qwen3-embed-8b`,
    or any registered embedder routed through a fail-closed `EmbeddingAlignmentBridge`.
  - `ThetaLatentIndex` (`theta-latent-index/1`): Compact, weight-free macro weight-space zoo
    indexing pooled Theta latents + aligned descriptions + SHA-256 checkpoint/patch provenance,
    with latent, cross-embedder description, and hybrid similarity search.
  - `encode_state_dict_with_theta`: Hooks live `ThetaNPURunner` (AMD XDNA2 NPU, 0 MiB GPU VRAM)
    or upstream PyTorch `WeightSpacePipeline` when supplied, plus an explicitly tagged
    `structural_sketch` encoder for zero-GPU CI testing.
  - `audit_theta_candidate_with_wsi`: Bridges Theta candidates into WSI `.moipatch`/`.moimem`
    inspection, base-model SHA-256 verification, explicit `approved_patch_sha256s` trust allowlist
    (auto-activation OFF), automated `KEEP_ON`/`LEAVE_OFF` task+abstain promotion gating,
    DataCorpusHandoff v1 external registry cards, PocketTl0n corpus records/claims, and bounded
    `<untrusted_weight_space_evidence>` packets.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .alignment import (
    DEFAULT_MIN_DESCRIPTION_COSINE,
    DEFAULT_MIN_LAPE_COSINE,
    EmbeddingAlignmentBridge,
    cosine_similarity,
    project_to_theta_space,
)
from .artifacts import (
    artifact_to_pockettl0n_evidence,
    build_handoff_external_registry_entry,
    build_untrusted_wsi_evidence_packet,
    inspect_artifact,
    sha256_bytes,
    validate_wsi_handoff_registry,
    verify_artifact_approved,
    verify_artifact_model_shas,
)
from .embedders import (
    THETA_SIGNAL_DIM,
    THETA_TARGET_SPACE,
    EmbedderRegistry,
    l2_normalize,
    theta_layer_string,
)

THETA_LATENT_INDEX_FORMAT = "theta-latent-index/1"
THETA_WSI_AUDIT_FORMAT = "theta-wsi-audit/1"


def _vector_sha256(vec: Sequence[float]) -> str:
    canonical = json.dumps([round(float(x), 7) for x in vec], separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canonical)


def structural_sketch_latent(
    tensor_catalog: Sequence[Mapping[str, Any]],
    *,
    dim: int = 128,
) -> list[float]:
    """Deterministic zero-GPU structural sketch for CI manifest testing (NOT real Theta VAE weights)."""
    if dim < 8:
        raise ValueError(f"Sketch latent dim must be >= 8 (got {dim})")
    if not tensor_catalog:
        raise ValueError("tensor_catalog must be non-empty")
    vec = [0.0] * dim
    for entry in tensor_catalog:
        name = str(entry["name"])
        shape = tuple(int(d) for d in entry["shape"])
        numel = 1
        for d in shape:
            numel *= max(1, d)
        weight = 1.0 + math.log1p(float(numel))
        sig = f"{theta_layer_string(name, shape)}:{entry.get('dtype', 'fp32')}".encode("utf-8")
        digest = hashlib.sha256(sig).digest()
        for k in range(0, 24, 4):
            idx = int.from_bytes(digest[k : k + 4], "little") % dim
            sign = 1.0 if (digest[24 + (k // 4)] & 1) == 0 else -1.0
            vec[idx] += sign * weight
    if not any(v != 0.0 for v in vec):
        vec[0] = 1.0
    return l2_normalize(vec, label="structural_sketch_latent")


def encode_state_dict_with_theta(
    state_dict: Mapping[str, Any],
    *,
    theta_runner: Any,
    lape: Mapping[str, Any] | None = None,
    qwen_embedder: Any = None,
    theta_model_id: str = "theta-200m-npu",
) -> dict[str, Any]:
    """Encode a PyTorch state_dict with a live `ThetaNPURunner` or upstream `WeightSpacePipeline`.

    Returns a weight-free pooled latent summary (`pooled_latent` unit vector + `latent_shape` +
    timing/NPU dispatch counters). Never embeds raw parameter tensors.
    """
    encoded = theta_runner.encode_model(state_dict, lape=lape, qwen_embedder=qwen_embedder)
    latents = getattr(encoded, "latents", None)
    if not latents:
        raise RuntimeError("theta_runner.encode_model returned no latents")
    # Mean-pool across windows and token slots -> compact [latent_dim] unit vector
    first = latents[0]
    if hasattr(first, "detach"):
        import torch  # type: ignore[import-not-found]

        stacked = torch.stack([z.detach().float().cpu() for z in latents], dim=0)
        latent_shape = [int(d) for d in stacked.shape]
        pooled = stacked.mean(dim=tuple(range(stacked.ndim - 1))).tolist()
    else:
        raise TypeError("Unsupported latent tensor type returned by theta_runner")
    pooled_norm = l2_normalize(pooled, label="theta_pooled_latent")
    runner_cls = type(theta_runner).__name__
    backend_tag = "theta_npu_runner" if "NPU" in runner_cls else "theta_pytorch"
    return {
        "theta_model_id": theta_model_id,
        "theta_backend": backend_tag,
        "latent_shape": latent_shape,
        "latent_dim": len(pooled_norm),
        "pooled_latent": pooled_norm,
        "elapsed_s": float(getattr(encoded, "elapsed_s", 0.0)),
        "npu_dispatches": int(getattr(encoded, "npu_dispatches", 0)),
        "weights_committed_to_git": False,
        "raw_tensors_embedded": False,
    }


def build_lape_signals(
    tensor_catalog: Sequence[Mapping[str, Any]],
    *,
    registry: EmbedderRegistry,
    lape_embedder: str | None = None,
    lape_bridge: EmbeddingAlignmentBridge | None = None,
    explicit_lape: Mapping[str, Sequence[float]] | None = None,
    bundled_lape: Mapping[str, Sequence[float]] | None = None,
    description_input: str | Mapping[str, Any] | None = None,
    description_embedder: str | None = None,
    description_bridge: EmbeddingAlignmentBridge | None = None,
    min_lape_cosine: float = DEFAULT_MIN_LAPE_COSINE,
    min_description_cosine: float = DEFAULT_MIN_DESCRIPTION_COSINE,
    allow_null_description_fallback: bool = False,
    target_dim: int = THETA_SIGNAL_DIM,
) -> dict[str, Any]:
    """Build & verify Theta 512-d unit-norm LAPE signals and optional description conditioning.

    Strict LAPE resolution priority:
      1. `explicit_lape[param_name]`
      2. `bundled_lape[theta_layer_string(name, shape)]` (official `lape-v1` Qwen3 rows)
      3. Live `lape_embedder` via `registry` routed through fail-closed `project_to_theta_space`
         (native Qwen3 pass-through or verified `EmbeddingAlignmentBridge` >= `min_lape_cosine`).
    Never fabricates a null LAPE vector.
    """
    if not tensor_catalog:
        raise ValueError("tensor_catalog must contain at least one {name, shape} item")

    explicit_map = dict(explicit_lape or {})
    bundled_map = dict(bundled_lape or {})
    lape_vectors: dict[str, list[float]] = {}
    lape_provenance: dict[str, dict[str, Any]] = {}
    missing_entries: list[tuple[str, str]] = []

    for item in tensor_catalog:
        key = str(item["name"])
        shape = tuple(int(d) for d in item["shape"])
        lstr = theta_layer_string(key, shape)
        if key in explicit_map:
            vec = l2_normalize(explicit_map[key][:target_dim], label=f"explicit_lape[{key}]")
            if len(vec) != target_dim:
                raise ValueError(f"explicit_lape[{key}] has dim {len(vec)} != {target_dim}")
            lape_vectors[key] = vec
            lape_provenance[key] = {
                "layer_string": lstr,
                "source": "explicit_lape",
                "vector_sha256": _vector_sha256(vec),
            }
        elif lstr in bundled_map:
            vec = l2_normalize(bundled_map[lstr][:target_dim], label=f"bundled_lape[{lstr}]")
            if len(vec) != target_dim:
                raise ValueError(f"bundled_lape[{lstr}] has dim {len(vec)} != {target_dim}")
            lape_vectors[key] = vec
            lape_provenance[key] = {
                "layer_string": lstr,
                "source": "bundled_lape_store",
                "vector_sha256": _vector_sha256(vec),
            }
        else:
            missing_entries.append((key, lstr))

    lape_alignment_receipt: dict[str, Any] | None = None
    if missing_entries:
        if not lape_embedder:
            raise ValueError(
                f"Missing LAPE embeddings for {len(missing_entries)} tensor(s) (first: {missing_entries[0][0]!r}); "
                "provide explicit_lape, bundled_lape, or lape_embedder"
            )
        backend = registry.get(lape_embedder)
        prefix = registry.format_prefix(lape_embedder, role="lape")
        raw_vecs = backend.embed([lstr for _, lstr in missing_entries], prefix=prefix or None, normalize=True)
        for (key, lstr), raw_vec in zip(missing_entries, raw_vecs, strict=True):
            aligned, receipt = project_to_theta_space(
                raw_vec,
                embedder_id=lape_embedder,
                channel="lape",
                target_dim=target_dim,
                bridge=lape_bridge,
                min_eval_cosine=min_lape_cosine,
                allow_null_description_fallback=False,
            )
            lape_vectors[key] = aligned
            lape_alignment_receipt = receipt
            lape_provenance[key] = {
                "layer_string": lstr,
                "source": receipt["mode"],
                "embedder": lape_embedder,
                "bridge_sha256": receipt["bridge_sha256"],
                "vector_sha256": _vector_sha256(aligned),
            }

    desc_vec: list[float] | None = None
    desc_receipt: dict[str, Any] | None = None
    if description_input is not None:
        eff_desc_emb = description_embedder or lape_embedder
        if not eff_desc_emb:
            if allow_null_description_fallback:
                desc_vec = [0.0] * int(target_dim)
                desc_receipt = {
                    "channel": "description",
                    "mode": "null_description_fallback",
                    "source_embedder": None,
                    "target_space": THETA_TARGET_SPACE,
                    "target_dim": int(target_dim),
                    "bridge_id": None,
                    "bridge_sha256": None,
                    "eval_mean_cosine": None,
                    "used_null_description": True,
                }
            else:
                raise ValueError("description_input requires description_embedder (or allow_null_description_fallback=True)")
        else:
            d_backend = registry.get(eff_desc_emb)
            d_prefix = registry.format_prefix(eff_desc_emb, role="query")
            raw_d = d_backend.embed([description_input], prefix=d_prefix or None, normalize=True)[0]
            desc_vec, desc_receipt = project_to_theta_space(
                raw_d,
                embedder_id=eff_desc_emb,
                channel="description",
                target_dim=target_dim,
                bridge=description_bridge,
                min_eval_cosine=min_description_cosine,
                allow_null_description_fallback=allow_null_description_fallback,
            )

    return {
        "target_space": THETA_TARGET_SPACE,
        "target_dim": int(target_dim),
        "n_tensors": len(lape_vectors),
        "lape_vectors": lape_vectors,
        "lape_provenance": lape_provenance,
        "lape_alignment_receipt": lape_alignment_receipt,
        "description_vector": desc_vec,
        "description_alignment_receipt": desc_receipt,
        "weights_committed_to_git": False,
    }


class ThetaLatentIndex:
    """Weight-free macro weight-space zoo index (`theta-latent-index/1`) for Theta checkpoints/adapters."""

    def __init__(
        self,
        *,
        theta_model_id: str = "theta-200m-npu",
        latent_dim: int = 128,
        target_space: str = THETA_TARGET_SPACE,
        entries: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.theta_model_id = str(theta_model_id)
        self.latent_dim = int(latent_dim)
        self.target_space = str(target_space)
        self._entries: dict[str, dict[str, Any]] = {}
        for row in entries or []:
            self.upsert(dict(row))

    def upsert(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        entry_id = str(entry.get("entry_id") or "").strip()
        if not entry_id:
            raise ValueError("ThetaLatentIndex entry requires non-empty 'entry_id'")
        pooled = entry.get("pooled_latent")
        if not isinstance(pooled, list) or not pooled:
            raise ValueError(f"Entry {entry_id!r} requires non-empty 'pooled_latent'")
        pooled_norm = l2_normalize(pooled, label=f"entry[{entry_id}].pooled_latent")
        if self._entries and len(pooled_norm) != self.latent_dim:
            raise ValueError(
                f"Entry {entry_id!r} pooled_latent dim {len(pooled_norm)} != index latent_dim {self.latent_dim}"
            )
        if not self._entries:
            self.latent_dim = len(pooled_norm)

        aligned_desc = entry.get("aligned_description")
        aligned_desc_norm: list[float] | None = None
        if aligned_desc is not None:
            if not isinstance(aligned_desc, list) or not aligned_desc:
                raise ValueError(f"Entry {entry_id!r} aligned_description must be a non-empty list when set")
            if any(float(x) != 0.0 for x in aligned_desc):
                aligned_desc_norm = l2_normalize(aligned_desc, label=f"entry[{entry_id}].aligned_description")
            else:
                aligned_desc_norm = [0.0] * len(aligned_desc)

        clean: dict[str, Any] = {
            "entry_id": entry_id,
            "model_name": str(entry.get("model_name") or entry_id),
            "theta_model_id": str(entry.get("theta_model_id") or self.theta_model_id),
            "theta_backend": str(entry.get("theta_backend") or "unknown"),
            "checkpoint_sha256": str(entry.get("checkpoint_sha256") or ""),
            "base_model_sha256": str(entry.get("base_model_sha256") or ""),
            "latent_shape": list(entry.get("latent_shape") or [1, 1, len(pooled_norm)]),
            "pooled_latent": pooled_norm,
            "lape_source": str(entry.get("lape_source") or "unknown"),
            "lape_embedder": entry.get("lape_embedder"),
            "lape_bridge_sha256": entry.get("lape_bridge_sha256"),
            "description_text": str(entry.get("description_text") or ""),
            "description_embedder": entry.get("description_embedder"),
            "description_bridge_sha256": entry.get("description_bridge_sha256"),
            "aligned_description": aligned_desc_norm,
            "wsi_patch_path": entry.get("wsi_patch_path"),
            "wsi_patch_sha256": entry.get("wsi_patch_sha256"),
            "metadata": dict(entry.get("metadata") or {}),
        }
        self._entries[entry_id] = clean
        return clean

    def get(self, entry_id: str) -> dict[str, Any]:
        if entry_id not in self._entries:
            raise KeyError(f"ThetaLatentIndex entry {entry_id!r} not found")
        return self._entries[entry_id]

    def entries(self) -> list[dict[str, Any]]:
        return [self._entries[k] for k in sorted(self._entries.keys())]

    def search(
        self,
        *,
        query_latent: Sequence[float] | None = None,
        query_description_vec: Sequence[float] | None = None,
        latent_weight: float = 0.5,
        theta_model_id: str | None = None,
        base_model_sha256: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if query_latent is None and query_description_vec is None:
            raise ValueError("Provide query_latent, query_description_vec, or both")
        if not (0.0 <= latent_weight <= 1.0):
            raise ValueError(f"latent_weight must be in [0, 1] (got {latent_weight})")
        q_lat = l2_normalize(query_latent, label="query_latent") if query_latent is not None else None
        q_desc = (
            l2_normalize(query_description_vec, label="query_description_vec")
            if (query_description_vec is not None and any(float(x) != 0.0 for x in query_description_vec))
            else None
        )
        if q_lat is None and q_desc is None:
            raise ValueError("Effective query vector is zero/empty (null description cannot rank without query_latent)")

        scored: list[dict[str, Any]] = []
        for entry in self._entries.values():
            if theta_model_id and entry["theta_model_id"] != theta_model_id:
                continue
            if base_model_sha256 and entry["base_model_sha256"] != base_model_sha256:
                continue

            lat_cos: float | None = None
            desc_cos: float | None = None
            if q_lat is not None and len(entry["pooled_latent"]) == len(q_lat):
                lat_cos = cosine_similarity(q_lat, entry["pooled_latent"])
            if (
                q_desc is not None
                and entry.get("aligned_description") is not None
                and len(entry["aligned_description"]) == len(q_desc)
                and any(float(x) != 0.0 for x in entry["aligned_description"])
            ):
                desc_cos = cosine_similarity(q_desc, entry["aligned_description"])

            if lat_cos is not None and desc_cos is not None:
                score = latent_weight * lat_cos + (1.0 - latent_weight) * desc_cos
                match_mode = "hybrid"
            elif lat_cos is not None:
                score = lat_cos
                match_mode = "latent_only"
            elif desc_cos is not None:
                score = desc_cos
                match_mode = "description_only"
            else:
                continue

            scored.append(
                {
                    "entry_id": entry["entry_id"],
                    "model_name": entry["model_name"],
                    "theta_model_id": entry["theta_model_id"],
                    "theta_backend": entry["theta_backend"],
                    "score": round(score, 6),
                    "match_mode": match_mode,
                    "latent_cosine": round(lat_cos, 6) if lat_cos is not None else None,
                    "description_cosine": round(desc_cos, 6) if desc_cos is not None else None,
                    "checkpoint_sha256": entry["checkpoint_sha256"],
                    "base_model_sha256": entry["base_model_sha256"],
                    "lape_source": entry["lape_source"],
                    "lape_embedder": entry["lape_embedder"],
                    "description_text": entry["description_text"],
                    "description_embedder": entry["description_embedder"],
                    "description_bridge_sha256": entry["description_bridge_sha256"],
                    "wsi_patch_path": entry["wsi_patch_path"],
                    "wsi_patch_sha256": entry["wsi_patch_sha256"],
                    "metadata": entry["metadata"],
                }
            )
        scored.sort(key=lambda r: (-float(r["score"]), r["entry_id"]))
        return scored[: max(1, int(top_k))]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": THETA_LATENT_INDEX_FORMAT,
            "theta_model_id": self.theta_model_id,
            "target_space": self.target_space,
            "latent_dim": self.latent_dim,
            "entries": self.entries(),
            "weights_committed_to_git": False,
            "raw_tensors_embedded": False,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ThetaLatentIndex":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("format") != THETA_LATENT_INDEX_FORMAT:
            raise ValueError(f"Expected format={THETA_LATENT_INDEX_FORMAT!r}, got {doc.get('format')!r}")
        return cls(
            theta_model_id=str(doc.get("theta_model_id") or "theta-200m-npu"),
            latent_dim=int(doc.get("latent_dim") or 128),
            target_space=str(doc.get("target_space") or THETA_TARGET_SPACE),
            entries=doc.get("entries") or [],
        )


def evaluate_patch_promotion_gate(eval_metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    """Apply the DataGoblin KEEP_ON / LEAVE_OFF gate: improve cleared pick without worsening abstain."""
    if not eval_metrics:
        return {
            "verdict": "INSUFFICIENT_EVAL",
            "recommend_activate": False,
            "reason": "No cleared_pick + twin_abstain comparison metrics supplied; keep patch off by default.",
        }
    base_pick = eval_metrics.get("baseline_cleared_pick_acc")
    patch_pick = eval_metrics.get("patch_cleared_pick_acc")
    base_abstain = eval_metrics.get("baseline_twin_abstain_acc")
    patch_abstain = eval_metrics.get("patch_twin_abstain_acc")
    if any(v is None for v in (base_pick, patch_pick, base_abstain, patch_abstain)):
        return {
            "verdict": "INSUFFICIENT_EVAL",
            "recommend_activate": False,
            "reason": "Missing one or more required metrics (baseline/patch cleared_pick_acc & twin_abstain_acc).",
        }
    pick_delta = float(patch_pick) - float(base_pick)
    abstain_delta = float(patch_abstain) - float(base_abstain)
    if pick_delta > 0.0 and abstain_delta >= 0.0:
        return {
            "verdict": "KEEP_ON",
            "recommend_activate": True,
            "cleared_pick_delta": round(pick_delta, 6),
            "twin_abstain_delta": round(abstain_delta, 6),
            "reason": "Approved patch improves cleared_pick without worsening twin_abstain.",
        }
    return {
        "verdict": "LEAVE_OFF",
        "recommend_activate": False,
        "cleared_pick_delta": round(pick_delta, 6),
        "twin_abstain_delta": round(abstain_delta, 6),
        "reason": "Patch failed to improve cleared_pick without worsening twin_abstain; leave off.",
    }


def audit_theta_candidate_with_wsi(
    *,
    theta_entry: Mapping[str, Any] | None = None,
    patch_path: str | Path | None = None,
    alignment_bridge_path: str | Path | None = None,
    expected_model_shas: Sequence[str] | str | None = None,
    approved_patch_sha256s: Sequence[str] | str | None = None,
    require_approval: bool = True,
    eval_metrics: Mapping[str, Any] | None = None,
    wsi_mcp_call: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    wsi_model_dir: str | None = None,
    budget_chars: int = 8192,
    repo: str = "MCPApps",
    commit_sha: str = "external",
    revision: str = "theta-wsi-v1",
) -> dict[str, Any]:
    """Bridge a Theta candidate + optional alignment bridge into WSI audit + PocketTl0n provenance.

    Always keeps auto-activation OFF and evaluates explicit publisher trust (`approved_patch_sha256s`)
    separately from byte/base-model SHA-256 verification.
    """
    evidence_items: list[tuple[str, Any]] = []
    registry_entries: list[dict[str, Any]] = []
    corpus_records: list[dict[str, Any]] = []
    corpus_claims: list[dict[str, Any]] = []

    if theta_entry is not None:
        compact_entry = {k: v for k, v in theta_entry.items() if k not in ("pooled_latent", "aligned_description")}
        evidence_items.append(("theta:candidate_entry", compact_entry))

    bridge_manifest: dict[str, Any] | None = None
    if alignment_bridge_path is not None:
        bridge_manifest = inspect_artifact(alignment_bridge_path)
        evidence_items.append(("theta:alignment_bridge", bridge_manifest))
        reg = build_handoff_external_registry_entry(bridge_manifest)
        violations = validate_wsi_handoff_registry(reg)
        if violations:
            raise ValueError(f"Invalid alignment bridge handoff registry entry: {violations}")
        registry_entries.append(reg)
        exp = artifact_to_pockettl0n_evidence(bridge_manifest, repo=repo, commit_sha=commit_sha, revision=revision)
        corpus_records.extend(exp["records"])
        corpus_claims.extend(exp["claims"])

    eff_patch = patch_path or (theta_entry.get("wsi_patch_path") if theta_entry else None)
    patch_manifest: dict[str, Any] | None = None
    base_sha_ok = True
    trust_approved = False
    trust_error: str | None = None
    live_wsi_audit: dict[str, Any] | None = None

    if eff_patch is not None:
        patch_manifest = inspect_artifact(eff_patch)
        # Verify linked SHA-256 if theta_entry declared one
        declared_patch_sha = (theta_entry or {}).get("wsi_patch_sha256")
        if declared_patch_sha and str(declared_patch_sha).lower() != str(patch_manifest["file_sha256"]).lower():
            raise ValueError(
                f"Theta entry wsi_patch_sha256 mismatch: declared={declared_patch_sha} != actual={patch_manifest['file_sha256']}"
            )
        # Verify base model SHA-256 binding
        eff_model_shas = expected_model_shas
        if not eff_model_shas and theta_entry and theta_entry.get("base_model_sha256"):
            eff_model_shas = [str(theta_entry["base_model_sha256"])]
        verify_artifact_model_shas(patch_manifest, eff_model_shas)
        base_sha_ok = True

        # Fail-closed publisher trust check (captured in receipt rather than silently activating)
        try:
            verify_artifact_approved(
                patch_manifest,
                approved_patch_sha256s,
                require_approval=require_approval,
            )
            trust_approved = bool(approved_patch_sha256s)
        except ValueError as exc:
            trust_approved = False
            trust_error = str(exc)

        evidence_items.append(("wsi:patch_manifest", patch_manifest))
        reg = build_handoff_external_registry_entry(patch_manifest)
        violations = validate_wsi_handoff_registry(reg)
        if violations:
            raise ValueError(f"Invalid patch handoff registry entry: {violations}")
        registry_entries.append(reg)
        exp = artifact_to_pockettl0n_evidence(patch_manifest, repo=repo, commit_sha=commit_sha, revision=revision)
        corpus_records.extend(exp["records"])
        corpus_claims.extend(exp["claims"])

        if wsi_mcp_call is not None and wsi_model_dir:
            live_wsi_audit = wsi_mcp_call(
                "wsi_audit_moipatch",
                {"model_dir": wsi_model_dir, "patch_path": str(eff_patch)},
            )
            evidence_items.append(("wsi_mcp:wsi_audit_moipatch", live_wsi_audit))

    gate = evaluate_patch_promotion_gate(eval_metrics)
    auto_activate_allowed = False  # Strictly OFF by policy
    eligible_for_explicit_activation = bool(
        patch_manifest is not None
        and base_sha_ok
        and trust_approved
        and gate["recommend_activate"]
        and (live_wsi_audit is None or (live_wsi_audit.get("fingerprint_ok", True) and live_wsi_audit.get("restore_exact_ok", True)))
    )

    audit_receipt = {
        "format": THETA_WSI_AUDIT_FORMAT,
        "theta_entry_id": (theta_entry or {}).get("entry_id"),
        "theta_model_id": (theta_entry or {}).get("theta_model_id"),
        "alignment_bridge_sha256": bridge_manifest.get("bridge_sha256") if bridge_manifest else (theta_entry or {}).get("description_bridge_sha256"),
        "patch_name": patch_manifest.get("name") if patch_manifest else None,
        "patch_file_sha256": patch_manifest.get("file_sha256") if patch_manifest else None,
        "base_sha_ok": base_sha_ok,
        "trust_approved": trust_approved,
        "trust_error": trust_error,
        "auto_activate": auto_activate_allowed,
        "promotion_gate": gate,
        "eligible_for_explicit_activation": eligible_for_explicit_activation,
        "live_wsi_audit": live_wsi_audit,
        "weights_committed_to_git": False,
        "raw_tensors_embedded": False,
    }
    evidence_items.append(("theta_wsi:audit_receipt", audit_receipt))
    packet_text, packet_meta = build_untrusted_wsi_evidence_packet(evidence_items, budget_chars=budget_chars)

    return {
        "audit_receipt": audit_receipt,
        "bridge_manifest": bridge_manifest,
        "patch_manifest": patch_manifest,
        "registry_entries": registry_entries,
        "corpus_records": corpus_records,
        "corpus_claims": corpus_claims,
        "evidence_packet": packet_text,
        "evidence_meta": packet_meta,
    }
