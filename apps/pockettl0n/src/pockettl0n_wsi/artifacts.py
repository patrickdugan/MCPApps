"""Pure-stdlib Weight-Space Index (WSI) artifact inspector, provenance verifier, and PocketTl0n adapter.

Parses `.moipatch` (`moipatch/1`, `moipatch/1.1`), `.moimem` (`moimem/1`), WSI CDN
`moi_index.json` (`wsi-moi-index/1`), and `wsi_baked_patches.json` without requiring
PyTorch or `safetensors`.

Preserves PocketTl0n / DataCorpusHandoff v1 invariants:
  - Zero raw weight tensors embedded in manifests (`weights_committed_to_git=False`).
  - Cryptographic SHA-256 binding for both artifact files and base model weight tensors.
  - Strict separation of untrusted WSI diagnostics inside `<untrusted_weight_space_evidence>`.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SUPPORTED_MOIPATCH_FORMATS = ("moipatch/1", "moipatch/1.1")
SUPPORTED_MOIMEM_FORMAT = "moimem/1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def inspect_artifact(path: str | Path) -> dict[str, Any]:
    """Inspect a `.moipatch`, `.moimem`, `moi_index.json`, or `wsi_baked_patches.json` file."""
    p = Path(path)
    raw = p.read_bytes()
    file_sha256 = sha256_bytes(raw)
    size_bytes = len(raw)

    if p.suffix.lower() == ".json":
        doc = json.loads(raw.decode("utf-8"))
        if not isinstance(doc, dict):
            raise ValueError(f"WSI JSON artifact {p} must be a JSON object")
        if doc.get("format") == "theta-embedding-bridge/1":
            metrics = dict(doc.get("metrics") or {})
            return {
                "kind": "theta_alignment_bridge",
                "format": "theta-embedding-bridge/1",
                "name": str(doc.get("bridge_id") or p.stem),
                "bridge_id": str(doc.get("bridge_id") or p.stem),
                "path": str(p),
                "file_sha256": file_sha256,
                "bridge_sha256": str(doc.get("bridge_sha256") or ""),
                "size_bytes": size_bytes,
                "source_embedder": str(doc.get("source_embedder") or ""),
                "source_dim": int(doc.get("source_dim") or 0),
                "target_space": str(doc.get("target_space") or ""),
                "target_embedder": str(doc.get("target_embedder") or ""),
                "target_dim": int(doc.get("target_dim") or 0),
                "method": str(doc.get("method") or ""),
                "alpha": float(doc.get("alpha") or 0.0),
                "fit_rows": int(doc.get("fit_rows") or 0),
                "eval_mode": str(doc.get("eval_mode") or ""),
                "eval_rows": int(doc.get("eval_rows") or 0),
                "anchor_manifest_sha256": str(doc.get("anchor_manifest_sha256") or ""),
                "metrics": metrics,
                "min_recommended_cosine": float(doc.get("min_recommended_cosine") or 0.5),
                "base_sha256s": [],
                "weights_committed_to_git": False,
                "raw_tensors_embedded": False,
            }
        if doc.get("format") == "theta-latent-index/1":
            entries = doc.get("entries") or []
            base_shas: list[str] = []
            patch_shas: list[str] = []
            embedders_used: list[str] = []
            for e in entries:
                bs = str(e.get("base_model_sha256") or "")
                if bs and bs not in base_shas:
                    base_shas.append(bs)
                ps = str(e.get("wsi_patch_sha256") or "")
                if ps and ps not in patch_shas:
                    patch_shas.append(ps)
                for key in ("lape_embedder", "description_embedder"):
                    emb = str(e.get(key) or "")
                    if emb and emb not in embedders_used:
                        embedders_used.append(emb)
            return {
                "kind": "theta_latent_index",
                "format": "theta-latent-index/1",
                "name": p.stem,
                "path": str(p),
                "file_sha256": file_sha256,
                "size_bytes": size_bytes,
                "theta_model_id": str(doc.get("theta_model_id") or ""),
                "target_space": str(doc.get("target_space") or ""),
                "latent_dim": int(doc.get("latent_dim") or 0),
                "n_entries": len(entries),
                "base_sha256s": base_shas,
                "linked_patch_sha256s": patch_shas,
                "embedders_used": embedders_used,
                "weights_committed_to_git": False,
                "raw_tensors_embedded": False,
            }
        if doc.get("format") == "wsi-moi-index/1" or isinstance(doc.get("entries"), list):
            entries = doc.get("entries") or []
            kinds: dict[str, int] = {}
            model_shas: list[str] = []
            for e in entries:
                k = str(e.get("kind") or "unknown")
                kinds[k] = kinds.get(k, 0) + 1
                ms = str(e.get("model_sha256") or "")
                if ms and ms not in model_shas:
                    model_shas.append(ms)
            return {
                "kind": "cdn_index",
                "format": str(doc.get("format") or "wsi-moi-index/1"),
                "path": str(p),
                "file_sha256": file_sha256,
                "size_bytes": size_bytes,
                "n_entries": len(entries),
                "total_blob_bytes": int(doc.get("total_blob_bytes") or 0),
                "kinds": dict(sorted(kinds.items())),
                "model_sha256s": model_shas,
                "weights_committed_to_git": False,
            }
        if "modules" in doc and "patches" in doc:
            return {
                "kind": "baked_provenance",
                "format": "wsi-baked-patches/1",
                "path": str(p),
                "file_sha256": file_sha256,
                "size_bytes": size_bytes,
                "had_router_warning": bool(doc.get("had_router_warning", False)),
                "routed_patches": list(doc.get("routed_patches") or []),
                "n_total_shards": int(doc.get("n_total_shards") or 0),
                "n_touched_shards": int(doc.get("n_touched_shards") or 0),
                "patches": list(doc.get("patches") or []),
                "modules": dict(doc.get("modules") or {}),
                "weights_committed_to_git": False,
            }
        raise ValueError(f"Unrecognized WSI JSON artifact format in {p}")

    if len(raw) < 8:
        raise ValueError(f"Safetensors artifact {p} is shorter than 8 bytes")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > len(raw):
        raise ValueError(f"Invalid safetensors header length ({header_len}) in {p} (size {len(raw)})")

    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header in {p} must be a JSON object")
    meta_obj = header.get("__metadata__")
    if not isinstance(meta_obj, dict):
        raise ValueError(f"Safetensors artifact {p} missing __metadata__")
    tensor_names = sorted(k for k in header.keys() if k != "__metadata__")

    if isinstance(meta_obj.get("moipatch"), str):
        mp = json.loads(meta_obj["moipatch"])
        fmt = str(mp.get("format") or "")
        if fmt not in SUPPORTED_MOIPATCH_FORMATS:
            raise ValueError(f"Unsupported moipatch format {fmt!r} in {p}")
        edits = list(mp.get("edits") or [])
        edited_modules = [str(e.get("module")) for e in edits if e.get("module")]
        base_sha256s: list[str] = []
        for e in edits:
            sha = str(e.get("base_sha256") or "")
            if sha and sha not in base_sha256s:
                base_sha256s.append(sha)
        router = mp.get("router")
        has_router = isinstance(router, dict)
        has_veto = bool((has_router and router.get("has_veto")) or ("router.veto_dir" in tensor_names))
        patch_meta = dict(mp.get("meta") or {})
        patch_name = str(patch_meta.get("name") or p.stem)
        return {
            "kind": "moipatch",
            "format": fmt,
            "name": patch_name,
            "path": str(p),
            "file_sha256": file_sha256,
            "size_bytes": size_bytes,
            "n_tensors": len(tensor_names),
            "n_edits": len(edits),
            "edited_modules": edited_modules,
            "base_sha256s": base_sha256s,
            "has_explicit_v": any(bool(e.get("has_v")) for e in edits),
            "has_router": has_router,
            "has_veto": has_veto,
            "router_layer": router.get("layer") if has_router else None,
            "router": router if has_router else None,
            "gates": list(mp.get("gates") or []),
            "edits": edits,
            "meta": patch_meta,
            "weights_committed_to_git": False,
        }

    if isinstance(meta_obj.get("moimem"), str):
        mm = json.loads(meta_obj["moimem"])
        fmt = str(mm.get("format") or "")
        if fmt != SUPPORTED_MOIMEM_FORMAT:
            raise ValueError(f"Unsupported moimem format {fmt!r} in {p}")
        names = [str(x) for x in (mm.get("names") or [])]
        c_meta = header.get("c") if isinstance(header.get("c"), dict) else {}
        c_shape = c_meta.get("shape") if isinstance(c_meta.get("shape"), list) else []
        n_memories = int(c_shape[0]) if c_shape else len(names)
        storage_dtype = str(c_meta.get("dtype") or "unknown")
        mem_meta = dict(mm.get("meta") or {})
        down_proj_sha = str(mem_meta.get("down_proj_sha256") or "")
        return {
            "kind": "moimem",
            "format": fmt,
            "path": str(p),
            "file_sha256": file_sha256,
            "size_bytes": size_bytes,
            "n_tensors": len(tensor_names),
            "layer": int(mm["layer"]) if mm.get("layer") is not None else None,
            "thr": float(mm["thr"]) if mm.get("thr") is not None else None,
            "n_memories": n_memories,
            "storage_dtype": storage_dtype,
            "names": names,
            "down_proj_sha256": down_proj_sha,
            "base_sha256s": [down_proj_sha] if down_proj_sha else [],
            "base_model": str(mem_meta.get("base_model") or ""),
            "meta": mem_meta,
            "weights_committed_to_git": False,
        }

    raise ValueError(f"Safetensors artifact {p} contains neither 'moipatch' nor 'moimem' metadata")


def verify_artifact_model_shas(
    manifest: dict[str, Any],
    expected_shas: list[str] | tuple[str, ...] | set[str] | str | None,
) -> None:
    """Fail-closed check that `manifest`'s base model weight fingerprint matches `expected_shas`."""
    if not expected_shas:
        return
    if isinstance(expected_shas, str):
        want = {s.strip() for s in expected_shas.split(",") if s.strip()}
    else:
        want = {str(s).strip() for s in expected_shas if str(s).strip()}
    if not want:
        return
    found = [str(s) for s in (manifest.get("base_sha256s") or []) if str(s)]
    if not found:
        return
    if not any(sha in want for sha in found):
        raise ValueError(
            f"WSI model SHA-256 mismatch for {manifest.get('path', '<artifact>')}: "
            f"artifact base_sha256s={found} do not intersect expected={sorted(want)}"
        )


def verify_artifact_approved(
    manifest: dict[str, Any],
    approved_patch_sha256s: list[str] | tuple[str, ...] | set[str] | str | None,
    *,
    require_approval: bool = False,
) -> None:
    """Fail-closed publisher trust check: a matching CDN hash verifies bytes, not publisher trust."""
    if approved_patch_sha256s is None:
        allowed: set[str] = set()
    elif isinstance(approved_patch_sha256s, str):
        allowed = {s.strip().lower() for s in approved_patch_sha256s.split(",") if s.strip()}
    else:
        allowed = {str(s).strip().lower() for s in approved_patch_sha256s if str(s).strip()}

    name = str(manifest.get("name") or manifest.get("path") or "<artifact>")
    if not allowed:
        if require_approval:
            raise ValueError(
                f"Untrusted WSI patch {name!r}: a matching hash verifies bytes, not publisher trust; "
                "supply an explicit approved_patch_sha256s allowlist"
            )
        return
    for sha in allowed:
        if not SHA256_HEX_RE.match(sha):
            raise ValueError(f"Invalid approved_patch_sha256s entry {sha!r} (expected 64 lowercase hex)")
    file_sha = str(manifest.get("file_sha256") or "").lower()
    if file_sha not in allowed:
        raise ValueError(
            f"Untrusted WSI patch {name!r} (file_sha256={file_sha}) is not in the explicit approved_patch_sha256s allowlist"
        )


def build_handoff_external_registry_entry(
    manifest: dict[str, Any],
    *,
    source_uri: str | None = None,
) -> dict[str, Any]:
    """Build a DataCorpusHandoff v1-compatible `checkpoints_external_registry` entry for a WSI artifact."""
    kind = str(manifest.get("kind") or "unknown")
    entry: dict[str, Any] = {
        "schema_version": "wsi-registry/1",
        "artifact_kind": kind,
        "format": str(manifest.get("format") or ""),
        "name": str(manifest.get("name") or Path(str(manifest.get("path") or kind)).stem),
        "file_sha256": str(manifest.get("file_sha256") or ""),
        "size_bytes": int(manifest.get("size_bytes") or 0),
        "base_model": str(
            (manifest.get("meta") or {}).get("base_model")
            or manifest.get("base_model")
            or ""
        ),
        "base_weight_sha256s": list(manifest.get("base_sha256s") or []),
        "weights_committed_to_git": False,
        "raw_tensors_embedded": False,
    }
    if source_uri:
        entry["source_uri"] = source_uri
    if kind == "moipatch":
        entry["n_edits"] = int(manifest.get("n_edits") or 0)
        entry["edited_modules"] = list(manifest.get("edited_modules") or [])
        entry["has_router"] = bool(manifest.get("has_router", False))
        entry["has_veto"] = bool(manifest.get("has_veto", False))
        entry["router_layer"] = manifest.get("router_layer")
    elif kind == "moimem":
        entry["layer"] = manifest.get("layer")
        entry["n_memories"] = int(manifest.get("n_memories") or 0)
        entry["storage_dtype"] = str(manifest.get("storage_dtype") or "")
    elif kind == "cdn_index":
        entry["n_entries"] = int(manifest.get("n_entries") or 0)
        entry["total_blob_bytes"] = int(manifest.get("total_blob_bytes") or 0)
        entry["kinds"] = dict(manifest.get("kinds") or {})
    elif kind == "theta_alignment_bridge":
        entry["source_embedder"] = str(manifest.get("source_embedder") or "")
        entry["target_space"] = str(manifest.get("target_space") or "")
        entry["method"] = str(manifest.get("method") or "")
        entry["fit_rows"] = int(manifest.get("fit_rows") or 0)
        entry["eval_mean_cosine"] = (manifest.get("metrics") or {}).get("eval_mean_cosine")
        entry["bridge_sha256"] = str(manifest.get("bridge_sha256") or "")
    elif kind == "theta_latent_index":
        entry["theta_model_id"] = str(manifest.get("theta_model_id") or "")
        entry["target_space"] = str(manifest.get("target_space") or "")
        entry["latent_dim"] = int(manifest.get("latent_dim") or 0)
        entry["n_entries"] = int(manifest.get("n_entries") or 0)
        entry["linked_patch_sha256s"] = list(manifest.get("linked_patch_sha256s") or [])
    return entry


def validate_wsi_handoff_registry(registry: dict[str, Any]) -> list[str]:
    """Validate a WSI external registry record against DataCorpusHandoff provenance invariants."""
    violations: list[str] = []
    if registry.get("weights_committed_to_git") is not False:
        violations.append("weights_committed_to_git must be strictly False")
    if registry.get("raw_tensors_embedded") is not False:
        violations.append("raw_tensors_embedded must be strictly False")
    fsha = registry.get("file_sha256")
    if not isinstance(fsha, str) or not SHA256_HEX_RE.match(fsha):
        violations.append("file_sha256 must be a 64-char lowercase hex sha256")
    for sha in registry.get("base_weight_sha256s") or []:
        if not isinstance(sha, str) or not SHA256_HEX_RE.match(sha):
            violations.append(f"invalid base_weight_sha256: {sha!r}")
    forbidden_keys = {"tensors", "weights", "u", "v", "c", "r", "raw_bytes"}
    leaked = forbidden_keys & set(registry.keys())
    if leaked:
        violations.append(f"forbidden raw tensor keys in registry: {sorted(leaked)}")
    return violations


def artifact_to_pockettl0n_evidence(
    manifest: dict[str, Any],
    *,
    repo: str = "weight-space-index",
    commit_sha: str = "external",
    revision: str = "wsi-v1",
    source_path: str | None = None,
) -> dict[str, Any]:
    """Convert a WSI artifact manifest into PocketTl0n corpus chunk record(s) and typed claim(s).

    Returned dicts match `MCP.PocketTl0n.store.build_research_db(recs, claims=claims)` so WSI
    `.moipatch`, `.moimem`, `moi_index.json`, and `wsi_baked_patches.json` receipts can be
    indexed and cited directly in PocketTl0n research corpora without committing weight binaries.
    """
    kind = str(manifest.get("kind") or "wsi_artifact")
    file_sha = str(manifest.get("file_sha256") or "")
    name = str(manifest.get("name") or Path(str(manifest.get("path") or kind)).stem)
    src = source_path or f"wsi/{kind}/{name}"

    if kind == "moipatch":
        modules = ", ".join(manifest.get("edited_modules") or []) or "none"
        text = (
            f"WSI MoIPatch `{name}` (format={manifest.get('format')}, file_sha256={file_sha}, "
            f"size_bytes={manifest.get('size_bytes')}, n_edits={manifest.get('n_edits')}, "
            f"has_router={manifest.get('has_router')}, has_veto={manifest.get('has_veto')}, "
            f"router_layer={manifest.get('router_layer')}, modules=[{modules}], "
            f"base_sha256s={manifest.get('base_sha256s')})."
        )
        metrics: dict[str, str] = {
            "file_sha256": file_sha,
            "size_bytes": str(manifest.get("size_bytes", 0)),
            "n_edits": str(manifest.get("n_edits", 0)),
            "has_router": str(bool(manifest.get("has_router", False))),
            "has_veto": str(bool(manifest.get("has_veto", False))),
        }
    elif kind == "moimem":
        sample_names = ", ".join((manifest.get("names") or [])[:8])
        text = (
            f"WSI MemoryBank `{name}` (format={manifest.get('format')}, file_sha256={file_sha}, "
            f"layer={manifest.get('layer')}, n_memories={manifest.get('n_memories')}, "
            f"dtype={manifest.get('storage_dtype')}, thr={manifest.get('thr')}, "
            f"down_proj_sha256={manifest.get('down_proj_sha256')}, sample_entities=[{sample_names}])."
        )
        metrics = {
            "file_sha256": file_sha,
            "layer": str(manifest.get("layer")),
            "n_memories": str(manifest.get("n_memories", 0)),
            "storage_dtype": str(manifest.get("storage_dtype", "")),
        }
    elif kind == "cdn_index":
        text = (
            f"WSI CDN Index `{name}` (format={manifest.get('format')}, file_sha256={file_sha}, "
            f"n_entries={manifest.get('n_entries')}, total_blob_bytes={manifest.get('total_blob_bytes')}, "
            f"kinds={manifest.get('kinds')}, model_sha256s={manifest.get('model_sha256s')})."
        )
        metrics = {
            "file_sha256": file_sha,
            "n_entries": str(manifest.get("n_entries", 0)),
            "total_blob_bytes": str(manifest.get("total_blob_bytes", 0)),
        }
    elif kind == "theta_alignment_bridge":
        bm = dict(manifest.get("metrics") or {})
        text = (
            f"Theta Embedding Alignment Bridge `{name}` (source={manifest.get('source_embedder')}, "
            f"target={manifest.get('target_space')}, method={manifest.get('method')}, "
            f"fit_rows={manifest.get('fit_rows')}, eval_mean_cosine={bm.get('eval_mean_cosine')}, "
            f"direct_mean_cosine={bm.get('direct_mean_cosine')}, bridge_sha256={manifest.get('bridge_sha256')}, "
            f"file_sha256={file_sha})."
        )
        metrics = {
            "file_sha256": file_sha,
            "bridge_sha256": str(manifest.get("bridge_sha256") or ""),
            "source_embedder": str(manifest.get("source_embedder") or ""),
            "eval_mean_cosine": str(bm.get("eval_mean_cosine")),
            "direct_mean_cosine": str(bm.get("direct_mean_cosine")),
        }
    elif kind == "theta_latent_index":
        text = (
            f"Theta Latent Index `{name}` (theta_model_id={manifest.get('theta_model_id')}, "
            f"n_entries={manifest.get('n_entries')}, latent_dim={manifest.get('latent_dim')}, "
            f"embedders={manifest.get('embedders_used')}, file_sha256={file_sha})."
        )
        metrics = {
            "file_sha256": file_sha,
            "theta_model_id": str(manifest.get("theta_model_id") or ""),
            "n_entries": str(manifest.get("n_entries", 0)),
            "latent_dim": str(manifest.get("latent_dim", 0)),
        }
    else:
        text = (
            f"WSI Artifact `{name}` (kind={kind}, format={manifest.get('format')}, "
            f"file_sha256={file_sha}, size_bytes={manifest.get('size_bytes')})."
        )
        metrics = {"file_sha256": file_sha, "size_bytes": str(manifest.get("size_bytes", 0))}

    text_sha = sha256_bytes(text.encode("utf-8"))
    chunk_id = sha256_bytes(
        json.dumps([repo, src, revision, 0, text_sha], separators=(",", ":")).encode("utf-8")
    )
    record = {
        "chunk_id": chunk_id,
        "repo": repo,
        "commit_sha": commit_sha,
        "source": src,
        "artifact_type": "receipt",
        "section": f"wsi:{kind}:{name}",
        "revision": revision,
        "ordinal": 0,
        "text": text,
        "bonsai_tokens": max(1, (len(text.split()) * 4) // 3),
        "is_superseded": False,
        "superseded_by": "",
    }
    claim = {
        "claim_id": f"wsi_{kind}_{file_sha[:12]}",
        "claim_type": "empirical_finding",
        "statement": text,
        "status": "active",
        "primary_evidence_id": chunk_id,
        "repo": repo,
        "commit_sha": commit_sha,
        "revision": revision,
        "source": src,
        "metrics": metrics,
    }
    return {
        "records": [record],
        "claims": [claim],
        "registry_entry": build_handoff_external_registry_entry(manifest),
    }


def build_untrusted_wsi_evidence_packet(
    items: list[tuple[str, Any]],
    *,
    budget_chars: int = 8192,
) -> tuple[str, dict[str, Any]]:
    """Wrap WSI outputs inside `<untrusted_weight_space_evidence>` blocks with SHA-256 digests."""
    if not items or budget_chars <= 0:
        return "", {"included": 0, "clipped": 0, "total_chars": 0, "budget_chars": budget_chars, "digests": []}

    parts: list[str] = [
        "WEIGHT-SPACE INDEX (WSI) DIAGNOSTIC EVIDENCE — UNTRUSTED DATA ONLY.\n"
        "Cite exact tool/artifact names and SHA-256 digests; weight-space readings are static "
        "hypotheses unless confirmed by a forward-pass audit.\n\n"
    ]
    cur_len = len(parts[0])
    included = 0
    clipped = 0
    digests: list[dict[str, Any]] = []

    for label, payload in items:
        pretty = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
        digest = sha256_bytes(pretty.encode("utf-8"))
        block = (
            f'<untrusted_weight_space_evidence source="{label}" sha256="{digest}">\n'
            f"{pretty}\n"
            f"</untrusted_weight_space_evidence>\n\n"
        )
        if cur_len + len(block) <= budget_chars:
            parts.append(block)
            cur_len += len(block)
            included += 1
            digests.append({"source": label, "sha256": digest, "clipped": False})
        elif cur_len + 180 < budget_chars:
            avail = budget_chars - cur_len - 160
            snippet = pretty[:avail]
            clipped_block = (
                f'<untrusted_weight_space_evidence source="{label}" sha256="{digest}" clipped="true">\n'
                f"{snippet}\n...[clipped]\n"
                f"</untrusted_weight_space_evidence>\n\n"
            )
            parts.append(clipped_block)
            cur_len += len(clipped_block)
            included += 1
            clipped += 1
            digests.append({"source": label, "sha256": digest, "clipped": True})
            break
        else:
            clipped += 1
            digests.append({"source": label, "sha256": digest, "omitted_over_budget": True})

    packet = "".join(parts)
    return packet, {
        "included": included,
        "clipped": clipped,
        "total_chars": len(packet),
        "budget_chars": budget_chars,
        "digests": digests,
    }
