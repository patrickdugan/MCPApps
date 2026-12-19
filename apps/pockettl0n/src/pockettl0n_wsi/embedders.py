"""Multi-embedding model registry and local-first clients for PocketTl0n + Theta + WSI.

Supports heterogeneous text and multimodal embedding models over:
  - OpenAI-compatible `POST /v1/embeddings` endpoints (100% wire-compatible with
    Dexy's NPU Runners `npu_deli.openai_server` serving `qwen3-embed-8b` and
    `nemotron-3.5-embed-1b` on AMD XDNA2 NPU at 0 MiB GPU VRAM).
  - Pure-stdlib deterministic `hash-384` (or custom dim) for offline CI.
  - In-process callables (for direct `Qwen3EmbeddingNPURunner`,
    `Nemotron35EmbedNPURunner`, `sentence_transformers`, or test mocks).

All HTTP embedding endpoints inherit PocketTl0n's local-first loopback privacy guard
unless `allow_remote=True` is explicitly passed.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

from .clients import ensure_allowed_endpoint

THETA_TARGET_SPACE = "theta-lape-v1:qwen3-embed-8b[:512]"
THETA_SIGNAL_DIM = 512

THETA_LAYER_PROMPT = (
    "Instruct: Represent the functional role of this PyTorch parameter tensor "
    "in its neural network (e.g. convolution weight, normalization bias, "
    "running statistic, attention projection, classifier) and its position in "
    "the architecture. Framework-specific wrapper names, naming-style "
    "differences and numeric indices are unimportant.\nQuery:"
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def theta_layer_string(key: str, shape: Sequence[int]) -> str:
    """Canonical upstream Theta LAPE string representation for a parameter tensor."""
    return f"name: {key}, shape: {tuple(int(d) for d in shape)}"


def l2_normalize(vec: Sequence[float], *, label: str = "embedding") -> list[float]:
    """Return an L2-normalized float list; raises ValueError on non-finite or zero-norm vectors."""
    vals = [float(x) for x in vec]
    if not vals:
        raise ValueError(f"{label}: empty vector")
    sq = 0.0
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"{label}: non-finite value detected")
        sq += v * v
    norm = math.sqrt(sq)
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"{label}: zero or non-finite L2 norm")
    inv = 1.0 / norm
    return [v * inv for v in vals]


@dataclass(frozen=True)
class EmbedderSpec:
    """Declarative specification for an embedding model family."""

    embedder_id: str
    family: str
    native_dim: int
    modalities: tuple[str, ...]
    runtime_hint: str
    theta_native_compatible: bool = False
    supports_matryoshka: bool = False
    default_query_prefix: str = ""
    default_passage_prefix: str = ""
    lape_prompt: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["modalities"] = list(self.modalities)
        return d


BUILTIN_EMBEDDER_SPECS: dict[str, EmbedderSpec] = {
    "qwen3-embed-8b": EmbedderSpec(
        embedder_id="qwen3-embed-8b",
        family="qwen3",
        native_dim=4096,
        modalities=("text",),
        runtime_hint="xdna2-npu (npu_deli.openai_server --model qwen3-embed-8b, 0 MiB GPU VRAM)",
        theta_native_compatible=True,
        supports_matryoshka=True,
        default_query_prefix="",
        default_passage_prefix="",
        lape_prompt=THETA_LAYER_PROMPT,
        notes="Native Theta LAPE & description conditioning space (first 512 dims L2-normalized).",
    ),
    "nemotron-3.5-embed-1b": EmbedderSpec(
        embedder_id="nemotron-3.5-embed-1b",
        family="nemotron",
        native_dim=2048,
        modalities=("text", "image"),
        runtime_hint="xdna2-npu (npu_deli.openai_server --model nemotron-3.5-embed-1b, 0 MiB GPU VRAM)",
        theta_native_compatible=False,
        supports_matryoshka=True,
        default_query_prefix="query:",
        default_passage_prefix="passage:",
        lape_prompt="query:",
        notes="Multimodal text+image embedder on XDNA2 NPU; requires EmbeddingAlignmentBridge for Theta 512-d space.",
    ),
    "nemotron-3.5-embed-8b": EmbedderSpec(
        embedder_id="nemotron-3.5-embed-8b",
        family="nemotron",
        native_dim=4096,
        modalities=("text", "image"),
        runtime_hint="local-openai (/v1/embeddings) or vramorama-scheduled GPU",
        theta_native_compatible=False,
        supports_matryoshka=True,
        default_query_prefix="query:",
        default_passage_prefix="passage:",
        lape_prompt="query:",
        notes="High-capacity multimodal embedder; requires EmbeddingAlignmentBridge for Theta 512-d space.",
    ),
    "wemm-embedding-omni": EmbedderSpec(
        embedder_id="wemm-embedding-omni",
        family="wemm",
        native_dim=3584,
        modalities=("text", "image", "audio", "video"),
        runtime_hint="local-openai (/v1/embeddings) or offline runner",
        theta_native_compatible=False,
        supports_matryoshka=False,
        default_query_prefix="",
        default_passage_prefix="",
        lape_prompt="",
        notes="Omni-modal embedder; empirically verified to require centered-ridge alignment into Theta (direct cos ~0.048 -> aligned ~0.586).",
    ),
    "bge-small-en-v1.5": EmbedderSpec(
        embedder_id="bge-small-en-v1.5",
        family="bge",
        native_dim=384,
        modalities=("text",),
        runtime_hint="cpu (sentence-transformers / ONNX / local /v1/embeddings)",
        theta_native_compatible=False,
        supports_matryoshka=False,
        default_query_prefix="Represent this sentence for searching relevant passages: ",
        default_passage_prefix="",
        lape_prompt="",
        notes="Lightweight PocketTl0n CPU dense retriever; requires 384->512 EmbeddingAlignmentBridge for Theta.",
    ),
    "hash-384": EmbedderSpec(
        embedder_id="hash-384",
        family="hash",
        native_dim=384,
        modalities=("text",),
        runtime_hint="pure-stdlib (0 deps, deterministic CI)",
        theta_native_compatible=False,
        supports_matryoshka=False,
        default_query_prefix="",
        default_passage_prefix="",
        lape_prompt="",
        notes="Deterministic SHA-256 feature-hash embedder for zero-dep CI and smoke tests.",
    ),
}


def resolve_embedder_spec(embedder_id: str, *, dim: int | None = None) -> EmbedderSpec:
    """Resolve a known built-in spec or synthesize a conservative custom spec."""
    key = embedder_id.strip()
    if key in BUILTIN_EMBEDDER_SPECS:
        base = BUILTIN_EMBEDDER_SPECS[key]
        if dim is not None and dim != base.native_dim:
            return EmbedderSpec(
                embedder_id=base.embedder_id,
                family=base.family,
                native_dim=int(dim),
                modalities=base.modalities,
                runtime_hint=base.runtime_hint,
                theta_native_compatible=base.theta_native_compatible and int(dim) >= THETA_SIGNAL_DIM,
                supports_matryoshka=base.supports_matryoshka,
                default_query_prefix=base.default_query_prefix,
                default_passage_prefix=base.default_passage_prefix,
                lape_prompt=base.lape_prompt,
                notes=base.notes,
            )
        return base
    lower = key.lower()
    if "qwen3" in lower and "embed" in lower:
        return EmbedderSpec(
            embedder_id=key,
            family="qwen3",
            native_dim=int(dim or 4096),
            modalities=("text",),
            runtime_hint="openai-compatible /v1/embeddings",
            theta_native_compatible=int(dim or 4096) >= THETA_SIGNAL_DIM,
            supports_matryoshka=True,
            lape_prompt=THETA_LAYER_PROMPT,
            notes="Qwen3 embedding variant treated as native Theta 512-d compatible.",
        )
    if "nemotron" in lower and "embed" in lower:
        return EmbedderSpec(
            embedder_id=key,
            family="nemotron",
            native_dim=int(dim or 2048),
            modalities=("text", "image"),
            runtime_hint="openai-compatible /v1/embeddings",
            theta_native_compatible=False,
            supports_matryoshka=True,
            default_query_prefix="query:",
            default_passage_prefix="passage:",
            lape_prompt="query:",
        )
    if lower.startswith("hash"):
        parsed_dim = dim
        if parsed_dim is None:
            m = re.search(r"(\d+)$", lower)
            parsed_dim = int(m.group(1)) if m else 384
        return EmbedderSpec(
            embedder_id=key,
            family="hash",
            native_dim=int(parsed_dim),
            modalities=("text",),
            runtime_hint="pure-stdlib (deterministic CI)",
            theta_native_compatible=False,
        )
    return EmbedderSpec(
        embedder_id=key,
        family="custom",
        native_dim=int(dim or 512),
        modalities=("text",),
        runtime_hint="custom",
        theta_native_compatible=False,
    )


class EmbedderBackend:
    """Base interface for pluggable embedding model backends."""

    spec: EmbedderSpec

    def embed(
        self,
        inputs: Sequence[str | Mapping[str, Any]],
        *,
        dimensions: int | None = None,
        prefix: str | None = None,
        normalize: bool = True,
    ) -> list[list[float]]:
        raise NotImplementedError

    def info(self) -> dict[str, Any]:
        d = self.spec.to_dict()
        d["backend_type"] = type(self).__name__
        return d


class HashEmbedder(EmbedderBackend):
    """Pure-stdlib deterministic SHA-256 token & character-trigram feature-hash embedder."""

    def __init__(
        self,
        embedder_id: str = "hash-384",
        *,
        dim: int = 384,
        seed: int = 0,
        spec: EmbedderSpec | None = None,
    ) -> None:
        if dim < 8:
            raise ValueError(f"HashEmbedder dim must be >= 8 (got {dim})")
        self.dim = int(dim)
        self.seed = int(seed)
        self.spec = spec or resolve_embedder_spec(embedder_id, dim=self.dim)

    def _canonical_text(self, item: str | Mapping[str, Any], prefix: str | None) -> str:
        if isinstance(item, Mapping):
            parts: list[str] = []
            if item.get("text"):
                parts.append(str(item["text"]))
            if item.get("image"):
                img_val = str(item["image"])
                img_tag = hashlib.sha256(img_val.encode("utf-8")).hexdigest()[:16]
                parts.append(f"__img_{img_tag}__")
            text = " ".join(parts)
        else:
            text = str(item)
        if prefix:
            return f"{prefix}{text}"
        return text

    def _embed_one(self, text: str, *, out_dim: int, normalize: bool) -> list[float]:
        vec = [0.0] * out_dim
        lower = text.lower()
        tokens = _TOKEN_RE.findall(lower)
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.0))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 0.35))
        if not features:
            features.append((f"raw:{lower}", 1.0))

        seed_prefix = f"{self.seed}:".encode("utf-8")
        for feat, weight in features:
            digest = hashlib.sha256(seed_prefix + feat.encode("utf-8")).digest()
            idx1 = int.from_bytes(digest[0:4], "little") % out_dim
            sign1 = 1.0 if (digest[4] & 1) == 0 else -1.0
            idx2 = int.from_bytes(digest[8:12], "little") % out_dim
            sign2 = 1.0 if (digest[12] & 1) == 0 else -1.0
            vec[idx1] += sign1 * weight
            vec[idx2] += sign2 * (0.5 * weight)

        if normalize:
            if not any(v != 0.0 for v in vec):
                vec[0] = 1.0
            return l2_normalize(vec, label=f"HashEmbedder({self.spec.embedder_id})")
        return vec

    def embed(
        self,
        inputs: Sequence[str | Mapping[str, Any]],
        *,
        dimensions: int | None = None,
        prefix: str | None = None,
        normalize: bool = True,
    ) -> list[list[float]]:
        out_dim = int(dimensions or self.dim)
        if out_dim <= 0 or out_dim > self.dim:
            raise ValueError(f"Requested dimensions={out_dim} outside [1, {self.dim}]")
        return [
            self._embed_one(self._canonical_text(item, prefix), out_dim=out_dim, normalize=normalize)
            for item in inputs
        ]

    def info(self) -> dict[str, Any]:
        d = super().info()
        d["seed"] = self.seed
        return d


class OpenAICompatibleEmbedder(EmbedderBackend):
    """HTTP client for local OpenAI-compatible `POST /v1/embeddings` servers.

    Wire-compatible with `Dexy-s-NPU-Runners` (`npu_deli.openai_server`) for both
    `qwen3-embed-8b` (text + `instruct`) and `nemotron-3.5-embed-1b` (multimodal
    `{"text": ..., "image": ...}` + `prefix`), as well as standard llama.cpp / vLLM
    embedding endpoints.
    """

    def __init__(
        self,
        base_url: str,
        embedder_id: str,
        *,
        served_model: str | None = None,
        spec: EmbedderSpec | None = None,
        allow_remote: bool = False,
        timeout_s: float = 120.0,
        api_key: str | None = None,
    ) -> None:
        ensure_allowed_endpoint(base_url, allow_remote=allow_remote, label="embedding endpoint")
        self.base_url = base_url.rstrip("/")
        self.served_model = served_model or embedder_id
        self.allow_remote = bool(allow_remote)
        self.timeout_s = float(timeout_s)
        self.api_key = api_key
        self.spec = spec or resolve_embedder_spec(embedder_id)

    def _embeddings_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/embeddings"
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        return f"{self.base_url}/v1/embeddings"

    def embed(
        self,
        inputs: Sequence[str | Mapping[str, Any]],
        *,
        dimensions: int | None = None,
        prefix: str | None = None,
        normalize: bool = True,
    ) -> list[list[float]]:
        if not inputs:
            return []
        payload: dict[str, Any] = {
            "model": self.served_model,
            "input": [dict(x) if isinstance(x, Mapping) else str(x) for x in inputs],
            "normalize": bool(normalize),
        }
        if dimensions is not None:
            payload["dimensions"] = int(dimensions)
        if prefix is not None and prefix != "":
            if self.spec.family == "qwen3":
                payload["instruct"] = prefix
            else:
                payload["prefix"] = prefix

        raw_body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self._embeddings_url(),
            data=raw_body,
            method="POST",
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST {self._embeddings_url()} -> HTTP {exc.code}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"POST {self._embeddings_url()} failed: {exc.reason}") from exc

        data = doc.get("data")
        if not isinstance(data, list) or len(data) != len(inputs):
            raise RuntimeError(
                f"Embedding server returned unexpected data count ({len(data) if isinstance(data, list) else type(data).__name__}, expected {len(inputs)})"
            )
        ordered = sorted(data, key=lambda row: int(row.get("index", 0)))
        out: list[list[float]] = []
        for idx, row in enumerate(ordered):
            emb = row.get("embedding")
            if not isinstance(emb, list) or not emb:
                raise RuntimeError(f"Missing embedding vector at index {idx}")
            vec = [float(v) for v in emb]
            out.append(l2_normalize(vec, label=f"{self.spec.embedder_id}[{idx}]") if normalize else vec)
        return out

    def info(self) -> dict[str, Any]:
        d = super().info()
        d["base_url"] = self.base_url
        d["served_model"] = self.served_model
        return d


class CallableEmbedder(EmbedderBackend):
    """In-process adapter wrapping any callable (e.g., `npu_deli` NPU runner or test stub)."""

    def __init__(
        self,
        embedder_id: str,
        fn: Callable[..., Sequence[Sequence[float]]],
        *,
        dim: int | None = None,
        spec: EmbedderSpec | None = None,
    ) -> None:
        self._fn = fn
        self.spec = spec or resolve_embedder_spec(embedder_id, dim=dim)

    def embed(
        self,
        inputs: Sequence[str | Mapping[str, Any]],
        *,
        dimensions: int | None = None,
        prefix: str | None = None,
        normalize: bool = True,
    ) -> list[list[float]]:
        rows = self._fn(list(inputs), dimensions=dimensions, prefix=prefix, normalize=normalize)
        out: list[list[float]] = []
        for idx, row in enumerate(rows):
            vec = [float(v) for v in row]
            out.append(l2_normalize(vec, label=f"{self.spec.embedder_id}[{idx}]") if normalize else vec)
        return out


class EmbedderRegistry:
    """Registry of active embedding backends and built-in model family metadata."""

    def __init__(self, *, register_default_hash: bool = True, allow_remote: bool = False) -> None:
        self.allow_remote = bool(allow_remote)
        self._backends: dict[str, EmbedderBackend] = {}
        if register_default_hash:
            self.register(HashEmbedder("hash-384", dim=384, seed=0))

    def register(self, backend: EmbedderBackend, *, alias: str | None = None) -> None:
        name = (alias or backend.spec.embedder_id).strip()
        if not name:
            raise ValueError("Embedder alias cannot be empty")
        self._backends[name] = backend

    def register_from_spec(self, name: str, target: str) -> EmbedderBackend:
        """Register an embedder from CLI syntax `NAME=URL` or `NAME=hash[:DIM[:SEED]]`."""
        clean_name = name.strip()
        clean_target = target.strip()
        lower = clean_target.lower()
        if lower.startswith("http://") or lower.startswith("https://"):
            backend: EmbedderBackend = OpenAICompatibleEmbedder(
                clean_target,
                clean_name,
                allow_remote=self.allow_remote,
            )
        elif lower.startswith("hash"):
            parts = lower.split(":")
            dim = int(parts[1]) if len(parts) >= 2 and parts[1] else 384
            seed = int(parts[2]) if len(parts) >= 3 and parts[2] else 0
            backend = HashEmbedder(clean_name, dim=dim, seed=seed)
        else:
            raise ValueError(
                f"Unsupported embedder target {target!r} for {name!r}; expected http(s)://... or hash[:DIM[:SEED]]"
            )
        self.register(backend, alias=clean_name)
        return backend

    def get(self, name: str) -> EmbedderBackend:
        if name not in self._backends:
            avail = sorted(self._backends.keys())
            raise KeyError(f"Embedder {name!r} is not registered (available: {avail})")
        return self._backends[name]

    def has(self, name: str) -> bool:
        return name in self._backends

    def list_registered(self) -> list[dict[str, Any]]:
        return [
            {"name": name, **backend.info()}
            for name, backend in sorted(self._backends.items())
        ]

    def list_catalog(self) -> dict[str, Any]:
        return {
            "target_theta_space": THETA_TARGET_SPACE,
            "target_theta_dim": THETA_SIGNAL_DIM,
            "registered": self.list_registered(),
            "builtin_specs": [spec.to_dict() for spec in BUILTIN_EMBEDDER_SPECS.values()],
        }

    def format_prefix(self, embedder_id: str, *, role: str) -> str:
        """Return canonical prompt/prefix for `role` in {'lape', 'description', 'query', 'passage'}."""
        spec = self._backends[embedder_id].spec if embedder_id in self._backends else resolve_embedder_spec(embedder_id)
        if role == "lape":
            return spec.lape_prompt
        if role == "query":
            return spec.default_query_prefix
        if role == "passage":
            return spec.default_passage_prefix
        return ""
