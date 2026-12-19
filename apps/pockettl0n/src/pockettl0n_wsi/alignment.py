"""Cross-embedder alignment bridges into Theta's 512-d `Qwen3-Embedding-8B[:512]` space.

Empirical motivation (`theta-compare-v1`):
  Passing unaligned foreign embeddings (e.g., `WeMM-Embedding-Omni`, `direct_cos=0.0477`)
  directly into Theta degrades functional RSE by -53.8% (`0.4186 -> 0.6437`), whereas a
  calibrated centered-ridge alignment bridge (`alpha=0.1`, `aligned_cos=0.5861`) restores
  parity (`0.4049`, +3.3% vs native Qwen3 control).

This module implements:
  - Pure-stdlib dual/primal centered-ridge alignment (`EmbeddingAlignmentBridge`, format
    `theta-embedding-bridge/1`) that runs in milliseconds even at 4096-d with zero third-party
    dependencies (automatically accelerated when `numpy` is installed, with optional
    `orthogonal_procrustes` when `numpy` is available and dims match).
  - Exact held-out or leave-one-out cross-validation cosine metrics + tamper-detecting SHA-256.
  - Fail-closed `project_to_theta_space(...)` router refusing unaligned or low-cosine foreign
    embedders unless an explicit null-description fallback is requested (description channel only).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .artifacts import sha256_bytes
from .embedders import (
    THETA_SIGNAL_DIM,
    THETA_TARGET_SPACE,
    l2_normalize,
    resolve_embedder_spec,
)

BRIDGE_FORMAT = "theta-embedding-bridge/1"
DEFAULT_MIN_DESCRIPTION_COSINE = 0.50
DEFAULT_MIN_LAPE_COSINE = 0.70

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # noqa: BLE001
    _np = None


class UnalignedEmbedderError(ValueError):
    """Raised when a non-Theta-native embedder lacks a verified alignment bridge."""


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError(f"Cosine dimension mismatch: {len(a)} vs {len(b)}")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        xf = float(x)
        yf = float(y)
        dot += xf * yf
        na += xf * xf
        nb += yf * yf
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def _solve_linear_system_pure(a_mat: list[list[float]], b_mat: list[list[float]]) -> list[list[float]]:
    """Solve A X = B for square positive-definite/well-conditioned A via Gauss-Jordan pivoting."""
    n = len(a_mat)
    m = len(b_mat[0]) if b_mat else 0
    aug = [list(a_mat[i]) + list(b_mat[i]) for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot = aug[pivot_row][col]
        if abs(pivot) < 1e-12:
            raise ValueError(f"Singular linear system during ridge fit at column {col}")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_p = 1.0 / aug[col][col]
        row_c = aug[col]
        for j in range(col, n + m):
            row_c[j] *= inv_p
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(col, n + m):
                row_r[j] -= factor * row_c[j]
    return [row[n:] for row in aug]


def _fit_centered_ridge_params(
    x_rows: Sequence[Sequence[float]],
    y_rows: Sequence[Sequence[float]],
    *,
    alpha: float,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Return (mu_x, mu_y, W[d_src x d_tgt]) minimizing ||(X-mu_x)W - (Y-mu_y)||_F^2 + alpha||W||_F^2."""
    n = len(x_rows)
    if n < 2:
        raise ValueError("Centered ridge alignment requires at least 2 anchor rows")
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError(f"Ridge alpha must be finite and > 0 (got {alpha})")
    d_src = len(x_rows[0])
    d_tgt = len(y_rows[0])

    if _np is not None:
        X = _np.asarray(x_rows, dtype=_np.float64)
        Y = _np.asarray(y_rows, dtype=_np.float64)
        mu_x = X.mean(axis=0)
        mu_y = Y.mean(axis=0)
        Xc = X - mu_x
        Yc = Y - mu_y
        if n <= d_src:
            gram = Xc @ Xc.T + alpha * _np.eye(n, dtype=_np.float64)
            dual = _np.linalg.solve(gram, Yc)
            W = Xc.T @ dual
        else:
            cov = Xc.T @ Xc + alpha * _np.eye(d_src, dtype=_np.float64)
            W = _np.linalg.solve(cov, Xc.T @ Yc)
        return mu_x.tolist(), mu_y.tolist(), W.tolist()

    # Pure-stdlib fallback (dual trick solves N x N when N <= d_src, O(N^3) instead of O(d_src^3))
    inv_n = 1.0 / float(n)
    mu_x = [sum(float(row[j]) for row in x_rows) * inv_n for j in range(d_src)]
    mu_y = [sum(float(row[j]) for row in y_rows) * inv_n for j in range(d_tgt)]
    Xc = [[float(row[j]) - mu_x[j] for j in range(d_src)] for row in x_rows]
    Yc = [[float(row[j]) - mu_y[j] for j in range(d_tgt)] for row in y_rows]

    if n <= d_src:
        gram = [[0.0] * n for _ in range(n)]
        for i in range(n):
            xi = Xc[i]
            for k in range(i, n):
                xk = Xc[k]
                val = sum(a * b for a, b in zip(xi, xk))
                if i == k:
                    val += alpha
                gram[i][k] = val
                gram[k][i] = val
        dual = _solve_linear_system_pure(gram, Yc)
        # W = Xc^T @ dual -> shape [d_src][d_tgt]
        W = [[0.0] * d_tgt for _ in range(d_src)]
        for i in range(n):
            xi = Xc[i]
            di = dual[i]
            for j in range(d_src):
                xij = xi[j]
                if xij == 0.0:
                    continue
                wj = W[j]
                for c in range(d_tgt):
                    wj[c] += xij * di[c]
        return mu_x, mu_y, W

    cov = [[0.0] * d_src for _ in range(d_src)]
    xty = [[0.0] * d_tgt for _ in range(d_src)]
    for i in range(n):
        xi = Xc[i]
        yi = Yc[i]
        for j in range(d_src):
            xij = xi[j]
            for k in range(j, d_src):
                cov[j][k] += xij * xi[k]
            for c in range(d_tgt):
                xty[j][c] += xij * yi[c]
    for j in range(d_src):
        cov[j][j] += alpha
        for k in range(j + 1, d_src):
            cov[k][j] = cov[j][k]
    W = _solve_linear_system_pure(cov, xty)
    return mu_x, mu_y, W


def _fit_procrustes_params(
    x_rows: Sequence[Sequence[float]],
    y_rows: Sequence[Sequence[float]],
) -> tuple[list[float], list[float], list[list[float]]]:
    """Fit centered orthogonal Procrustes map W = U V^T (requires NumPy and d_src == d_tgt)."""
    if _np is None:
        raise RuntimeError("orthogonal_procrustes requires numpy; use method='centered_ridge' for pure stdlib")
    X = _np.asarray(x_rows, dtype=_np.float64)
    Y = _np.asarray(y_rows, dtype=_np.float64)
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"orthogonal_procrustes requires source_dim == target_dim (got {X.shape[1]} vs {Y.shape[1]}); "
            "use method='centered_ridge' for cross-dimensional alignment"
        )
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    u, _, vt = _np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    W = u @ vt
    return mu_x.tolist(), mu_y.tolist(), W.tolist()


def _apply_linear_map(
    vec: Sequence[float],
    mu_x: Sequence[float],
    mu_y: Sequence[float],
    weights: Sequence[Sequence[float]],
) -> list[float]:
    if _np is not None:
        v = _np.asarray(vec, dtype=_np.float64) - _np.asarray(mu_x, dtype=_np.float64)
        out = v @ _np.asarray(weights, dtype=_np.float64) + _np.asarray(mu_y, dtype=_np.float64)
        return l2_normalize(out.tolist(), label="aligned_embedding")
    d_src = len(mu_x)
    d_tgt = len(mu_y)
    centered = [float(vec[j]) - float(mu_x[j]) for j in range(d_src)]
    out_list = [float(mu_y[c]) for c in range(d_tgt)]
    for j in range(d_src):
        cj = centered[j]
        if cj == 0.0:
            continue
        wj = weights[j]
        for c in range(d_tgt):
            out_list[c] += cj * float(wj[c])
    return l2_normalize(out_list, label="aligned_embedding")


def _compute_bridge_sha256(payload: Mapping[str, Any]) -> str:
    canonical = {
        "format": payload["format"],
        "bridge_id": payload["bridge_id"],
        "source_embedder": payload["source_embedder"],
        "source_dim": payload["source_dim"],
        "target_space": payload["target_space"],
        "target_embedder": payload["target_embedder"],
        "target_dim": payload["target_dim"],
        "method": payload["method"],
        "alpha": payload["alpha"],
        "anchor_manifest_sha256": payload["anchor_manifest_sha256"],
        "mu_x": payload["mu_x"],
        "mu_y": payload["mu_y"],
        "weights": payload["weights"],
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


@dataclass
class EmbeddingAlignmentBridge:
    """Calibrated, SHA-256-verified linear alignment bridge into Theta's 512-d conditioning space."""

    bridge_id: str
    source_embedder: str
    source_dim: int
    target_space: str
    target_embedder: str
    target_dim: int
    method: str
    alpha: float
    fit_rows: int
    eval_mode: str
    eval_rows: int
    anchor_manifest_sha256: str
    metrics: dict[str, Any]
    min_recommended_cosine: float
    mu_x: list[float]
    mu_y: list[float]
    weights: list[list[float]]
    bridge_sha256: str

    @property
    def eval_mean_cosine(self) -> float:
        return float(self.metrics.get("eval_mean_cosine", 0.0))

    @classmethod
    def fit(
        cls,
        *,
        source_embedder: str,
        source_vectors: Sequence[Sequence[float]],
        target_vectors: Sequence[Sequence[float]],
        anchor_ids: Sequence[str] | None = None,
        bridge_id: str | None = None,
        target_embedder: str = "qwen3-embed-8b",
        target_space: str = THETA_TARGET_SPACE,
        target_dim: int = THETA_SIGNAL_DIM,
        method: str = "centered_ridge",
        alpha: float = 0.1,
        eval_source_vectors: Sequence[Sequence[float]] | None = None,
        eval_target_vectors: Sequence[Sequence[float]] | None = None,
        min_recommended_cosine: float = DEFAULT_MIN_DESCRIPTION_COSINE,
        round_digits: int | None = 7,
    ) -> "EmbeddingAlignmentBridge":
        if len(source_vectors) != len(target_vectors):
            raise ValueError(
                f"source_vectors ({len(source_vectors)}) and target_vectors ({len(target_vectors)}) length mismatch"
            )
        n = len(source_vectors)
        if n < 2:
            raise ValueError("Alignment bridge fit requires at least 2 paired anchor vectors")
        if method not in ("centered_ridge", "orthogonal_procrustes"):
            raise ValueError(f"Unsupported alignment method {method!r}")

        x_norm = [l2_normalize(v, label=f"source[{i}]") for i, v in enumerate(source_vectors)]
        d_src = len(x_norm[0])
        if any(len(v) != d_src for v in x_norm):
            raise ValueError("Inconsistent source vector dimensions")

        y_norm: list[list[float]] = []
        for i, v in enumerate(target_vectors):
            if len(v) < target_dim:
                raise ValueError(f"target[{i}] dim {len(v)} < target_dim {target_dim}")
            y_norm.append(l2_normalize(v[:target_dim], label=f"target[{i}]"))

        if method == "centered_ridge":
            mu_x, mu_y, weights = _fit_centered_ridge_params(x_norm, y_norm, alpha=alpha)
        else:
            mu_x, mu_y, weights = _fit_procrustes_params(x_norm, y_norm)

        if round_digits is not None:
            mu_x = [round(v, round_digits) for v in mu_x]
            mu_y = [round(v, round_digits) for v in mu_y]
            weights = [[round(v, round_digits) for v in row] for row in weights]

        # Train cosines
        train_cos = [
            cosine_similarity(_apply_linear_map(x_norm[i], mu_x, mu_y, weights), y_norm[i])
            for i in range(n)
        ]

        # Direct unaligned baseline cosine (only meaningful when d_src >= target_dim)
        direct_mean: float | None = None
        if d_src >= target_dim:
            direct_cos = [
                cosine_similarity(l2_normalize(x_norm[i][:target_dim]), y_norm[i])
                for i in range(n)
            ]
            direct_mean = sum(direct_cos) / len(direct_cos)

        # Held-out or exact leave-one-out evaluation
        if eval_source_vectors is not None and eval_target_vectors is not None:
            if len(eval_source_vectors) != len(eval_target_vectors) or not eval_source_vectors:
                raise ValueError("eval_source_vectors and eval_target_vectors must be non-empty and equal length")
            eval_mode = "heldout"
            ex_norm = [l2_normalize(v, label=f"eval_source[{i}]") for i, v in enumerate(eval_source_vectors)]
            ey_norm = [l2_normalize(v[:target_dim], label=f"eval_target[{i}]") for i, v in enumerate(eval_target_vectors)]
            eval_cos = [
                cosine_similarity(_apply_linear_map(ex_norm[i], mu_x, mu_y, weights), ey_norm[i])
                for i in range(len(ex_norm))
            ]
            if d_src >= target_dim:
                direct_eval = [
                    cosine_similarity(l2_normalize(ex_norm[i][:target_dim]), ey_norm[i])
                    for i in range(len(ex_norm))
                ]
                direct_mean = sum(direct_eval) / len(direct_eval)
        else:
            eval_mode = "leave_one_out"
            eval_cos = []
            if n >= 3:
                for hold in range(n):
                    sub_x = [x_norm[i] for i in range(n) if i != hold]
                    sub_y = [y_norm[i] for i in range(n) if i != hold]
                    if method == "centered_ridge":
                        h_mx, h_my, h_w = _fit_centered_ridge_params(sub_x, sub_y, alpha=alpha)
                    else:
                        h_mx, h_my, h_w = _fit_procrustes_params(sub_x, sub_y)
                    pred = _apply_linear_map(x_norm[hold], h_mx, h_my, h_w)
                    eval_cos.append(cosine_similarity(pred, y_norm[hold]))
            else:
                eval_cos = list(train_cos)

        anchors = [str(a) for a in (anchor_ids or [f"anchor_{i}" for i in range(n)])]
        anchor_manifest_sha256 = sha256_bytes(
            json.dumps(anchors, separators=(",", ":")).encode("utf-8")
        )
        eff_id = bridge_id or f"{source_embedder}-to-theta-{target_dim}d"
        metrics: dict[str, Any] = {
            "direct_mean_cosine": round(direct_mean, 6) if direct_mean is not None else None,
            "train_mean_cosine": round(sum(train_cos) / len(train_cos), 6),
            "eval_mean_cosine": round(sum(eval_cos) / len(eval_cos), 6),
            "eval_min_cosine": round(min(eval_cos), 6),
        }
        payload = {
            "format": BRIDGE_FORMAT,
            "bridge_id": eff_id,
            "source_embedder": source_embedder,
            "source_dim": d_src,
            "target_space": target_space,
            "target_embedder": target_embedder,
            "target_dim": int(target_dim),
            "method": method,
            "alpha": float(alpha),
            "anchor_manifest_sha256": anchor_manifest_sha256,
            "mu_x": mu_x,
            "mu_y": mu_y,
            "weights": weights,
        }
        bridge_sha256 = _compute_bridge_sha256(payload)
        return cls(
            bridge_id=eff_id,
            source_embedder=source_embedder,
            source_dim=d_src,
            target_space=target_space,
            target_embedder=target_embedder,
            target_dim=int(target_dim),
            method=method,
            alpha=float(alpha),
            fit_rows=n,
            eval_mode=eval_mode,
            eval_rows=len(eval_cos),
            anchor_manifest_sha256=anchor_manifest_sha256,
            metrics=metrics,
            min_recommended_cosine=float(min_recommended_cosine),
            mu_x=mu_x,
            mu_y=mu_y,
            weights=weights,
            bridge_sha256=bridge_sha256,
        )

    def verify_ready(
        self,
        *,
        source_embedder: str | None = None,
        source_dim: int | None = None,
        target_dim: int | None = None,
        min_eval_cosine: float | None = None,
        expected_bridge_sha256: str | None = None,
    ) -> None:
        if source_embedder is not None and self.source_embedder != source_embedder:
            raise UnalignedEmbedderError(
                f"Alignment bridge {self.bridge_id!r} targets source_embedder={self.source_embedder!r}, got {source_embedder!r}"
            )
        if source_dim is not None and self.source_dim != source_dim:
            raise UnalignedEmbedderError(
                f"Alignment bridge {self.bridge_id!r} expects source_dim={self.source_dim}, got {source_dim}"
            )
        if target_dim is not None and self.target_dim != target_dim:
            raise UnalignedEmbedderError(
                f"Alignment bridge {self.bridge_id!r} outputs target_dim={self.target_dim}, expected {target_dim}"
            )
        if expected_bridge_sha256 is not None and self.bridge_sha256 != expected_bridge_sha256.strip().lower():
            raise UnalignedEmbedderError(
                f"Alignment bridge {self.bridge_id!r} sha256 mismatch: {self.bridge_sha256} != {expected_bridge_sha256}"
            )
        thresh = self.min_recommended_cosine if min_eval_cosine is None else float(min_eval_cosine)
        if self.eval_mean_cosine < thresh:
            raise UnalignedEmbedderError(
                f"Alignment bridge {self.bridge_id!r} failed quality gate: "
                f"eval_mean_cosine={self.eval_mean_cosine:.4f} < min_eval_cosine={thresh:.4f}"
            )

    def project(
        self,
        vector: Sequence[float],
        *,
        source_embedder: str | None = None,
        min_eval_cosine: float | None = None,
        expected_bridge_sha256: str | None = None,
    ) -> list[float]:
        norm_in = l2_normalize(vector, label=f"input({source_embedder or self.source_embedder})")
        self.verify_ready(
            source_embedder=source_embedder,
            source_dim=len(norm_in),
            min_eval_cosine=min_eval_cosine,
            expected_bridge_sha256=expected_bridge_sha256,
        )
        return _apply_linear_map(norm_in, self.mu_x, self.mu_y, self.weights)

    def summary(self) -> dict[str, Any]:
        """Weight-free summary safe for MCP receipts, logs, and DataCorpusHandoff provenance."""
        return {
            "format": BRIDGE_FORMAT,
            "bridge_id": self.bridge_id,
            "source_embedder": self.source_embedder,
            "source_dim": self.source_dim,
            "target_space": self.target_space,
            "target_embedder": self.target_embedder,
            "target_dim": self.target_dim,
            "method": self.method,
            "alpha": self.alpha,
            "fit_rows": self.fit_rows,
            "eval_mode": self.eval_mode,
            "eval_rows": self.eval_rows,
            "anchor_manifest_sha256": self.anchor_manifest_sha256,
            "metrics": dict(self.metrics),
            "min_recommended_cosine": self.min_recommended_cosine,
            "bridge_sha256": self.bridge_sha256,
            "weights_committed_to_git": False,
            "raw_tensors_embedded": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "weights_shape": [self.source_dim, self.target_dim],
            "mu_x": list(self.mu_x),
            "mu_y": list(self.mu_y),
            "weights": [list(row) for row in self.weights],
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any], *, verify_integrity: bool = True) -> "EmbeddingAlignmentBridge":
        if doc.get("format") != BRIDGE_FORMAT:
            raise ValueError(f"Expected format={BRIDGE_FORMAT!r}, got {doc.get('format')!r}")
        expected_sha = str(doc.get("bridge_sha256") or "")
        if verify_integrity:
            recomputed = _compute_bridge_sha256(doc)
            if recomputed != expected_sha:
                raise ValueError(
                    f"Tampered or corrupted alignment bridge {doc.get('bridge_id')!r}: "
                    f"computed sha256={recomputed} != declared {expected_sha}"
                )
        return cls(
            bridge_id=str(doc["bridge_id"]),
            source_embedder=str(doc["source_embedder"]),
            source_dim=int(doc["source_dim"]),
            target_space=str(doc["target_space"]),
            target_embedder=str(doc.get("target_embedder") or "qwen3-embed-8b"),
            target_dim=int(doc["target_dim"]),
            method=str(doc["method"]),
            alpha=float(doc.get("alpha", 0.1)),
            fit_rows=int(doc["fit_rows"]),
            eval_mode=str(doc.get("eval_mode") or "unknown"),
            eval_rows=int(doc.get("eval_rows", 0)),
            anchor_manifest_sha256=str(doc["anchor_manifest_sha256"]),
            metrics=dict(doc.get("metrics") or {}),
            min_recommended_cosine=float(doc.get("min_recommended_cosine", DEFAULT_MIN_DESCRIPTION_COSINE)),
            mu_x=[float(v) for v in doc["mu_x"]],
            mu_y=[float(v) for v in doc["mu_y"]],
            weights=[[float(v) for v in row] for row in doc["weights"]],
            bridge_sha256=expected_sha,
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path, *, verify_integrity: bool = True) -> "EmbeddingAlignmentBridge":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(doc, verify_integrity=verify_integrity)


def project_to_theta_space(
    vector: Sequence[float],
    *,
    embedder_id: str,
    channel: str = "description",
    target_dim: int = THETA_SIGNAL_DIM,
    bridge: EmbeddingAlignmentBridge | None = None,
    min_eval_cosine: float | None = None,
    expected_bridge_sha256: str | None = None,
    allow_null_description_fallback: bool = False,
) -> tuple[list[float], dict[str, Any]]:
    """Fail-closed router from any embedder's vector into Theta's 512-d conditioning space.

    Returns `(theta_512_vec, alignment_receipt)`.
    """
    if channel not in ("description", "lape"):
        raise ValueError(f"channel must be 'description' or 'lape' (got {channel!r})")

    spec = resolve_embedder_spec(embedder_id, dim=len(vector))
    if spec.theta_native_compatible and len(vector) >= target_dim:
        out = l2_normalize(vector[:target_dim], label=f"theta_native({embedder_id})")
        return out, {
            "channel": channel,
            "mode": "native_passthrough",
            "source_embedder": embedder_id,
            "source_dim": len(vector),
            "target_space": THETA_TARGET_SPACE,
            "target_dim": target_dim,
            "bridge_id": None,
            "bridge_sha256": None,
            "eval_mean_cosine": 1.0,
            "used_null_description": False,
        }

    default_thresh = DEFAULT_MIN_LAPE_COSINE if channel == "lape" else DEFAULT_MIN_DESCRIPTION_COSINE
    eff_thresh = default_thresh if min_eval_cosine is None else float(min_eval_cosine)

    if bridge is not None:
        out = bridge.project(
            vector,
            source_embedder=embedder_id,
            min_eval_cosine=eff_thresh,
            expected_bridge_sha256=expected_bridge_sha256,
        )
        return out, {
            "channel": channel,
            "mode": "aligned_bridge",
            "source_embedder": embedder_id,
            "source_dim": len(vector),
            "target_space": bridge.target_space,
            "target_dim": bridge.target_dim,
            "bridge_id": bridge.bridge_id,
            "bridge_sha256": bridge.bridge_sha256,
            "eval_mean_cosine": bridge.eval_mean_cosine,
            "used_null_description": False,
        }

    if channel == "description" and allow_null_description_fallback:
        return [0.0] * int(target_dim), {
            "channel": channel,
            "mode": "null_description_fallback",
            "source_embedder": embedder_id,
            "source_dim": len(vector),
            "target_space": THETA_TARGET_SPACE,
            "target_dim": int(target_dim),
            "bridge_id": None,
            "bridge_sha256": None,
            "eval_mean_cosine": None,
            "used_null_description": True,
        }

    raise UnalignedEmbedderError(
        f"Refusing to inject unaligned {embedder_id!r} embedding into Theta {channel} space "
        f"({THETA_TARGET_SPACE}): provide a verified EmbeddingAlignmentBridge or use a native Qwen3 embedder"
        + (" (or pass allow_null_description_fallback=True for learned null description)." if channel == "description" else ".")
    )
