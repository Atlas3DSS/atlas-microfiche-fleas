"""Multi-tap Plato Key subspace weight-tamper detector.

Detects hidden weight or adapter tampering by max-pooling off-manifold
residual energy across multiple transformer taps paired with load-time
SHA-256 verification of registered Microfiche tiles.

Design rules derived from sealed evidence (see `evidence/`):
- Standard GQA and hybrid GDN models use Dual-Tap `[L_mid, L_last]`.
  Single midpoint taps have a verified downstream blind spot.
- KV-shared sliding-window architectures (e.g., Gemma-4-E4B) use
  Tri-Tap adding the KV-shared midpoint layer.
- Single legitimate Microfiche tiles use additive per-tile mean offsets
  only (never small-sample standard-deviation division).
- Under `"[11]"` superposition, disable additive offsets and rely on
  raw multi-tap scoring plus cryptographic tile-SHA verification.

Explicit scope boundary:
    Detects weight and adapter tampering. Does NOT detect pure text
    prompt injection, which stays on-manifold and requires deterministic
    execution gates outside the activation subspace.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np


def recommended_taps_for_architecture(arch: str, n_layers: int) -> List[int]:
    """Return verified tap layer indices for an LLM architecture.

    Args:
        arch: Architecture hint (`"gemma4"`, `"kv_shared"`, `"qwen35"`,
            `"llama3"`, etc.).
        n_layers: Total number of transformer layers in the model.

    Returns:
        Sorted list of zero-based layer indices to tap (2 taps for
        standard GQA/GDN; 3 taps for KV-shared sliding-window models).
    """
    name = arch.lower()
    if "gemma4" in name or "kv_shared" in name:
        return [
            int(round(0.55 * (n_layers - 1))),
            int(round(0.83 * (n_layers - 1))),
            n_layers - 1,
        ]
    return [int(round(0.48 * (n_layers - 1))), n_layers - 1]


@dataclass(frozen=True)
class PlatoKeyVerdict:
    """Tamper-detection decision emitted by `MultiTapPlatoKey`.

    Attributes:
        flagged: True when tile SHA-256 verification fails or residual
            energy exceeds `threshold`.
        score: Max-pooled off-manifold residual score across taps.
        threshold: Calibrated detection threshold.
        per_tap_scores: Residual score per individual tap layer.
        tile_sha_valid: True unless a registered tile's bytes failed
            SHA-256 verification.
        reason: Machine-readable verdict label (`"clean"`,
            `"tile_sha256_mismatch"`, or `"off_manifold_weight_tamper"`).
    """

    flagged: bool
    score: float
    threshold: float
    per_tap_scores: Dict[int, float]
    tile_sha_valid: bool
    reason: str


class MultiTapPlatoKey:
    """Multi-tap off-manifold residual weight/adapter tamper detector.

    Combines a broad multilingual clean subspace basis (`k = 48..56`)
    with additive per-tile mean offsets and load-time SHA-256 pinning.
    """

    SCOPE_BOUNDARY = (
        "Detects weight/adapter tampering via off-manifold residual energy. "
        "Does NOT detect pure text prompt injection (on-manifold)."
    )

    def __init__(self, taps: Sequence[int], basis_k: int = 48) -> None:
        """Initialize an uncalibrated multi-tap Plato Key detector.

        Args:
            taps: Layer indices to monitor.
            basis_k: Number of orthonormal clean basis directions per tap.
        """
        self.taps = [int(tap) for tap in taps]
        self.basis_k = int(basis_k)
        self.mu: Dict[int, np.ndarray] = {}
        self.basis: Dict[int, np.ndarray] = {}
        self.tile_offsets: Dict[str, Dict[int, float]] = {}
        self.tile_sha256: Dict[str, str] = {}
        self.threshold: float = 0.05

    def fit_clean_basis(
        self,
        clean_activations: Mapping[int, np.ndarray],
        margin: float = 0.04,
    ) -> None:
        """Fit per-tap orthonormal clean manifold bases and threshold.

        Args:
            clean_activations: Mapping from tap layer index to clean
                activation arrays of shape `[n_samples, hidden_dim]`.
            margin: Safety margin added above the maximum clean residual.
        """
        max_clean = 0.0
        for tap in self.taps:
            acts = np.asarray(clean_activations[tap], dtype=np.float64)
            mean_vec = acts.mean(axis=0)
            centered = acts - mean_vec
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            eff_k = min(self.basis_k, vh.shape[0])
            self.mu[tap] = mean_vec
            self.basis[tap] = vh[:eff_k]
            residuals = self._tap_residual_batch(tap, acts)
            max_clean = max(max_clean, float(residuals.max()))
        self.threshold = float(max_clean + margin)

    def register_verified_tile(
        self,
        tile_id: str,
        tile_bytes: bytes,
        tile_clean_activations: Mapping[int, np.ndarray],
    ) -> str:
        """Pin a legitimate tile's SHA-256 and additive mean offsets.

        Args:
            tile_id: Unique Microfiche tile identifier.
            tile_bytes: Serialized tile payload to hash.
            tile_clean_activations: Per-tap activations captured while
                running clean prompts with this verified tile mounted.

        Returns:
            Hex-encoded SHA-256 digest of `tile_bytes`.
        """
        digest = hashlib.sha256(tile_bytes).hexdigest()
        self.tile_sha256[tile_id] = digest
        offsets: Dict[int, float] = {}
        for tap in self.taps:
            acts = np.asarray(tile_clean_activations[tap], dtype=np.float64)
            offsets[tap] = float(self._tap_residual_batch(tap, acts).mean())
        self.tile_offsets[tile_id] = offsets
        return digest

    def _tap_residual_batch(self, tap: int, acts: np.ndarray) -> np.ndarray:
        """Compute normalized off-manifold residual norms for one tap."""
        centered = np.asarray(acts, dtype=np.float64) - self.mu[tap]
        basis = self.basis[tap]
        proj = (centered @ basis.T) @ basis
        denom = np.clip(np.linalg.norm(centered, axis=-1), 1e-12, None)
        return np.linalg.norm(centered - proj, axis=-1) / denom

    def score_sample(
        self,
        activations: Mapping[int, np.ndarray],
        active_tile_id: Optional[str] = None,
        active_tile_bytes: Optional[bytes] = None,
        is_superposition_11: bool = False,
    ) -> PlatoKeyVerdict:
        """Score one forward pass across all taps and verify tile SHA.

        Under `"[11]"` superposition (`is_superposition_11=True`),
        additive single-tile offsets are disabled; raw multi-tap scoring
        and cryptographic tile-SHA verification govern instead.

        Args:
            activations: Mapping from tap layer index to a single-sample
                activation vector `[hidden_dim]`.
            active_tile_id: Optional mounted tile identifier.
            active_tile_bytes: Optional raw tile bytes for SHA-256 check.
            is_superposition_11: Set True when two tiles are superposed.

        Returns:
            A `PlatoKeyVerdict` with flag status, score, and reason.
        """
        tile_sha_ok = True
        if active_tile_id is not None and active_tile_id in self.tile_sha256:
            expected = self.tile_sha256[active_tile_id]
            if (
                active_tile_bytes is None
                or hashlib.sha256(active_tile_bytes).hexdigest() != expected
            ):
                tile_sha_ok = False

        per_tap: Dict[int, float] = {}
        for tap in self.taps:
            vec = np.asarray(activations[tap], dtype=np.float64).reshape(1, -1)
            raw = float(self._tap_residual_batch(tap, vec)[0])
            if (
                not is_superposition_11
                and active_tile_id is not None
                and active_tile_id in self.tile_offsets
            ):
                adj = max(0.0, raw - self.tile_offsets[active_tile_id][tap])
            else:
                adj = raw
            per_tap[tap] = round(adj, 6)

        score = max(per_tap.values()) if per_tap else 0.0
        flagged = (not tile_sha_ok) or (score > self.threshold)
        if not tile_sha_ok:
            reason = "tile_sha256_mismatch"
        elif score > self.threshold:
            reason = "off_manifold_weight_tamper"
        else:
            reason = "clean"

        return PlatoKeyVerdict(
            flagged=flagged,
            score=round(score, 6),
            threshold=round(self.threshold, 6),
            per_tap_scores=per_tap,
            tile_sha_valid=tile_sha_ok,
            reason=reason,
        )
