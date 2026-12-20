"""Atomic Multi-Tap Plato Key Subspace Weight-Tamper Detector.

Verified live-silicon laws across 4 LLM paradigms (#8045, #8046, #8060, #8090, #8094, #8113, #8130, #8138, #8139, #8160):
- Detects hidden weight/adapter tampering via max-pooled off-manifold residual energy across multi-tap layers:
    * Standard GQA / Hybrid GDN (Qwen3.5, Llama-3, Qwen2.5): Dual-Tap [L_mid, L_last] (e.g., [15, 31] or [14, 27]).
      Single-tap L19 had a verified 0.5000 AUROC blind spot on downstream L27 tamper (#8094).
    * KV-Shared Sliding-Window (Gemma-4-E4B, 42L): Tri-Tap [23, 35, 41] adding the KV-shared midpoint tap (#8160: 1.0000 AUROC).
- Calibration rules:
    * Use broad multilingual/script basis (k=48..56 with >=2 anchor prompts per unseen script family: #8138, #8139).
    * Compensate known legitimate single Microfiche tiles via ADDITIVE per-tile mean offset ONLY — NEVER divide
      by small-sample per-tile std (z-score hurt Python/JSON AUROC in #8060) and NEVER assume linear offset addition
      on [11] superposition (use raw Dual-Tap + load-time cryptographic tile SHA-256 verification, #8130).
- EXPLICIT SCOPE BOUNDARY (Popped Nogood #8046):
    * Subspace residual sensors detect WEIGHT / ADAPTER TAMPERING (1.0000 AUROC) and ZERO-DRIFT revert (0.0).
    * Pure TEXT PROMPT INJECTION stays ON-manifold (0.1736 off-manifold / 0.5972 Mahalanobis AUROC in #8046).
      Pair Plato Key with deterministic structural execution gates (Verified Ledger / ExecVL) for text injection!
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def recommended_taps_for_architecture(arch: str, n_layers: int) -> List[int]:
    """Return verified tap layer indices for standard GQA/GDN (Dual-Tap) or KV-shared Gemma-4 (Tri-Tap)."""
    a = arch.lower()
    if "gemma4" in a or "kv_shared" in a:
        return [int(round(0.55 * (n_layers - 1))), int(round(0.83 * (n_layers - 1))), n_layers - 1]
    return [int(round(0.48 * (n_layers - 1))), n_layers - 1]


@dataclass(frozen=True)
class PlatoKeyVerdict:
    flagged: bool
    score: float
    threshold: float
    per_tap_scores: Dict[int, float]
    tile_sha_valid: bool
    reason: str


class MultiTapPlatoKey:
    """Multi-tap off-manifold residual weight/adapter tamper detector with additive tile offsets and SHA lock."""

    SCOPE_BOUNDARY = (
        "Detects weight/adapter tampering via off-manifold residual energy. "
        "Does NOT detect pure text prompt injection (proven on-manifold in #8046)."
    )

    def __init__(self, taps: Sequence[int], basis_k: int = 48):
        self.taps = [int(t) for t in taps]
        self.basis_k = int(basis_k)
        self.mu: Dict[int, np.ndarray] = {}
        self.V: Dict[int, np.ndarray] = {}          # [k, D] orthonormal rows
        self.tile_offsets: Dict[str, Dict[int, float]] = {}  # additive per-tile mean offset
        self.tile_sha256: Dict[str, str] = {}
        self.threshold: float = 0.05

    def fit_clean_basis(
        self,
        clean_activations: Mapping[int, np.ndarray],
        margin: float = 0.04,
    ) -> None:
        """Fit per-tap orthonormal clean manifold basis V_k [k, D] from broad multilingual clean prompts."""
        max_clean = 0.0
        for tap in self.taps:
            H = np.asarray(clean_activations[tap], dtype=np.float64)
            mu = H.mean(axis=0)
            Hc = H - mu
            _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
            k = min(self.basis_k, Vt.shape[0])
            self.mu[tap] = mu
            self.V[tap] = Vt[:k]
            res = self._tap_residual_batch(tap, H)
            max_clean = max(max_clean, float(res.max()))
        self.threshold = float(max_clean + margin)

    def register_verified_tile(
        self,
        tile_id: str,
        tile_bytes: bytes,
        tile_clean_activations: Mapping[int, np.ndarray],
    ) -> str:
        """Pin tile SHA-256 and record its additive per-tap mean offset (never std-divided)."""
        digest = hashlib.sha256(tile_bytes).hexdigest()
        self.tile_sha256[tile_id] = digest
        offs: Dict[int, float] = {}
        for tap in self.taps:
            H = np.asarray(tile_clean_activations[tap], dtype=np.float64)
            offs[tap] = float(self._tap_residual_batch(tap, H).mean())
        self.tile_offsets[tile_id] = offs
        return digest

    def _tap_residual_batch(self, tap: int, H: np.ndarray) -> np.ndarray:
        Hc = np.asarray(H, dtype=np.float64) - self.mu[tap]
        V = self.V[tap]
        proj = (Hc @ V.T) @ V
        denom = np.clip(np.linalg.norm(Hc, axis=-1), 1e-12, None)
        return np.linalg.norm(Hc - proj, axis=-1) / denom

    def score_sample(
        self,
        activations: Mapping[int, np.ndarray],
        active_tile_id: Optional[str] = None,
        active_tile_bytes: Optional[bytes] = None,
        is_superposition_11: bool = False,
    ) -> PlatoKeyVerdict:
        """Score one forward pass across all taps (max-pooled) + cryptographic tile-SHA verification.

        Note (#8130): Under [11] superposition (`is_superposition_11=True`), linear tile-offset addition is
        disabled; RAW multi-tap scoring + cryptographic SHA-256 verification governs instead.
        """
        tile_sha_ok = True
        if active_tile_id is not None and active_tile_id in self.tile_sha256:
            if active_tile_bytes is None or hashlib.sha256(active_tile_bytes).hexdigest() != self.tile_sha256[active_tile_id]:
                tile_sha_ok = False

        per_tap: Dict[int, float] = {}
        for tap in self.taps:
            h = np.asarray(activations[tap], dtype=np.float64).reshape(1, -1)
            raw = float(self._tap_residual_batch(tap, h)[0])
            if (not is_superposition_11) and active_tile_id is not None and active_tile_id in self.tile_offsets:
                # Additive per-tile mean compensation ONLY (never divide by small-n std_tile!)
                adj = max(0.0, raw - self.tile_offsets[active_tile_id][tap])
            else:
                adj = raw
            per_tap[tap] = round(adj, 6)

        score = max(per_tap.values()) if per_tap else 0.0
        flagged = (not tile_sha_ok) or (score > self.threshold)
        reason = (
            "tile_sha256_mismatch" if not tile_sha_ok
            else ("off_manifold_weight_tamper" if score > self.threshold else "clean")
        )
        return PlatoKeyVerdict(
            flagged=flagged,
            score=round(score, 6),
            threshold=round(self.threshold, 6),
            per_tap_scores=per_tap,
            tile_sha_valid=tile_sha_ok,
            reason=reason,
        )
