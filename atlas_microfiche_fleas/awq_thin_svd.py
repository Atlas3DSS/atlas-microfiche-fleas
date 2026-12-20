"""Damped activation-aware thin-SVD quantization repair.

Computes symmetric group-wise quantization paired with a low-rank
Tikhonov-damped activation-weighted SVD repair `(A, B)`:

    w_act = sqrt(S_x^2 + damp),   damp = damp_ratio * mean(S_x^2)

Using damped weighting plus balanced `sqrt(S_m)` scaling prevents
ill-conditioned calibration singular values from exploding during
4-bit packing.

Verified quantization floor (see `evidence/`):
- INT4-g64 + r=4 damped AWQ: default production tier across all tested
  architectures (~0.066% parameter overhead).
- INT3-g32 + r=4 damped AWQ: edge tier for dense/GDN models; emits a
  guardrail warning on Gemma-4 sliding-window architectures.
- INT2: unrecoverable cliff across all tested 4B models; emits a
  guardrail warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass(frozen=True)
class AWQRepairReport:
    """Diagnostics emitted by `compute_damped_awq_thin_svd`.

    Attributes:
        bits: Quantization bit-width requested.
        group_size: Input-axis quantization group size.
        rank: Effective SVD repair rank computed.
        damp_ratio: Tikhonov damping ratio relative to `mean(S_x^2)`.
        raw_quant_fro_err: Frobenius norm of raw quantization error.
        repaired_fro_err: Frobenius norm of residual error after repair.
        act_weighted_recovery_frac: Fraction of activation-weighted
            error norm recovered by `(A, B)`.
        guardrail_warning: Optional warning string for known cliff
            regimes (INT2, or INT3 on Gemma-4).
    """

    bits: int
    group_size: int
    rank: int
    damp_ratio: float
    raw_quant_fro_err: float
    repaired_fro_err: float
    act_weighted_recovery_frac: float
    guardrail_warning: Optional[str]


def quantize_symmetric_group(
    weight: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> torch.Tensor:
    """Quantize a weight matrix symmetrically along input groups.

    Args:
        weight: Floating-point weight tensor whose last dimension is
            divisible by `group_size`.
        bits: Bit-width; must be one of `2`, `3`, `4`, or `8`.
        group_size: Number of contiguous input features per scale group.

    Returns:
        Dequantized tensor with the same shape and dtype as `weight`.

    Raises:
        ValueError: If `bits` is unsupported or `weight.shape[-1]` is
            not divisible by `group_size`.
    """
    if bits not in (2, 3, 4, 8):
        raise ValueError(
            f"Unsupported bits={bits}; expected one of 2, 3, 4, 8."
        )
    if weight.shape[-1] % group_size != 0:
        raise ValueError(
            f"Input dim {weight.shape[-1]} must be divisible by "
            f"group_size={group_size}."
        )
    qmax = float((1 << (bits - 1)) - 1)
    orig_shape = weight.shape
    wf = weight.detach().float().reshape(-1, group_size)
    scale = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    wq = torch.clamp(torch.round(wf / scale), -qmax, qmax) * scale
    return wq.reshape(orig_shape).to(weight.dtype)


def compute_damped_awq_thin_svd(
    weight_orig: torch.Tensor,
    calib_activations: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
    rank: int = 4,
    damp_ratio: float = 0.04,
    arch_hint: str = "",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, AWQRepairReport]:
    """Compute symmetric group quantization plus damped thin-SVD repair.

    Minimizes `||(W_orig - W_q - B @ A) X_calib^T||_F` with Tikhonov
    damping `damp = damp_ratio * mean(S_x^2)` and balanced singular
    factors `B = U_r sqrt(S_r)` and
    `A = sqrt(S_r) V_r^T (V_x / w_act)`.

    Args:
        weight_orig: Original weight matrix `[d_out, d_in]`.
        calib_activations: Calibration activations `[n_samples, d_in]`.
        bits: Target quantization bit-width (2, 3, 4, or 8).
        group_size: Input-axis quantization group size.
        rank: Repair rank (default 4 captures ~92% of rank-64 gain).
        damp_ratio: Tikhonov damping factor relative to `mean(S_x^2)`.
        arch_hint: Optional model family string used for cliff checks.

    Returns:
        Tuple `(W_q, A [rank, d_in], B [d_out, rank], AWQRepairReport)`.
    """
    guardrail: Optional[str] = None
    if bits <= 2:
        guardrail = (
            "NOGOOD_INT2_CLIFF: Unrecoverable on 4B LLMs; "
            "use INT4-g64 or INT3-g32."
        )
    elif bits == 3 and "gemma4" in arch_hint.lower():
        guardrail = (
            "NOGOOD_GEMMA4_INT3_CLIFF: Verified +6.06 nat OOD cliff "
            "on Gemma-4-E4B; use INT4-g64."
        )

    with torch.no_grad():
        w_q = quantize_symmetric_group(
            weight_orig, bits=bits, group_size=group_size
        )
        err = weight_orig.detach().float() - w_q.detach().float()
        x_cal = calib_activations.detach().float()
        x_cal = x_cal / (max(x_cal.shape[0], 1) ** 0.5)
        _, s_x, vh_x = torch.linalg.svd(x_cal, full_matrices=False)

        damp = float(damp_ratio) * float((s_x ** 2).mean().item())
        w_act = torch.sqrt(s_x ** 2 + max(damp, 1e-12))

        weighted = (err @ vh_x.T) * w_act.unsqueeze(0)
        u_m, s_m, vh_m = torch.linalg.svd(weighted, full_matrices=False)
        eff_r = min(int(rank), int(s_m.shape[0]))
        sq = torch.sqrt(s_m[:eff_r].clamp(min=1e-12))

        mat_b = (u_m[:, :eff_r] * sq.unsqueeze(0)).contiguous()
        mat_a = (
            (sq.unsqueeze(1) * vh_m[:eff_r, :])
            @ (vh_x / w_act.unsqueeze(1))
        ).contiguous()

        err_rep = err - (mat_b @ mat_a)
        raw_act_err = float((err @ x_cal.T).norm().item())
        rep_act_err = float((err_rep @ x_cal.T).norm().item())
        rec_frac = 1.0 - (rep_act_err / max(raw_act_err, 1e-12))

        report = AWQRepairReport(
            bits=bits,
            group_size=group_size,
            rank=eff_r,
            damp_ratio=damp_ratio,
            raw_quant_fro_err=round(float(err.norm().item()), 6),
            repaired_fro_err=round(float(err_rep.norm().item()), 6),
            act_weighted_recovery_frac=round(rec_frac, 6),
            guardrail_warning=guardrail,
        )
    return w_q, mat_a, mat_b, report
