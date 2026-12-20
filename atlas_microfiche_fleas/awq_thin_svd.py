"""Atomic Damped Activation-Aware Thin-SVD Quantization Repair (INGPACK1 Pareto Knee).

Verified live-silicon results across 4 LLM paradigms (#8034, #8069, #8073, #8184):
- Damped activation weighting w = sqrt(Sx^2 + damp), damp = 0.04 * mean(Sx^2), with balanced sqrt(Sm)
  factors prevents near-zero singular value blow-up when packing to 4-bit (catching the undamped bug
  from #8182).
- Rank r=4 captures 92.0% of r=64 recovery at 0.066% parameter overhead (~1.125 MB on Qwen3.5-4B).
- Hard 3-tier quantization floor:
    * INT4-g64 + r=4 damped AWQ: default production tier across all 4 paradigms (0.048 nat OOD tax).
    * INT3-g32 + r=4 damped AWQ: edge tier on Qwen3.5-4B ONLY; NEVER on Gemma-4-E4B (verified +6.06 nat cliff).
    * INT2: POPPED NOGOOD across all architectures (9.13 -> 5.25 NLL even with r=32 AWQ, #8058).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass(frozen=True)
class AWQRepairReport:
    bits: int
    group_size: int
    rank: int
    damp_ratio: float
    raw_quant_fro_err: float
    repaired_fro_err: float
    act_weighted_recovery_frac: float
    guardrail_warning: Optional[str]


def quantize_symmetric_group(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> torch.Tensor:
    """Symmetric group-wise weight quantization over the input dimension."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected one of 2, 3, 4, 8")
    if w.shape[-1] % group_size != 0:
        raise ValueError(f"Input dim {w.shape[-1]} must be divisible by group_size={group_size}")
    qmax = float((1 << (bits - 1)) - 1)
    orig_shape = w.shape
    wf = w.detach().float().reshape(-1, group_size)
    sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    wq = torch.clamp(torch.round(wf / sc), -qmax, qmax) * sc
    return wq.reshape(orig_shape).to(w.dtype)


def compute_damped_awq_thin_svd(
    W_orig: torch.Tensor,
    X_calib: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
    rank: int = 4,
    damp_ratio: float = 0.04,
    arch_hint: str = "",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, AWQRepairReport]:
    """Compute symmetric group quantization W_q plus damped activation-weighted rank-r repair (A, B).

    Minimizes ||(W_orig - W_q - B @ A) X_calib^T||_F with Tikhonov damping `damp = damp_ratio * mean(Sx^2)`
    and balanced singular scaling `B = U_r sqrt(S_r)`, `A = sqrt(S_r) V_r^T (V_x / w_act)`.

    Returns:
        (W_q, A [rank, d_in], B [d_out, rank], AWQRepairReport)
    """
    guardrail: Optional[str] = None
    if bits <= 2:
        guardrail = "NOGOOD_INT2_CLIFF: Verified unrecoverable on 4B LLMs (#8058); use INT4-g64 or INT3-g32."
    elif bits == 3 and "gemma4" in arch_hint.lower():
        guardrail = "NOGOOD_GEMMA4_INT3_CLIFF: Verified +6.06 nat OOD cliff on Gemma-4-E4B (#8184); use INT4-g64."

    with torch.no_grad():
        W_q = quantize_symmetric_group(W_orig, bits=bits, group_size=group_size)
        E = (W_orig.detach().float() - W_q.detach().float())
        X = X_calib.detach().float()
        X = X / (max(X.shape[0], 1) ** 0.5)
        _, Sx, Vhx = torch.linalg.svd(X, full_matrices=False)

        damp = float(damp_ratio) * float((Sx ** 2).mean().item())
        w_act = torch.sqrt(Sx ** 2 + max(damp, 1e-12))

        M = (E @ Vhx.T) * w_act.unsqueeze(0)
        Um, Sm, Vhm = torch.linalg.svd(M, full_matrices=False)
        r = min(int(rank), int(Sm.shape[0]))
        sq = torch.sqrt(Sm[:r].clamp(min=1e-12))

        B = (Um[:, :r] * sq.unsqueeze(0)).contiguous()
        A = ((sq.unsqueeze(1) * Vhm[:r, :]) @ (Vhx / w_act.unsqueeze(1))).contiguous()

        E_rep = E - (B @ A)
        raw_act_err = float((E @ X.T).norm().item())
        rep_act_err = float((E_rep @ X.T).norm().item())
        rec_frac = 1.0 - (rep_act_err / max(raw_act_err, 1e-12))

        report = AWQRepairReport(
            bits=bits,
            group_size=group_size,
            rank=r,
            damp_ratio=damp_ratio,
            raw_quant_fro_err=round(float(E.norm().item()), 6),
            repaired_fro_err=round(float(E_rep.norm().item()), 6),
            act_weighted_recovery_frac=round(rec_frac, 6),
            guardrail_warning=guardrail,
        )
    return W_q, A, B, report
