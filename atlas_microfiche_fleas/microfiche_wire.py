"""Atomic Packed uint8 INT4 Microfiche Wire Format & Branchless Fused Rank-6 [AWQ_r4 | MF_a | MF_b] Op.

Verified live-silicon layout (Waves 15–36, atlas-ingine-core S=0 verified across 4 paradigms):
- Mount target: attention output projection `o_proj` at Rank-1 (zero V-cache contamination vs `v_proj`!).
- Exact wire size on Qwen3.5-4B (L=8 full-attn layers, d_in=4096, d_out=2560, rank=1):
    pA: [N, 8, 1, 2048] uint8 = 16,384 B/tile
    sA: [N, 8, 1, 1]    fp16  =     16 B/tile
    pB: [N, 8, 1, 1280] uint8 = 10,240 B/tile
    sB: [N, 8, 1, 1]    fp16  =     16 B/tile
    Total = 26,656 B/tile = 26.03125 KB/tile = 26.03125 MB per 1,024 resident tiles!
- Fused branchless Rank-6 kernel: slots [0..3] hold static damped AWQ r=4 repair; slots [4],[5] hold
  up to 2 active Microfiche tiles scaled in registers by g6 = [1, 1, 1, 1, w_a * alpha(t), w_b * alpha(t)].
  Zeroing w_a=w_b=0.0 executes Belnap [00] OOD abstention with exact 0.000000 drift and zero branching.
- Verified 4-paradigm long-context alpha(t) policy (#8101, #8184, #8187):
    * Full-context architectures (Qwen3.5 GDN+GQA, Llama-3 GQA, Qwen2.5 GQA): alpha(t) = exp(-t_seg / 300)
    * 5:1 Sliding-Window architectures (Gemma-4-E4B, W=512): static alpha(t) = 1.0 (beats decay by -0.72 nats in tail!)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LongContextAlphaPolicy:
    """Verified per-architecture long-context Microfiche attenuation schedule."""
    mode: str  # "exp_decay" | "static" | "step_cut"
    tau: float = 300.0
    cutoff_tokens: int = 512

    def alpha(self, segment_token_pos: int) -> float:
        t = max(int(segment_token_pos), 0)
        if self.mode == "static":
            return 1.0
        if self.mode == "step_cut":
            return 1.0 if t < self.cutoff_tokens else 0.0
        return math.exp(-float(t) / max(self.tau, 1e-6))

    @classmethod
    def for_architecture(cls, arch: str) -> "LongContextAlphaPolicy":
        a = arch.lower()
        if "gemma4" in a or "sliding_window" in a or "sw_5_1" in a:
            return cls(mode="static")
        return cls(mode="exp_decay", tau=300.0)


def _pack_rowwise_int4(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack [..., K] (even K) into uint8 offset-+8 nibbles [..., K//2] + fp16 scale [..., 1]."""
    if M.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for INT4 nibble packing, got {M.shape[-1]}")
    Mf = M.detach().float()
    sc = (Mf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.float16).contiguous()
    q = torch.clamp(torch.round(Mf / sc.float()), -7.0, 7.0).to(torch.int8)
    u = (q + 8).to(torch.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()
    return packed, sc


def _unpack_rowwise_int4(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.float32) - 8.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, device=packed.device, dtype=torch.float32)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return (out * scale.float()).to(dtype)


class MicroficheSheet:
    """Resident packed uint8 INT4 Microfiche sheet holding N tiles across L attention o_proj layers."""

    def __init__(
        self,
        pA: torch.Tensor,
        sA: torch.Tensor,
        pB: torch.Tensor,
        sB: torch.Tensor,
        domains: Optional[List[str]] = None,
    ):
        self.pA = pA.contiguous()  # [N, L, R, d_in//2] uint8
        self.sA = sA.contiguous()  # [N, L, R, 1]       fp16
        self.pB = pB.contiguous()  # [N, L, R, d_out//2] uint8
        self.sB = sB.contiguous()  # [N, L, R, 1]       fp16
        self.n_tiles = int(pA.shape[0])
        self.n_layers = int(pA.shape[1])
        self.rank = int(pA.shape[2])
        self.d_in = int(pA.shape[3]) * 2
        self.d_out = int(pB.shape[3]) * 2
        self.domains = domains if domains is not None else [f"tile_{i}" for i in range(self.n_tiles)]

    @classmethod
    def from_float_tensors(
        cls,
        A: torch.Tensor,
        BT: torch.Tensor,
        domains: Optional[List[str]] = None,
    ) -> "MicroficheSheet":
        """Pack float tensors A [N, L, R, d_in] and BT [N, L, R, d_out] into wire-format INT4."""
        pA, sA = _pack_rowwise_int4(A)
        pB, sB = _pack_rowwise_int4(BT)
        return cls(pA, sA, pB, sB, domains=domains)

    @property
    def total_bytes(self) -> int:
        return int(self.pA.nbytes + self.sA.nbytes + self.pB.nbytes + self.sB.nbytes)

    @property
    def bytes_per_tile(self) -> int:
        return self.total_bytes // max(self.n_tiles, 1)

    def unpack_tile(self, tile_idx: int, dtype: torch.dtype = torch.float16) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unpack a single tile -> (A [L, R, d_in], BT [L, R, d_out])."""
        A = _unpack_rowwise_int4(self.pA[tile_idx], self.sA[tile_idx], dtype=dtype)
        BT = _unpack_rowwise_int4(self.pB[tile_idx], self.sB[tile_idx], dtype=dtype)
        return A, BT

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {"pA": self.pA, "sA": self.sA, "pB": self.pB, "sB": self.sB}


def fused_rank6_oproj_forward(
    x: torch.Tensor,
    awq_A: torch.Tensor,
    awq_BT: torch.Tensor,
    mf_a: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    mf_b: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    w_a: float = 0.0,
    w_b: float = 0.0,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Branchless Fused Rank-6 [AWQ_r4 | w_a*alpha*MF_a | w_b*alpha*MF_b] delta for one o_proj layer.

    Args:
        x: Input activations [..., d_in].
        awq_A: [4, d_in], awq_BT: [4, d_out].
        mf_a: Optional (A_a [1, d_in], BT_a [1, d_out]).
        mf_b: Optional (A_b [1, d_in], BT_b [1, d_out]).
        w_a, w_b: Belnap / NNLS tile weights (0.0 for [00] OOD abstain).
        alpha: Long-context attenuation factor from LongContextAlphaPolicy.
    Returns:
        Delta tensor [..., d_out] to add to quantized base o_proj output.
    """
    dtype = x.dtype
    device = x.device
    d_in, d_out = awq_A.shape[1], awq_BT.shape[1]
    zA = torch.zeros(1, d_in, device=device, dtype=dtype)
    zB = torch.zeros(1, d_out, device=device, dtype=dtype)
    Aa, BaT = (mf_a[0].to(device=device, dtype=dtype), mf_a[1].to(device=device, dtype=dtype)) if mf_a is not None else (zA, zB)
    Ab, BbT = (mf_b[0].to(device=device, dtype=dtype), mf_b[1].to(device=device, dtype=dtype)) if mf_b is not None else (zA, zB)

    A6 = torch.cat([awq_A.to(device=device, dtype=dtype), Aa, Ab], dim=0)    # [6, d_in]
    B6T = torch.cat([awq_BT.to(device=device, dtype=dtype), BaT, BbT], dim=0)  # [6, d_out]
    g6 = torch.tensor([1.0, 1.0, 1.0, 1.0, float(w_a * alpha), float(w_b * alpha)], device=device, dtype=dtype)

    h6 = F.linear(x, A6) * g6  # Register-level scaling: zero slab rewrite on weight/decay updates!
    return F.linear(h6, B6T.T)
