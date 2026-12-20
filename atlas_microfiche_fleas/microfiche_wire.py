"""Packed INT4 Microfiche wire format and fused Rank-6 o_proj op.

Implements the resident packed uint8 INT4 sheet layout targeting
attention output projections (`o_proj`) at Rank-1 so KV caches remain
unmodified during routing, panning, and abstention.

Wire budget on Qwen3.5-4B (8 full-attention layers, d_in=4096,
d_out=2560, rank=1):
- pA: `[N, 8, 1, 2048]` uint8 = 16,384 bytes/tile
- sA: `[N, 8, 1, 1]` fp16     =     16 bytes/tile
- pB: `[N, 8, 1, 1280]` uint8 = 10,240 bytes/tile
- sB: `[N, 8, 1, 1]` fp16     =     16 bytes/tile
- Total: 26,656 bytes/tile (26.03125 MB per 1,024 resident tiles).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LongContextAlphaPolicy:
    """Per-architecture long-context Microfiche attenuation schedule.

    Full-context architectures use exponential decay `exp(-t / 300)` to
    avoid competing with long-range induction heads, whereas 5:1
    sliding-window architectures retain static `alpha = 1.0`.

    Attributes:
        mode: Attenuation mode (`"exp_decay"`, `"static"`, or
            `"step_cut"`).
        tau: Exponential decay time constant in tokens.
        cutoff_tokens: Hard cutoff position for `"step_cut"` mode.
    """

    mode: str
    tau: float = 300.0
    cutoff_tokens: int = 512

    def alpha(self, segment_token_pos: int) -> float:
        """Compute the Microfiche gain factor at a token position.

        Args:
            segment_token_pos: Zero-based token index within the
                current domain segment.

        Returns:
            Scalar multiplier in `[0.0, 1.0]`.
        """
        pos = max(int(segment_token_pos), 0)
        if self.mode == "static":
            return 1.0
        if self.mode == "step_cut":
            return 1.0 if pos < self.cutoff_tokens else 0.0
        return math.exp(-float(pos) / max(self.tau, 1e-6))

    @classmethod
    def for_architecture(cls, arch: str) -> "LongContextAlphaPolicy":
        """Select the verified attenuation policy for an architecture.

        Args:
            arch: Architecture identifier (e.g. `"qwen35_gdn"`,
                `"llama3_gqa"`, `"gemma4_sw_5_1"`).

        Returns:
            Configured `LongContextAlphaPolicy` instance.
        """
        name = arch.lower()
        if "gemma4" in name or "sliding_window" in name or "sw_5_1" in name:
            return cls(mode="static")
        return cls(mode="exp_decay", tau=300.0)


def _pack_rowwise_int4(
    tensor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack `[..., K]` (even `K`) into uint8 offset-+8 nibbles."""
    if tensor.shape[-1] % 2 != 0:
        raise ValueError(
            "Last dimension must be even for INT4 nibble packing, "
            f"got {tensor.shape[-1]}."
        )
    mat_f = tensor.detach().float()
    max_abs = mat_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 7.0).to(torch.float16).contiguous()
    quant = torch.clamp(torch.round(mat_f / scale.float()), -7.0, 7.0).to(
        torch.int8
    )
    unsigned = (quant + 8).to(torch.uint8)
    packed = (unsigned[..., 0::2] | (unsigned[..., 1::2] << 4)).contiguous()
    return packed, scale


def _unpack_rowwise_int4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Unpack row-wise INT4 nibbles back to floating-point tensors."""
    low = (packed & 0x0F).to(torch.float32) - 8.0
    high = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
    out = torch.empty(
        *packed.shape[:-1],
        packed.shape[-1] * 2,
        device=packed.device,
        dtype=torch.float32,
    )
    out[..., 0::2] = low
    out[..., 1::2] = high
    return (out * scale.float()).to(dtype)


class MicroficheSheet:
    """Resident packed uint8 INT4 sheet of N tiles across L layers.

    Attributes:
        pA: Packed input-projection nibbles `[N, L, R, d_in // 2]`.
        sA: FP16 input-projection scales `[N, L, R, 1]`.
        pB: Packed transposed output nibbles `[N, L, R, d_out // 2]`.
        sB: FP16 output-projection scales `[N, L, R, 1]`.
        n_tiles: Number of domain tiles stored on the sheet.
        n_layers: Number of hooked `o_proj` layers per tile.
        rank: Adapter rank per tile.
        d_in: Input hidden dimension.
        d_out: Output hidden dimension.
        domains: Human-readable tile identifiers.
    """

    def __init__(
        self,
        pA: torch.Tensor,
        sA: torch.Tensor,
        pB: torch.Tensor,
        sB: torch.Tensor,
        domains: Optional[List[str]] = None,
    ) -> None:
        """Initialize a resident sheet from pre-packed wire tensors.

        Args:
            pA: Packed `A` nibbles `[N, L, R, d_in // 2]` uint8.
            sA: Scales for `A` `[N, L, R, 1]` fp16.
            pB: Packed `B^T` nibbles `[N, L, R, d_out // 2]` uint8.
            sB: Scales for `B^T` `[N, L, R, 1]` fp16.
            domains: Optional list of length `N` naming each tile.
        """
        self.pA = pA.contiguous()
        self.sA = sA.contiguous()
        self.pB = pB.contiguous()
        self.sB = sB.contiguous()
        self.n_tiles = int(pA.shape[0])
        self.n_layers = int(pA.shape[1])
        self.rank = int(pA.shape[2])
        self.d_in = int(pA.shape[3]) * 2
        self.d_out = int(pB.shape[3]) * 2
        self.domains = (
            list(domains)
            if domains is not None
            else [f"tile_{i}" for i in range(self.n_tiles)]
        )

    @classmethod
    def from_float_tensors(
        cls,
        mat_a: torch.Tensor,
        mat_bt: torch.Tensor,
        domains: Optional[List[str]] = None,
    ) -> "MicroficheSheet":
        """Pack float tensors `A` and `B^T` into INT4 wire format.

        Args:
            mat_a: Float tensor of shape `[N, L, R, d_in]`.
            mat_bt: Float tensor of shape `[N, L, R, d_out]`.
            domains: Optional list of tile domain names.

        Returns:
            Packed `MicroficheSheet` instance.
        """
        p_a, s_a = _pack_rowwise_int4(mat_a)
        p_b, s_b = _pack_rowwise_int4(mat_bt)
        return cls(p_a, s_a, p_b, s_b, domains=domains)

    @property
    def total_bytes(self) -> int:
        """Return total wire bytes across all tiles and scales."""
        return int(
            self.pA.nbytes + self.sA.nbytes + self.pB.nbytes + self.sB.nbytes
        )

    @property
    def bytes_per_tile(self) -> int:
        """Return exact wire bytes allocated per resident tile."""
        return self.total_bytes // max(self.n_tiles, 1)

    def unpack_tile(
        self,
        tile_idx: int,
        dtype: torch.dtype = torch.float16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unpack a single tile to floating-point `(A, B^T)` factors.

        Args:
            tile_idx: Zero-based index into the resident sheet.
            dtype: Output floating-point dtype.

        Returns:
            Tuple `(A [L, R, d_in], BT [L, R, d_out])`.
        """
        mat_a = _unpack_rowwise_int4(
            self.pA[tile_idx], self.sA[tile_idx], dtype=dtype
        )
        mat_bt = _unpack_rowwise_int4(
            self.pB[tile_idx], self.sB[tile_idx], dtype=dtype
        )
        return mat_a, mat_bt

    def state_dict(self) -> Dict[str, torch.Tensor]:
        """Return a serializable mapping of the four wire tensors."""
        return {"pA": self.pA, "sA": self.sA, "pB": self.pB, "sB": self.sB}


def fused_rank6_oproj_forward(
    x: torch.Tensor,
    awq_a: torch.Tensor,
    awq_bt: torch.Tensor,
    mf_a: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    mf_b: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    w_a: float = 0.0,
    w_b: float = 0.0,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Compute branchless Rank-6 `[AWQ_r4 | MF_a | MF_b]` delta.

    Applies scalar routing and decay weights in registers (`g6`) so
    Belnap `[00]` abstention (`w_a = w_b = 0.0`) and continuous `[11]`
    superposition require zero control-flow branching and zero slab
    rewrites.

    Args:
        x: Input activation tensor of shape `[..., d_in]`.
        awq_a: Static rank-4 AWQ input factor `[4, d_in]`.
        awq_bt: Static rank-4 AWQ transposed output factor `[4, d_out]`.
        mf_a: Optional first Microfiche tile `(A_a [1, d_in],
            BT_a [1, d_out])`.
        mf_b: Optional second Microfiche tile `(A_b [1, d_in],
            BT_b [1, d_out])`.
        w_a: Routing weight for `mf_a` (`0.0` to abstain).
        w_b: Routing weight for `mf_b` (`0.0` to abstain).
        alpha: Long-context attenuation scalar from
            `LongContextAlphaPolicy`.

    Returns:
        Output delta tensor of shape `[..., d_out]` to add to the base
        `o_proj` projection.
    """
    dtype = x.dtype
    device = x.device
    d_in, d_out = awq_a.shape[1], awq_bt.shape[1]
    z_a = torch.zeros(1, d_in, device=device, dtype=dtype)
    z_b = torch.zeros(1, d_out, device=device, dtype=dtype)

    if mf_a is not None:
        a_a = mf_a[0].to(device=device, dtype=dtype)
        bt_a = mf_a[1].to(device=device, dtype=dtype)
    else:
        a_a, bt_a = z_a, z_b

    if mf_b is not None:
        a_b = mf_b[0].to(device=device, dtype=dtype)
        bt_b = mf_b[1].to(device=device, dtype=dtype)
    else:
        a_b, bt_b = z_a, z_b

    a6 = torch.cat([awq_a.to(device=device, dtype=dtype), a_a, a_b], dim=0)
    b6t = torch.cat(
        [awq_bt.to(device=device, dtype=dtype), bt_a, bt_b], dim=0
    )
    g6 = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, float(w_a * alpha), float(w_b * alpha)],
        device=device,
        dtype=dtype,
    )
    h6 = F.linear(x, a6) * g6
    return F.linear(h6, b6t.T)
