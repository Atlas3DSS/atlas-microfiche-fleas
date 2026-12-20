"""QR-SVD 4-bit LoRA Flea distiller and step-scheduled foveation.

Compresses low-rank LoRA adapters via exact reduced-QR plus core-SVD
factorization, balanced square-root singular scaling, and symmetric
signed INT4 ([-7, +7]) offset-+8 uint8 nibble packing (2 values/byte).

Empirical scope boundaries (see evidence/ JSON receipts):
- Valid on low-rank LoRA adapters (typically rank 16-384).
- Invalid on full-weight SFT diffs (captured ~2.0% energy across 185
  matrices; `FleaDistillReport.full_sft_warning` flags low energy).
- Adaptive rank allocation (higher rank on discrete layout LoRAs,
  lower rank on continuous style LoRAs) improves iso-size fidelity.
- Step-scheduled subspace foveation ([0.0, 0.55] on 2-NFE refiners)
  skips refinement on step 0 and sharpens detail on step 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import torch


@dataclass(frozen=True)
class FleaDistillReport:
    """Summary metrics emitted by `distill_lora_state_dict`.

    Attributes:
        n_pairs: Number of LoRA (A, B) layer pairs distilled.
        rank: Default target rank requested for distillation.
        total_raw_params: Total low-rank parameters retained before
            4-bit packing.
        packed_bytes: Total serialized bytes across packed nibbles
            and FP16 scales.
        energy_retained: Fraction of total Frobenius squared energy
            captured by the truncated singular values.
        max_pack_roundtrip_err: Maximum absolute difference between
            dequantized values and unpacked INT4 nibbles.
        full_sft_warning: True when retained energy falls below 10%,
            indicating a high-rank diff unsuitable for Flea SVD.
    """

    n_pairs: int
    rank: int
    total_raw_params: int
    packed_bytes: int
    energy_retained: float
    max_pack_roundtrip_err: float
    full_sft_warning: bool


@dataclass(frozen=True)
class StepSchedule:
    """Per-diffusion-step scalar gain schedule for subspace foveation.

    Attributes:
        gains: Ordered per-step multiplier tuple clamped at the last
            entry when `step_idx` exceeds the tuple length.
    """

    gains: Tuple[float, ...]

    def gain_at(self, step_idx: int) -> float:
        """Return the clamped scalar gain for a diffusion step index.

        Args:
            step_idx: Zero-based diffusion step index.

        Returns:
            Scalar multiplier for `step_idx`, defaulting to 1.0 if
            `gains` is empty.
        """
        if not self.gains:
            return 1.0
        idx = min(max(step_idx, 0), len(self.gains) - 1)
        return float(self.gains[idx])

    @classmethod
    def refiner_2nfe_unlocked(cls) -> "StepSchedule":
        """Return the 2-NFE schedule skipping step 0 and sharpening 1.

        Returns:
            A `StepSchedule` with gains `(0.0, 0.55)`.
        """
        return cls((0.0, 0.55))

    @classmethod
    def pulse_4step(cls) -> "StepSchedule":
        """Return the 4-step decaying kinetic impulse schedule.

        Returns:
            A `StepSchedule` with gains `(1.35, 1.15, 0.85, 0.65)`.
        """
        return cls((1.35, 1.15, 0.85, 0.65))


def pack_int4_nibbles(
    matrix: torch.Tensor,
    dim: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a 2D float tensor into signed INT4 offset-+8 uint8 nibbles.

    Quantizes each value to signed integers in [-7, +7] with FP16
    per-column (`dim=0`) or per-row (`dim!=0`) scales, adds +8, and
    packs pairs of 4-bit nibbles into contiguous uint8 bytes.

    Args:
        matrix: Two-dimensional float tensor of shape `[rows, cols]`.
        dim: Axis reduced to compute scales (`0` for per-column scales
            of shape `[cols]`; any other value for per-row scales of
            shape `[rows]`).

    Returns:
        Tuple `(packed_uint8, scale_fp16, dequantized_fp32)`.
    """
    mat_f = matrix.detach().float()
    if dim == 0:
        max_abs = mat_f.abs().amax(dim=0, keepdim=True).clamp(min=1e-12)
        scale = (max_abs / 7.0).to(torch.float16)
        scale_1d = scale.squeeze(0).contiguous()
    else:
        max_abs = mat_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = (max_abs / 7.0).to(torch.float16)
        scale_1d = scale.squeeze(-1).contiguous()
    scale_f = scale.float()
    quant = torch.clamp(torch.round(mat_f / scale_f), -7.0, 7.0).to(
        torch.int16
    )
    dequant = quant.float() * scale_f
    flat = (quant + 8).to(torch.uint8).reshape(-1)
    if flat.numel() % 2 == 1:
        pad = torch.full((1,), 8, dtype=torch.uint8, device=flat.device)
        flat = torch.cat([flat, pad])
    packed = (flat[0::2] | (flat[1::2] << 4)).contiguous()
    return packed, scale_1d, dequant


def unpack_int4_nibbles(
    packed: torch.Tensor,
    scale: torch.Tensor,
    shape: Tuple[int, int],
    dim: int = 0,
) -> torch.Tensor:
    """Unpack INT4 nibbles produced by `pack_int4_nibbles` to float32.

    Args:
        packed: Contiguous uint8 tensor storing two offset-+8 nibbles
            per byte.
        scale: One-dimensional FP16 scale tensor.
        shape: Target `(rows, cols)` matrix shape.
        dim: Scale reduction axis matching `pack_int4_nibbles`.

    Returns:
        Dequantized float32 tensor of shape `shape`.
    """
    n_elems = int(shape[0]) * int(shape[1])
    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    vals = torch.stack([low, high], dim=1).reshape(-1)[:n_elems]
    vals = vals.reshape(shape).float()
    if dim == 0:
        return vals * scale.float().unsqueeze(0)
    return vals * scale.float().unsqueeze(-1)


def _find_lora_pairs(
    state_dict: Mapping[str, torch.Tensor],
) -> List[Tuple[str, str, str, Optional[str]]]:
    """Detect LoRA (A, B) or (down, up) tensor key pairs in order."""
    pairs: List[Tuple[str, str, str, Optional[str]]] = []
    for key in sorted(state_dict.keys()):
        if key.endswith(".lora_A.weight"):
            prefix = key[: -len(".lora_A.weight")]
            b_key = prefix + ".lora_B.weight"
            if b_key in state_dict:
                a_key = prefix + ".alpha"
                alpha = a_key if a_key in state_dict else None
                pairs.append((prefix, key, b_key, alpha))
        elif key.endswith(".lora_down.weight"):
            prefix = key[: -len(".lora_down.weight")]
            b_key = prefix + ".lora_up.weight"
            if b_key in state_dict:
                a_key = prefix + ".alpha"
                alpha = a_key if a_key in state_dict else None
                pairs.append((prefix, key, b_key, alpha))
    return pairs


def distill_lora_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    rank: int = 4,
    device: Optional[torch.device] = None,
    use_alpha: bool = True,
    per_prefix_rank: Optional[Mapping[str, int]] = None,
) -> Tuple[
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    FleaDistillReport,
]:
    """Distill a LoRA state dict into a 4-bit Flea via QR-SVD.

    Per layer delta `W = (alpha / r) * B @ A`, computes reduced QR
    factors `B = Q_b R_b` and `A^T = Q_a R_a`, runs SVD on the small
    core `R_b R_a^T = U_c diag(s) V_c^T`, balances factors by
    `sqrt(s[:k])`, and packs `B_k` and `A_k^T` into INT4 nibbles.

    Args:
        state_dict: Mapping containing LoRA A/B or down/up weights.
        rank: Default target rank `k` for layers not listed in
            `per_prefix_rank`.
        device: Torch device used for QR and SVD math (defaults to CPU).
        use_alpha: If True, fold `.alpha / r` scaling into `B` first.
        per_prefix_rank: Optional mapping from layer prefix to custom
            target rank for adaptive rank allocation.

    Returns:
        Tuple `(packed_state_dict, runtime_fp16_dict, report)`.
    """
    dev = device if device is not None else torch.device("cpu")
    pairs = _find_lora_pairs(state_dict)
    packed_sd: Dict[str, torch.Tensor] = {}
    runtime_sd: Dict[str, torch.Tensor] = {}
    total_energy = 0.0
    captured_energy = 0.0
    total_params = 0
    packed_bytes = 0
    max_err = 0.0

    with torch.no_grad():
        for prefix, a_key, b_key, alpha_key in pairs:
            mat_a = state_dict[a_key].to(device=dev, dtype=torch.float32)
            mat_b = state_dict[b_key].to(device=dev, dtype=torch.float32)
            if use_alpha and alpha_key is not None:
                scale = float(state_dict[alpha_key].item()) / float(
                    max(mat_a.shape[0], 1)
                )
                if scale != 1.0:
                    mat_b = mat_b * scale

            q_b, r_b = torch.linalg.qr(mat_b, mode="reduced")
            q_a, r_a = torch.linalg.qr(mat_a.T, mode="reduced")
            u_c, s_val, vh_c = torch.linalg.svd(
                r_b @ r_a.T, full_matrices=False
            )

            target_r = (
                int(per_prefix_rank.get(prefix, rank))
                if per_prefix_rank
                else int(rank)
            )
            k = min(max(target_r, 1), int(s_val.shape[0]))
            total_energy += float((s_val ** 2).sum().item())
            captured_energy += float((s_val[:k] ** 2).sum().item())

            sq = torch.sqrt(s_val[:k].clamp(min=1e-12))
            b_k = (q_b @ u_c[:, :k]) * sq.unsqueeze(0)
            a_kt = (q_a @ vh_c[:k, :].T) * sq.unsqueeze(0)

            p_b, s_b, deq_b = pack_int4_nibbles(b_k, dim=0)
            p_a, s_a, deq_at = pack_int4_nibbles(a_kt, dim=0)

            rec_b = unpack_int4_nibbles(
                p_b, s_b, (b_k.shape[0], b_k.shape[1]), dim=0
            )
            rec_a = unpack_int4_nibbles(
                p_a, s_a, (a_kt.shape[0], a_kt.shape[1]), dim=0
            )
            max_err = max(
                max_err,
                float((rec_b - deq_b).abs().max().item()),
                float((rec_a - deq_at).abs().max().item()),
            )

            packed_sd[prefix + ".lora_B.q4"] = p_b.cpu()
            packed_sd[prefix + ".lora_B.scale"] = s_b.cpu()
            packed_sd[prefix + ".lora_B.shape"] = torch.tensor(
                list(b_k.shape), dtype=torch.int32
            )
            packed_sd[prefix + ".lora_A_T.q4"] = p_a.cpu()
            packed_sd[prefix + ".lora_A_T.scale"] = s_a.cpu()
            packed_sd[prefix + ".lora_A_T.shape"] = torch.tensor(
                list(a_kt.shape), dtype=torch.int32
            )

            runtime_sd[prefix + ".lora_A.weight"] = (
                deq_at.T.contiguous().to(torch.float16).cpu()
            )
            runtime_sd[prefix + ".lora_B.weight"] = (
                deq_b.contiguous().to(torch.float16).cpu()
            )

            total_params += int(b_k.numel() + a_kt.numel())
            packed_bytes += int(
                p_b.nbytes + s_b.nbytes + p_a.nbytes + s_a.nbytes
            )

    energy_frac = captured_energy / max(total_energy, 1e-12)
    report = FleaDistillReport(
        n_pairs=len(pairs),
        rank=rank,
        total_raw_params=total_params,
        packed_bytes=packed_bytes,
        energy_retained=round(energy_frac, 6),
        max_pack_roundtrip_err=max_err,
        full_sft_warning=(len(pairs) > 0 and energy_frac < 0.10),
    )
    return packed_sd, runtime_sd, report
