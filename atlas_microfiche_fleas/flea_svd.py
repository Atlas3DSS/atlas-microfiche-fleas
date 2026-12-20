"""Atomic QR-SVD + Symmetric 4-Bit LoRA Flea Distiller & Step-Scheduled Subspace Foveation.

Reduces multi-gigabyte LoRA stacks (e.g., 2,254 MB -> 22.1 MB = 102x; 7,703 MB -> 40.7 MB = 189x)
via exact reduced-QR + core-SVD factorization followed by balanced sqrt(S) factor scaling and
symmetric signed INT4 [-7, +7] offset-+8 uint8 nibble packing (2 values/byte).

Verified empirical boundaries:
- Valid on low-rank LoRA adapters (typical rank 16-384, energy captured 40%-99%).
- Invalid on full-weight SFT diffs (captured only 2.03% Frobenius energy across 185 matrices in #8071).
- Adaptive rank allocation (higher rank for discrete spatial/layout LoRAs, lower rank for continuous
  style/lighting LoRAs) beats iso-size uniform rank allocation (#8188: 0.9587 vs 0.9454 mean cos).
- Step-scheduled subspace foveation ([0.0, 0.55] on 2-NFE refiner) unlocks free motion composition on
  step 0 while applying high-frequency texture sharpening on step 1 (#8180: vFree 0.8511 vs 0.3243).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import torch


@dataclass(frozen=True)
class FleaDistillReport:
    n_pairs: int
    rank: int
    total_raw_params: int
    packed_bytes: int
    energy_retained: float
    max_pack_roundtrip_err: float
    full_sft_warning: bool


@dataclass(frozen=True)
class StepSchedule:
    """Per-diffusion-step scalar gain schedule for subspace foveation."""
    gains: Tuple[float, ...]

    def gain_at(self, step_idx: int) -> float:
        if not self.gains:
            return 1.0
        idx = min(max(step_idx, 0), len(self.gains) - 1)
        return float(self.gains[idx])

    @classmethod
    def refiner_2nfe_unlocked(cls) -> "StepSchedule":
        """Verified #8180 schedule: skip Refiner on step 0 (0 FLOPs, free pose), sharpen on step 1."""
        return cls((0.0, 0.55))

    @classmethod
    def pulse_4step(cls) -> "StepSchedule":
        """Verified #8153 4-step kinetic impulse schedule."""
        return cls((1.35, 1.15, 0.85, 0.65))


def pack_int4_nibbles(M: torch.Tensor, dim: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize M to signed INT4 [-7, +7] with FP16 scales along `dim`, packed into uint8 offset-+8 nibbles.

    Args:
        M: 2D float tensor [R, C].
        dim: Axis reduced to compute scale (0 = per-column scale [C]; -1/1 = per-row scale [R]).
    Returns:
        (packed_uint8, scale_fp16, dequantized_fp32)
    """
    Mf = M.detach().float()
    if dim == 0:
        sc = (Mf.abs().amax(dim=0, keepdim=True).clamp(min=1e-12) / 7.0).to(torch.float16)
        sc_1d = sc.squeeze(0).contiguous()
    else:
        sc = (Mf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.0).to(torch.float16)
        sc_1d = sc.squeeze(-1).contiguous()
    sc_f = sc.float()
    q = torch.clamp(torch.round(Mf / sc_f), -7.0, 7.0).to(torch.int16)
    deq = q.float() * sc_f
    flat = (q + 8).to(torch.uint8).reshape(-1)
    if flat.numel() % 2 == 1:
        flat = torch.cat([flat, torch.full((1,), 8, dtype=torch.uint8, device=flat.device)])
    packed = (flat[0::2] | (flat[1::2] << 4)).contiguous()
    return packed, sc_1d, deq


def unpack_int4_nibbles(
    packed: torch.Tensor,
    scale: torch.Tensor,
    shape: Tuple[int, int],
    dim: int = 0,
) -> torch.Tensor:
    """Bit-exact inverse of pack_int4_nibbles returning float32 matrix of `shape`."""
    n = int(shape[0]) * int(shape[1])
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    vals = torch.stack([lo, hi], dim=1).reshape(-1)[:n].reshape(shape).float()
    if dim == 0:
        return vals * scale.float().unsqueeze(0)
    return vals * scale.float().unsqueeze(-1)


def _find_lora_pairs(sd: Mapping[str, torch.Tensor]) -> List[Tuple[str, str, str, Optional[str]]]:
    """Detect standard (.lora_A.weight/.lora_B.weight) and (.lora_down.weight/.lora_up.weight) pairs."""
    pairs = []
    for k in sorted(sd.keys()):
        if k.endswith(".lora_A.weight"):
            pref = k[: -len(".lora_A.weight")]
            bk = pref + ".lora_B.weight"
            if bk in sd:
                ak = pref + ".alpha" if (pref + ".alpha") in sd else None
                pairs.append((pref, k, bk, ak))
        elif k.endswith(".lora_down.weight"):
            pref = k[: -len(".lora_down.weight")]
            bk = pref + ".lora_up.weight"
            if bk in sd:
                ak = pref + ".alpha" if (pref + ".alpha") in sd else None
                pairs.append((pref, k, bk, ak))
    return pairs


def distill_lora_state_dict(
    sd: Mapping[str, torch.Tensor],
    rank: int = 4,
    device: Optional[torch.device] = None,
    use_alpha: bool = True,
    per_prefix_rank: Optional[Mapping[str, int]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], FleaDistillReport]:
    """Distill a LoRA state dict into a packed 4-bit Flea + dequantized runtime dict via QR-SVD.

    Exact math per layer delta W = (alpha/r) * B @ A:
      B = Q_b R_b, A^T = Q_a R_a  (reduced QR)
      R_b R_a^T = U_c diag(s) V_c^T
      B_k = (Q_b U_c[:, :k]) * sqrt(s[:k])
      A_k = ((Q_a V_c[:k, :]^T) * sqrt(s[:k]))^T
      Pack B_k and A_k^T into symmetric INT4 [-7, +7] offset-+8 uint8 nibbles.
    """
    dev = device if device is not None else torch.device("cpu")
    pairs = _find_lora_pairs(sd)
    packed_sd: Dict[str, torch.Tensor] = {}
    runtime_sd: Dict[str, torch.Tensor] = {}
    total_energy = 0.0
    captured_energy = 0.0
    total_params = 0
    packed_bytes = 0
    max_err = 0.0

    with torch.no_grad():
        for pref, ak_w, bk_w, alpha_k in pairs:
            A = sd[ak_w].to(device=dev, dtype=torch.float32)
            B = sd[bk_w].to(device=dev, dtype=torch.float32)
            if use_alpha and alpha_k is not None:
                sc = float(sd[alpha_k].item()) / float(max(A.shape[0], 1))
                if sc != 1.0:
                    B = B * sc
            Qb, Rb = torch.linalg.qr(B, mode="reduced")
            Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
            Uc, s, Vhc = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)

            rk = int(per_prefix_rank.get(pref, rank)) if per_prefix_rank else int(rank)
            kk = min(max(rk, 1), int(s.shape[0]))
            total_energy += float((s ** 2).sum().item())
            captured_energy += float((s[:kk] ** 2).sum().item())

            sq = torch.sqrt(s[:kk].clamp(min=1e-12))
            Bk_f = (Qb @ Uc[:, :kk]) * sq.unsqueeze(0)          # [d_out, k]
            Ak_t = (Qa @ Vhc[:kk, :].T) * sq.unsqueeze(0)       # [d_in, k]

            pB, sB, deqB = pack_int4_nibbles(Bk_f, dim=0)
            pA, sA, deqA_t = pack_int4_nibbles(Ak_t, dim=0)

            recB = unpack_int4_nibbles(pB, sB, (Bk_f.shape[0], Bk_f.shape[1]), dim=0)
            recA = unpack_int4_nibbles(pA, sA, (Ak_t.shape[0], Ak_t.shape[1]), dim=0)
            max_err = max(
                max_err,
                float((recB - deqB).abs().max().item()),
                float((recA - deqA_t).abs().max().item()),
            )

            packed_sd[pref + ".lora_B.q4"] = pB.cpu()
            packed_sd[pref + ".lora_B.scale"] = sB.cpu()
            packed_sd[pref + ".lora_B.shape"] = torch.tensor(list(Bk_f.shape), dtype=torch.int32)
            packed_sd[pref + ".lora_A_T.q4"] = pA.cpu()
            packed_sd[pref + ".lora_A_T.scale"] = sA.cpu()
            packed_sd[pref + ".lora_A_T.shape"] = torch.tensor(list(Ak_t.shape), dtype=torch.int32)

            runtime_sd[pref + ".lora_A.weight"] = deqA_t.T.contiguous().to(torch.float16).cpu()
            runtime_sd[pref + ".lora_B.weight"] = deqB.contiguous().to(torch.float16).cpu()

            total_params += int(Bk_f.numel() + Ak_t.numel())
            packed_bytes += int(pB.nbytes + sB.nbytes + pA.nbytes + sA.nbytes)

    e_frac = captured_energy / max(total_energy, 1e-12)
    report = FleaDistillReport(
        n_pairs=len(pairs),
        rank=rank,
        total_raw_params=total_params,
        packed_bytes=packed_bytes,
        energy_retained=round(e_frac, 6),
        max_pack_roundtrip_err=max_err,
        full_sft_warning=(len(pairs) > 0 and e_frac < 0.10),
    )
    return packed_sd, runtime_sd, report
