#!/usr/bin/env python3
"""Distill a LoRA safetensors file into a 4-bit packed Flea via QR-SVD.

Examples:
    Offline deterministic synthetic demo (no external files required):
        python3 -B examples/distill_any_lora.py --synthetic-demo --seed 42

    Distill any real LoRA .safetensors checkpoint:
        python3 -B examples/distill_any_lora.py \\
            --input path/to/lora.safetensors \\
            --rank 4 \\
            --output flea_r4.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch

from atlas_microfiche_fleas import (
    collect_repro_metadata,
    distill_lora_state_dict,
    set_deterministic_seed,
)


def _build_synthetic_lora(seed: int) -> Dict[str, torch.Tensor]:
    """Generate a deterministic rank-32 LoRA state dict for demos.

    Args:
        seed: Random seed controlling orthogonal factor generation.

    Returns:
        State dict containing four synthetic LoRA (A, B, alpha) layers.
    """
    set_deterministic_seed(seed)
    state_dict: Dict[str, torch.Tensor] = {}
    for layer_idx in range(4):
        mat_u, _ = torch.linalg.qr(torch.randn(512, 32))
        mat_v, _ = torch.linalg.qr(torch.randn(512, 32))
        spectrum = torch.exp(-torch.linspace(0.0, 5.0, 32))
        sq = spectrum.sqrt().unsqueeze(0)
        prefix = f"blocks.{layer_idx}.attn.to_q"
        state_dict[prefix + ".lora_B.weight"] = (mat_u * sq).to(torch.float16)
        state_dict[prefix + ".lora_A.weight"] = (
            (mat_v * sq).T.contiguous().to(torch.float16)
        )
        state_dict[prefix + ".alpha"] = torch.tensor(32.0)
    return state_dict


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for LoRA Flea distillation.

    Returns:
        Populated `argparse.Namespace` with input/output paths, rank,
        compute device, seed, and demo flag.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Distill any LoRA .safetensors file into a 4-bit packed Flea."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input LoRA .safetensors checkpoint path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output packed INT4 Flea .safetensors path.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help="Target Flea SVD rank (default: 4).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch compute device, e.g. 'cpu' or 'cuda:0' (default: cpu).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261220,
        help="Deterministic RNG seed (default: 20261220).",
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run the offline synthetic LoRA distillation demo.",
    )
    return parser.parse_args()


def main() -> int:
    """Run LoRA distillation and print a JSON summary receipt.

    Returns:
        Process exit code (`0` on success).
    """
    args = parse_args()
    seed = set_deterministic_seed(args.seed)
    repro = collect_repro_metadata(seed)

    if args.synthetic_demo or args.input is None:
        state_dict = _build_synthetic_lora(seed)
        raw_bytes = sum(tensor.nbytes for tensor in state_dict.values())
        _, _, report = distill_lora_state_dict(
            state_dict,
            rank=args.rank,
            device=torch.device(args.device),
        )
        print(
            json.dumps(
                {
                    "mode": "synthetic_demo",
                    "input_bytes": raw_bytes,
                    "flea_packed_bytes": report.packed_bytes,
                    "compression_x": round(
                        raw_bytes / max(report.packed_bytes, 1), 2
                    ),
                    "energy_retained": report.energy_retained,
                    "max_pack_roundtrip_err": report.max_pack_roundtrip_err,
                    "full_sft_warning": report.full_sft_warning,
                    "reproducibility": repro,
                },
                indent=2,
            )
        )
        return 0

    from safetensors.torch import load_file, save_file

    state_dict = load_file(str(args.input), device=args.device)
    raw_bytes = args.input.stat().st_size
    packed_sd, _, report = distill_lora_state_dict(
        state_dict,
        rank=args.rank,
        device=torch.device(args.device),
    )
    if args.output:
        save_file(
            packed_sd,
            str(args.output),
            metadata={
                "format": "atlas_flea_int4_offset8_v1",
                "rank": str(args.rank),
                "energy_retained": str(report.energy_retained),
            },
        )
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output) if args.output else None,
                "input_bytes": raw_bytes,
                "flea_packed_bytes": report.packed_bytes,
                "compression_x": round(
                    raw_bytes / max(report.packed_bytes, 1), 2
                ),
                "n_pairs": report.n_pairs,
                "energy_retained": report.energy_retained,
                "max_pack_roundtrip_err": report.max_pack_roundtrip_err,
                "full_sft_warning": report.full_sft_warning,
                "reproducibility": repro,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
