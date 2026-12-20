#!/usr/bin/env python3
"""CLI Example 1: Distill ANY LoRA .safetensors into a 4-bit Packed Flea via QR-SVD.

Usage:
    python3 -B examples/distill_any_lora.py --input path/to/lora.safetensors --rank 4 --output flea_r4.safetensors
    python3 -B examples/distill_any_lora.py --synthetic-demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas_microfiche_fleas import distill_lora_state_dict


def main() -> int:
    ap = argparse.ArgumentParser(description="Distill any LoRA .safetensors into a 4-bit packed Flea.")
    ap.add_argument("--input", type=Path, help="Input LoRA .safetensors file")
    ap.add_argument("--output", type=Path, help="Output packed INT4 Flea .safetensors file")
    ap.add_argument("--rank", type=int, default=4, help="Target Flea rank (default: 4)")
    ap.add_argument("--device", default="cpu", help="Compute device (cpu or cuda:0)")
    ap.add_argument("--synthetic-demo", action="store_true", help="Run offline synthetic LoRA distillation demo")
    args = ap.parse_args()

    if args.synthetic_demo or args.input is None:
        torch.manual_seed(20261220)
        sd = {}
        for i in range(4):
            # Rank-32 LoRA with realistic decaying singular spectrum
            U, _ = torch.linalg.qr(torch.randn(512, 32))
            V, _ = torch.linalg.qr(torch.randn(512, 32))
            s = torch.exp(-torch.linspace(0.0, 5.0, 32))
            sd[f"blocks.{i}.attn.to_q.lora_B.weight"] = (U * s.sqrt().unsqueeze(0)).to(torch.float16)
            sd[f"blocks.{i}.attn.to_q.lora_A.weight"] = (V * s.sqrt().unsqueeze(0)).T.contiguous().to(torch.float16)
            sd[f"blocks.{i}.attn.to_q.alpha"] = torch.tensor(32.0)
        raw_bytes = sum(t.nbytes for t in sd.values())
        _, _, rep = distill_lora_state_dict(sd, rank=args.rank, device=torch.device(args.device))
        print(json.dumps({
            "mode": "synthetic_demo",
            "input_bytes": raw_bytes,
            "flea_packed_bytes": rep.packed_bytes,
            "compression_x": round(raw_bytes / max(rep.packed_bytes, 1), 2),
            "energy_retained": rep.energy_retained,
            "max_pack_roundtrip_err": rep.max_pack_roundtrip_err,
            "full_sft_warning": rep.full_sft_warning,
        }, indent=2))
        return 0

    from safetensors.torch import load_file, save_file

    sd = load_file(str(args.input), device=args.device)
    raw_bytes = args.input.stat().st_size
    packed_sd, _, rep = distill_lora_state_dict(sd, rank=args.rank, device=torch.device(args.device))
    if args.output:
        save_file(
            packed_sd,
            str(args.output),
            metadata={
                "format": "atlas_flea_int4_offset8_v1",
                "rank": str(args.rank),
                "energy_retained": str(rep.energy_retained),
            },
        )
    print(json.dumps({
        "input": str(args.input),
        "output": str(args.output) if args.output else None,
        "input_bytes": raw_bytes,
        "flea_packed_bytes": rep.packed_bytes,
        "compression_x": round(raw_bytes / max(rep.packed_bytes, 1), 2),
        "n_pairs": rep.n_pairs,
        "energy_retained": rep.energy_retained,
        "max_pack_roundtrip_err": rep.max_pack_roundtrip_err,
        "full_sft_warning": rep.full_sft_warning,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
