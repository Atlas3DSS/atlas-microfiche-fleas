#!/usr/bin/env python3
"""End-to-end offline CPU demo of all Atlas Microfiche primitives.

Exercises the INT4 Microfiche wire format, damped AWQ thin-SVD repair,
branchless Rank-6 forward abstention, Belnap Zipfian routing, multi-tap
Plato Key tamper detection, and long-context attenuation policies.

Usage:
    python3 -B examples/run_microfiche_demo.py --seed 20261220
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from atlas_microfiche_fleas import (
    BelnapZipfianRouter,
    LongContextAlphaPolicy,
    MicroficheSheet,
    MultiTapPlatoKey,
    collect_repro_metadata,
    compute_damped_awq_thin_svd,
    fused_rank6_oproj_forward,
    recommended_taps_for_architecture,
    set_deterministic_seed,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for the offline Microfiche demo.

    Returns:
        Parsed `argparse.Namespace` containing `--seed`.
    """
    parser = argparse.ArgumentParser(
        description="Run the offline end-to-end Atlas Microfiche CPU demo."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261220,
        help="Deterministic RNG seed (default: 20261220).",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the end-to-end offline demo and emit a JSON receipt.

    Returns:
        Process exit code (`0` on success).
    """
    args = parse_args()
    seed = set_deterministic_seed(args.seed)
    rng = np.random.default_rng(seed)

    # 1. Exact Qwen3.5-4B wire-format check: 26,656 bytes per tile.
    mat_a = torch.randn(6, 8, 1, 4096) * 0.02
    mat_bt = torch.randn(6, 8, 1, 2560) * 0.02
    domains = ["python", "json", "chem", "greek", "arabic", "german"]
    sheet = MicroficheSheet.from_float_tensors(mat_a, mat_bt, domains=domains)
    if sheet.bytes_per_tile != 26656:
        raise AssertionError(
            f"Expected 26656 B/tile, got {sheet.bytes_per_tile}"
        )

    # 2. Damped AWQ thin-SVD repair (r=4) plus INT2 cliff guardrail.
    weight = torch.randn(256, 256) * 0.05
    calib = torch.randn(128, 256)
    _, awq_a, awq_b, awq_rep = compute_damped_awq_thin_svd(
        weight, calib, bits=4, group_size=64, rank=4, damp_ratio=0.04
    )
    _, _, _, int2_rep = compute_damped_awq_thin_svd(
        weight, calib, bits=2, group_size=64, rank=4
    )

    # 3. Branchless Rank-6 forward: verify [00] abstain gives 0.0 drift.
    x_probe = torch.randn(2, 256)
    mf_a = (torch.randn(1, 256) * 0.05, torch.randn(1, 256) * 0.05)
    y_abstain = fused_rank6_oproj_forward(
        x_probe, awq_a, awq_b.T, mf_a=mf_a, w_a=0.0, w_b=0.0
    )
    y_awq_only = fused_rank6_oproj_forward(
        x_probe, awq_a, awq_b.T, mf_a=None, w_a=0.0, w_b=0.0
    )
    abstain_drift = float((y_abstain - y_awq_only).abs().max().item())

    # 4. Belnap Zipfian Router: pure [10] and French OOD [00] abstain.
    router = BelnapZipfianRouter(salt=b"atlas-demo-k6", df_cap=32)
    py_text = "def compute_svd(matrix): return torch.linalg.svd(matrix)"
    py_toks = [101, 102, 103, 104, 105, 106, 107, 108]
    gr_text = "Αρχαία ελληνική φιλοσοφία και γεωμετρία των μορφών"
    gr_toks = [201, 202, 203, 204, 205, 206, 207, 208]
    router.add_domain("python_code", [py_text], [py_toks])
    router.add_domain("greek_ipa", [gr_text], [gr_toks])
    router.compile_index(
        negative_texts=["The weather in autumn is cool and bright."],
        negative_token_seqs=[[901, 902, 903, 904, 905, 906]],
    )
    dec_py = router.route(py_text, py_toks)
    dec_ood = router.route(
        "Dans les montagnes de Provence la lumiere eclaire les villages.",
        [701, 702, 703, 704, 705, 706],
    )

    # 5. Multi-Tap Plato Key weight-tamper detection.
    taps = recommended_taps_for_architecture("gemma4", 42)
    plato = MultiTapPlatoKey(taps=taps, basis_k=8)
    basis_sub = rng.normal(size=(8, 64))
    clean_acts = {tap: rng.normal(size=(40, 8)) @ basis_sub for tap in taps}
    plato.fit_clean_basis(clean_acts, margin=0.05)
    v_clean = plato.score_sample(
        {tap: rng.normal(size=(8,)) @ basis_sub for tap in taps}
    )
    tamper_acts = {
        tap: (
            rng.normal(size=(8,)) @ basis_sub
            + (rng.normal(size=(64,)) * 2.0 if tap == taps[-1] else 0.0)
        )
        for tap in taps
    }
    v_tamper = plato.score_sample(tamper_acts)

    # 6. Long-context alpha(t) policies across architectures.
    qwen_pol = LongContextAlphaPolicy.for_architecture("qwen35_gdn")
    gemma_pol = LongContextAlphaPolicy.for_architecture("gemma4_sw_5_1")

    print(
        json.dumps(
            {
                "microfiche_bytes_per_tile": sheet.bytes_per_tile,
                "microfiche_1024_tiles_mb": round(
                    sheet.bytes_per_tile * 1024 / (1024 ** 2), 5
                ),
                "awq_r4_act_recovery_frac": (
                    awq_rep.act_weighted_recovery_frac
                ),
                "int2_guardrail": int2_rep.guardrail_warning,
                "rank6_abstain_max_drift": abstain_drift,
                "router_python_state": dec_py.state,
                "router_python_tiles": dec_py.active_tiles,
                "router_french_ood_state": dec_ood.state,
                "gemma4_recommended_taps": taps,
                "plato_key_clean_flagged": v_clean.flagged,
                "plato_key_tamper_flagged": v_tamper.flagged,
                "alpha_t900_qwen35": round(qwen_pol.alpha(900), 4),
                "alpha_t900_gemma4": round(gemma_pol.alpha(900), 4),
                "reproducibility": collect_repro_metadata(seed),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
