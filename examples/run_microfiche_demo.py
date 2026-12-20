#!/usr/bin/env python3
"""CLI Example 2: End-to-End Microfiche Wire-Format + Damped AWQ + Belnap K=1,024 Router + Multi-Tap Plato Key Demo.

Runs 100% offline on CPU in <2 seconds and emits a verifiable JSON receipt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas_microfiche_fleas import (
    BelnapZipfianRouter,
    LongContextAlphaPolicy,
    MicroficheSheet,
    MultiTapPlatoKey,
    compute_damped_awq_thin_svd,
    fused_rank6_oproj_forward,
    recommended_taps_for_architecture,
)


def main() -> int:
    torch.manual_seed(20261220)
    rng = np.random.default_rng(20261220)

    # 1. Exact Qwen3.5-4B wire-format check: 8 layers, d_in=4096, d_out=2560, rank=1 -> 26,656 B/tile
    A = torch.randn(6, 8, 1, 4096) * 0.02
    BT = torch.randn(6, 8, 1, 2560) * 0.02
    sheet = MicroficheSheet.from_float_tensors(A, BT, domains=["python", "json", "chem", "greek", "arabic", "german"])
    assert sheet.bytes_per_tile == 26656, f"Expected 26656 B/tile, got {sheet.bytes_per_tile}"

    # 2. Damped AWQ thin-SVD repair (r=4) + INT2 guardrail check
    W = torch.randn(256, 256) * 0.05
    X = torch.randn(128, 256)
    _, awq_A, awq_B, awq_rep = compute_damped_awq_thin_svd(W, X, bits=4, group_size=64, rank=4, damp_ratio=0.04)
    _, _, _, int2_rep = compute_damped_awq_thin_svd(W, X, bits=2, group_size=64, rank=4)

    # 3. Branchless Rank-6 forward: verify [00] OOD abstain produces exact 0.0 MF delta
    x_probe = torch.randn(2, 256)
    mf_a = (torch.randn(1, 256) * 0.05, torch.randn(1, 256) * 0.05)
    y_abstain = fused_rank6_oproj_forward(x_probe, awq_A, awq_B.T, mf_a=mf_a, w_a=0.0, w_b=0.0)
    y_awq_only = fused_rank6_oproj_forward(x_probe, awq_A, awq_B.T, mf_a=None, w_a=0.0, w_b=0.0)
    abstain_drift = float((y_abstain - y_awq_only).abs().max().item())

    # 4. Belnap Zipfian Router: pure [10], mixed [11], and OOD [00] abstain
    router = BelnapZipfianRouter(salt=b"atlas-demo-k6", df_cap=32)
    router.add_domain("python_code", ["def compute_svd(matrix): return torch.linalg.svd(matrix)"], [[101, 102, 103, 104, 105, 106, 107, 108]])
    router.add_domain("greek_ipa", ["Αρχαία ελληνική φιλοσοφία και γεωμετρία των μορφών"], [[201, 202, 203, 204, 205, 206, 207, 208]])
    router.compile_index(negative_texts=["The weather in autumn is cool and bright."], negative_token_seqs=[[901, 902, 903, 904, 905, 906]])
    r_py = router.route("def compute_svd(matrix): return torch.linalg.svd(matrix)", [101, 102, 103, 104, 105, 106, 107, 108])
    r_ood = router.route("Dans les montagnes de Provence la lumière éclaire les villages.", [701, 702, 703, 704, 705, 706])

    # 5. Multi-Tap Plato Key weight-tamper detection
    taps = recommended_taps_for_architecture("gemma4", 42)
    pk = MultiTapPlatoKey(taps=taps, basis_k=8)
    basis_sub = rng.normal(size=(8, 64))
    clean_acts = {t: rng.normal(size=(40, 8)) @ basis_sub for t in taps}
    pk.fit_clean_basis(clean_acts, margin=0.05)
    v_clean = pk.score_sample({t: rng.normal(size=(8,)) @ basis_sub for t in taps})
    v_tamper = pk.score_sample({t: rng.normal(size=(8,)) @ basis_sub + (rng.normal(size=(64,)) * 2.0 if t == taps[-1] else 0.0) for t in taps})

    # 6. 4-Paradigm Long-Context alpha(t) policy
    qwen_pol = LongContextAlphaPolicy.for_architecture("qwen35_gdn")
    gemma_pol = LongContextAlphaPolicy.for_architecture("gemma4_sw_5_1")

    print(json.dumps({
        "microfiche_bytes_per_tile": sheet.bytes_per_tile,
        "microfiche_1024_tiles_mb": round(sheet.bytes_per_tile * 1024 / (1024 ** 2), 5),
        "awq_r4_act_recovery_frac": awq_rep.act_weighted_recovery_frac,
        "int2_guardrail": int2_rep.guardrail_warning,
        "rank6_abstain_max_drift": abstain_drift,
        "router_python_state": r_py.state,
        "router_python_tiles": r_py.active_tiles,
        "router_french_ood_state": r_ood.state,
        "gemma4_recommended_taps": taps,
        "plato_key_clean_flagged": v_clean.flagged,
        "plato_key_tamper_flagged": v_tamper.flagged,
        "alpha_t900_qwen35": round(qwen_pol.alpha(900), 4),
        "alpha_t900_gemma4": round(gemma_pol.alpha(900), 4),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
