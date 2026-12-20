"""Offline unit test suite for Atlas Microfiche & Fleas atomic tools."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from atlas_microfiche_fleas import (
    BelnapZipfianRouter,
    CleanRoomConv1DSkeleton,
    LongContextAlphaPolicy,
    MicroficheSheet,
    MultiTapPlatoKey,
    StepSchedule,
    VoicingGatedSpeakerFlea,
    compute_damped_awq_thin_svd,
    distill_lora_state_dict,
    fused_rank6_oproj_forward,
    nnls_top2_unmix,
    pack_int4_nibbles,
    recommended_taps_for_architecture,
    unpack_int4_nibbles,
    vocode_64band_minphase_24k,
)


class TestAtomicTools(unittest.TestCase):
    def test_flea_int4_pack_roundtrip_exact(self):
        torch.manual_seed(1)
        M = torch.randn(37, 19) * 0.3
        p, s, deq = pack_int4_nibbles(M, dim=0)
        rec = unpack_int4_nibbles(p, s, (37, 19), dim=0)
        self.assertEqual(float((rec - deq).abs().max().item()), 0.0)

    def test_flea_svd_distill_and_full_sft_warning(self):
        torch.manual_seed(2)
        U, _ = torch.linalg.qr(torch.randn(128, 16))
        V, _ = torch.linalg.qr(torch.randn(128, 16))
        s = torch.exp(-torch.linspace(0.0, 5.0, 16))
        sd = {
            "blocks.0.attn.lora_B.weight": U * s.sqrt().unsqueeze(0),
            "blocks.0.attn.lora_A.weight": (V * s.sqrt().unsqueeze(0)).T.contiguous(),
        }
        packed, runtime, rep = distill_lora_state_dict(sd, rank=4)
        self.assertEqual(rep.n_pairs, 1)
        self.assertEqual(rep.max_pack_roundtrip_err, 0.0)
        self.assertGreater(rep.energy_retained, 0.90)
        self.assertFalse(rep.full_sft_warning)
        self.assertIn("blocks.0.attn.lora_B.q4", packed)
        self.assertIn("blocks.0.attn.lora_A.weight", runtime)
        # Step schedule helper
        sched = StepSchedule.refiner_2nfe_unlocked()
        self.assertEqual(sched.gain_at(0), 0.0)
        self.assertAlmostEqual(sched.gain_at(1), 0.55)

    def test_microfiche_exact_26656_bytes_and_zero_abstain_drift(self):
        torch.manual_seed(3)
        A = torch.randn(4, 8, 1, 4096) * 0.02
        BT = torch.randn(4, 8, 1, 2560) * 0.02
        sheet = MicroficheSheet.from_float_tensors(A, BT)
        self.assertEqual(sheet.bytes_per_tile, 26656)
        a0, bt0 = sheet.unpack_tile(0)
        self.assertEqual(tuple(a0.shape), (8, 1, 4096))
        self.assertEqual(tuple(bt0.shape), (8, 1, 2560))

        # Rank-6 abstain exact 0.0 drift
        x = torch.randn(2, 64)
        awq_A = torch.randn(4, 64) * 0.02
        awq_BT = torch.randn(4, 64) * 0.02
        mf_a = (torch.randn(1, 64) * 0.5, torch.randn(1, 64) * 0.5)
        y0 = fused_rank6_oproj_forward(x, awq_A, awq_BT, mf_a=None, w_a=0.0, w_b=0.0)
        y1 = fused_rank6_oproj_forward(x, awq_A, awq_BT, mf_a=mf_a, w_a=0.0, w_b=0.0)
        self.assertEqual(float((y0 - y1).abs().max().item()), 0.0)

        # 4-paradigm alpha(t) policy
        self.assertLess(LongContextAlphaPolicy.for_architecture("qwen35").alpha(600), 0.2)
        self.assertEqual(LongContextAlphaPolicy.for_architecture("gemma4").alpha(600), 1.0)

    def test_damped_awq_thin_svd_and_cliff_guardrails(self):
        torch.manual_seed(4)
        W = torch.randn(128, 128) * 0.05
        # Ill-conditioned X (near-zero singular values) to test Tikhonov damping stability
        X = torch.randn(64, 16) @ torch.randn(16, 128)
        _, A, B, rep = compute_damped_awq_thin_svd(W, X, bits=4, group_size=64, rank=4, damp_ratio=0.04)
        self.assertTrue(torch.isfinite(A).all() and torch.isfinite(B).all())
        self.assertGreater(rep.act_weighted_recovery_frac, 0.15)
        self.assertIsNone(rep.guardrail_warning)
        _, _, _, rep_i2 = compute_damped_awq_thin_svd(W, X, bits=2, group_size=64, rank=4)
        self.assertIn("NOGOOD_INT2_CLIFF", rep_i2.guardrail_warning or "")
        _, _, _, rep_g3 = compute_damped_awq_thin_svd(W, X, bits=3, group_size=64, rank=4, arch_hint="gemma4-e4b")
        self.assertIn("NOGOOD_GEMMA4_INT3_CLIFF", rep_g3.guardrail_warning or "")

    def test_belnap_zipfian_router_and_nnls(self):
        r = BelnapZipfianRouter(salt=b"test-k6", df_cap=16)
        r.add_domain("py", ["def foo(x): return x + 1"], [[10, 11, 12, 13, 14, 15, 16]])
        r.add_domain("gr", ["Αρχαία ελληνική γεωμετρία και φιλοσοφία"], [[20, 21, 22, 23, 24, 25, 26]])
        r.compile_index(negative_texts=["Plain English prose sentence."], negative_token_seqs=[[90, 91, 92, 93, 94, 95]])
        d_py = r.route("def foo(x): return x + 1", [10, 11, 12, 13, 14, 15, 16])
        self.assertEqual(d_py.state, "[10]")
        self.assertEqual(d_py.active_tiles[0][0], "py")
        d_ood = r.route("Bonjour la montagne silencieuse.", [80, 81, 82, 83, 84, 85])
        self.assertEqual(d_ood.state, "[00]")
        self.assertEqual(len(d_ood.active_tiles), 0)

        # NNLS unmixing over 2 orthogonal candles
        c = {"a": np.array([1.0, 0.0, 0.0, 0.0]), "b": np.array([0.0, 1.0, 0.0, 0.0]), "c": np.array([0.0, 0.0, 1.0, 0.0])}
        mix = nnls_top2_unmix(np.array([0.6, 0.4, 0.0, 0.0]), c, ["a", "b", "c"])
        self.assertEqual(len(mix), 2)
        self.assertEqual({mix[0][0], mix[1][0]}, {"a", "b"})

    def test_multitap_plato_key_detects_deep_tamper_and_sha_mismatch(self):
        rng = np.random.default_rng(5)
        taps = recommended_taps_for_architecture("qwen35", 32)
        self.assertEqual(len(taps), 2)
        self.assertEqual(len(recommended_taps_for_architecture("gemma4", 42)), 3)

        pk = MultiTapPlatoKey(taps=taps, basis_k=6)
        sub = rng.normal(size=(6, 48))
        clean = {t: rng.normal(size=(30, 6)) @ sub for t in taps}
        pk.fit_clean_basis(clean, margin=0.05)

        tile_bytes = b"verified-microfiche-tile-payload"
        tile_acts = {t: rng.normal(size=(10, 6)) @ sub + 0.02 * rng.normal(size=(10, 48)) for t in taps}
        pk.register_verified_tile("py", tile_bytes, tile_acts)

        # Clean tile passes
        ok = pk.score_sample({t: rng.normal(size=(6,)) @ sub for t in taps}, active_tile_id="py", active_tile_bytes=tile_bytes)
        self.assertFalse(ok.flagged)
        self.assertTrue(ok.tile_sha_valid)

        # Tampered tile bytes caught by SHA lock even if activation is clean
        bad_sha = pk.score_sample({t: rng.normal(size=(6,)) @ sub for t in taps}, active_tile_id="py", active_tile_bytes=b"spoofed")
        self.assertTrue(bad_sha.flagged)
        self.assertFalse(bad_sha.tile_sha_valid)

        # Downstream deep-layer tamper caught by last tap
        deep_tamper = pk.score_sample({taps[0]: rng.normal(size=(6,)) @ sub, taps[1]: rng.normal(size=(48,)) * 3.0})
        self.assertTrue(deep_tamper.flagged)

    def test_cleanroom_tts_models_and_vocoder(self):
        torch.manual_seed(6)
        skel = CleanRoomConv1DSkeleton()
        flea = VoicingGatedSpeakerFlea()
        x = torch.randn(1, 20, 38)
        mel, lf0, vo = skel(x)
        mel_f = flea.forward_mel(mel, vo)
        lf0_f = flea.forward_lf0(lf0)
        self.assertEqual(tuple(mel_f.shape), (1, 20, 64))
        self.assertEqual(tuple(lf0_f.shape), (1, 20))
        wav = vocode_64band_minphase_24k(
            mel_f[0].detach().numpy() * 0.2 - 3.0,
            np.exp(np.clip(lf0_f[0].detach().numpy(), 4.2, 5.8)),
            vo[0].detach().numpy(),
        )
        self.assertEqual(len(wav), 20 * 240)
        self.assertTrue(np.isfinite(wav).all())
        self.assertLessEqual(float(np.max(np.abs(wav))), 0.96)


if __name__ == "__main__":
    unittest.main()
