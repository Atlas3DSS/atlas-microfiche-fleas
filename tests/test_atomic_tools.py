"""Offline unit tests for all Atlas Microfiche and Flea primitives."""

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
    collect_repro_metadata,
    compute_damped_awq_thin_svd,
    distill_lora_state_dict,
    fused_rank6_oproj_forward,
    nnls_top2_unmix,
    pack_int4_nibbles,
    recommended_taps_for_architecture,
    set_deterministic_seed,
    unpack_int4_nibbles,
    vocode_64band_minphase_24k,
)


class TestAtomicTools(unittest.TestCase):
    """Verify mathematical invariants and determinism of every module."""

    def test_flea_int4_pack_roundtrip_exact(self) -> None:
        """Verify INT4 pack and unpack round-trip matches dequantization."""
        set_deterministic_seed(1)
        mat = torch.randn(37, 19) * 0.3
        packed, scale, dequant = pack_int4_nibbles(mat, dim=0)
        reconstructed = unpack_int4_nibbles(packed, scale, (37, 19), dim=0)
        self.assertEqual(
            float((reconstructed - dequant).abs().max().item()), 0.0
        )

    def test_flea_svd_distill_and_step_schedule(self) -> None:
        """Verify QR-SVD distillation energy retention and schedule clamp."""
        set_deterministic_seed(2)
        mat_u, _ = torch.linalg.qr(torch.randn(128, 16))
        mat_v, _ = torch.linalg.qr(torch.randn(128, 16))
        spectrum = torch.exp(-torch.linspace(0.0, 5.0, 16))
        sq = spectrum.sqrt().unsqueeze(0)
        state_dict = {
            "blocks.0.attn.lora_B.weight": mat_u * sq,
            "blocks.0.attn.lora_A.weight": (mat_v * sq).T.contiguous(),
        }
        packed, runtime, report = distill_lora_state_dict(state_dict, rank=4)
        self.assertEqual(report.n_pairs, 1)
        self.assertEqual(report.max_pack_roundtrip_err, 0.0)
        self.assertGreater(report.energy_retained, 0.90)
        self.assertFalse(report.full_sft_warning)
        self.assertIn("blocks.0.attn.lora_B.q4", packed)
        self.assertIn("blocks.0.attn.lora_A.weight", runtime)

        sched = StepSchedule.refiner_2nfe_unlocked()
        self.assertEqual(sched.gain_at(0), 0.0)
        self.assertAlmostEqual(sched.gain_at(1), 0.55)

    def test_microfiche_wire_bytes_and_abstain_drift(self) -> None:
        """Verify 26,656 B/tile layout and exact 0.0 abstain drift."""
        set_deterministic_seed(3)
        mat_a = torch.randn(4, 8, 1, 4096) * 0.02
        mat_bt = torch.randn(4, 8, 1, 2560) * 0.02
        sheet = MicroficheSheet.from_float_tensors(mat_a, mat_bt)
        self.assertEqual(sheet.bytes_per_tile, 26656)
        a0, bt0 = sheet.unpack_tile(0)
        self.assertEqual(tuple(a0.shape), (8, 1, 4096))
        self.assertEqual(tuple(bt0.shape), (8, 1, 2560))

        x = torch.randn(2, 64)
        awq_a = torch.randn(4, 64) * 0.02
        awq_bt = torch.randn(4, 64) * 0.02
        mf_a = (torch.randn(1, 64) * 0.5, torch.randn(1, 64) * 0.5)
        y0 = fused_rank6_oproj_forward(
            x, awq_a, awq_bt, mf_a=None, w_a=0.0, w_b=0.0
        )
        y1 = fused_rank6_oproj_forward(
            x, awq_a, awq_bt, mf_a=mf_a, w_a=0.0, w_b=0.0
        )
        self.assertEqual(float((y0 - y1).abs().max().item()), 0.0)

        qwen_alpha = LongContextAlphaPolicy.for_architecture("qwen35")
        gemma_alpha = LongContextAlphaPolicy.for_architecture("gemma4")
        self.assertLess(qwen_alpha.alpha(600), 0.2)
        self.assertEqual(gemma_alpha.alpha(600), 1.0)

    def test_damped_awq_thin_svd_and_cliff_guardrails(self) -> None:
        """Verify Tikhonov damping stability and INT2/INT3 guardrails."""
        set_deterministic_seed(4)
        weight = torch.randn(128, 128) * 0.05
        calib = torch.randn(64, 16) @ torch.randn(16, 128)
        _, mat_a, mat_b, rep = compute_damped_awq_thin_svd(
            weight, calib, bits=4, group_size=64, rank=4, damp_ratio=0.04
        )
        self.assertTrue(torch.isfinite(mat_a).all())
        self.assertTrue(torch.isfinite(mat_b).all())
        self.assertGreater(rep.act_weighted_recovery_frac, 0.15)
        self.assertIsNone(rep.guardrail_warning)

        _, _, _, rep_i2 = compute_damped_awq_thin_svd(
            weight, calib, bits=2, group_size=64, rank=4
        )
        self.assertIn("NOGOOD_INT2_CLIFF", rep_i2.guardrail_warning or "")

        _, _, _, rep_g3 = compute_damped_awq_thin_svd(
            weight,
            calib,
            bits=3,
            group_size=64,
            rank=4,
            arch_hint="gemma4-e4b",
        )
        self.assertIn(
            "NOGOOD_GEMMA4_INT3_CLIFF", rep_g3.guardrail_warning or ""
        )

    def test_belnap_zipfian_router_and_nnls(self) -> None:
        """Verify [10] routing, [00] OOD abstention, and top-2 NNLS."""
        router = BelnapZipfianRouter(salt=b"test-k6", df_cap=16)
        router.add_domain(
            "py",
            ["def foo(x): return x + 1"],
            [[10, 11, 12, 13, 14, 15, 16]],
        )
        router.add_domain(
            "gr",
            ["Αρχαία ελληνική γεωμετρία και φιλοσοφία"],
            [[20, 21, 22, 23, 24, 25, 26]],
        )
        router.compile_index(
            negative_texts=["Plain English prose sentence."],
            negative_token_seqs=[[90, 91, 92, 93, 94, 95]],
        )
        dec_py = router.route(
            "def foo(x): return x + 1", [10, 11, 12, 13, 14, 15, 16]
        )
        self.assertEqual(dec_py.state, "[10]")
        self.assertEqual(dec_py.active_tiles[0][0], "py")

        dec_ood = router.route(
            "Bonjour la montagne silencieuse.", [80, 81, 82, 83, 84, 85]
        )
        self.assertEqual(dec_ood.state, "[00]")
        self.assertEqual(len(dec_ood.active_tiles), 0)

        candles = {
            "a": np.array([1.0, 0.0, 0.0, 0.0]),
            "b": np.array([0.0, 1.0, 0.0, 0.0]),
            "c": np.array([0.0, 0.0, 1.0, 0.0]),
        }
        mix = nnls_top2_unmix(
            np.array([0.6, 0.4, 0.0, 0.0]), candles, ["a", "b", "c"]
        )
        self.assertEqual(len(mix), 2)
        self.assertEqual({mix[0][0], mix[1][0]}, {"a", "b"})

    def test_multitap_plato_key_detects_tamper_and_sha_mismatch(self) -> None:
        """Verify multi-tap residual detection and SHA-256 tile lock."""
        rng = np.random.default_rng(5)
        taps = recommended_taps_for_architecture("qwen35", 32)
        self.assertEqual(len(taps), 2)
        self.assertEqual(
            len(recommended_taps_for_architecture("gemma4", 42)), 3
        )

        plato = MultiTapPlatoKey(taps=taps, basis_k=6)
        sub = rng.normal(size=(6, 48))
        clean = {tap: rng.normal(size=(30, 6)) @ sub for tap in taps}
        plato.fit_clean_basis(clean, margin=0.05)

        tile_bytes = b"verified-microfiche-tile-payload"
        tile_acts = {
            tap: (
                rng.normal(size=(10, 6)) @ sub
                + 0.02 * rng.normal(size=(10, 48))
            )
            for tap in taps
        }
        plato.register_verified_tile("py", tile_bytes, tile_acts)

        ok = plato.score_sample(
            {tap: rng.normal(size=(6,)) @ sub for tap in taps},
            active_tile_id="py",
            active_tile_bytes=tile_bytes,
        )
        self.assertFalse(ok.flagged)
        self.assertTrue(ok.tile_sha_valid)

        bad_sha = plato.score_sample(
            {tap: rng.normal(size=(6,)) @ sub for tap in taps},
            active_tile_id="py",
            active_tile_bytes=b"spoofed",
        )
        self.assertTrue(bad_sha.flagged)
        self.assertFalse(bad_sha.tile_sha_valid)

        deep_tamper = plato.score_sample(
            {
                taps[0]: rng.normal(size=(6,)) @ sub,
                taps[1]: rng.normal(size=(48,)) * 3.0,
            }
        )
        self.assertTrue(deep_tamper.flagged)

    def test_cleanroom_tts_models_and_vocoder(self) -> None:
        """Verify skeleton, voicing-gated Flea, and 24 kHz vocoder."""
        set_deterministic_seed(6)
        skel = CleanRoomConv1DSkeleton()
        flea = VoicingGatedSpeakerFlea()
        feats = torch.randn(1, 20, 38)
        mel, lf0, voicing = skel(feats)
        mel_f = flea.forward_mel(mel, voicing)
        lf0_f = flea.forward_lf0(lf0)
        self.assertEqual(tuple(mel_f.shape), (1, 20, 64))
        self.assertEqual(tuple(lf0_f.shape), (1, 20))
        wav = vocode_64band_minphase_24k(
            mel_f[0].detach().numpy() * 0.2 - 3.0,
            np.exp(np.clip(lf0_f[0].detach().numpy(), 4.2, 5.8)),
            voicing[0].detach().numpy(),
        )
        self.assertEqual(len(wav), 20 * 240)
        self.assertTrue(np.isfinite(wav).all())
        self.assertLessEqual(float(np.max(np.abs(wav))), 0.96)

    def test_deterministic_seeding_reproducibility(self) -> None:
        """Verify repeated runs with identical seed match bit-for-bit."""
        set_deterministic_seed(1234)
        a1 = torch.randn(32, 32)
        n1 = np.random.rand(16)
        set_deterministic_seed(1234)
        a2 = torch.randn(32, 32)
        n2 = np.random.rand(16)
        self.assertTrue(torch.equal(a1, a2))
        self.assertTrue(np.array_equal(n1, n2))
        meta = collect_repro_metadata(1234)
        self.assertEqual(meta["seed"], "1234")


if __name__ == "__main__":
    unittest.main()
