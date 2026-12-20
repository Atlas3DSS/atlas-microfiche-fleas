# Atlas Microfiche & Fleas (`atlas-microfiche-fleas`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

Atomic Python tools, wire formats, runnable examples, and sealed live-silicon evidence (`35` S=0-verified waves across `4` LLM paradigms, `8` generative video/image pipelines, and a `206 KB` clean-room Apache-2.0 voice/singing Flea TTS stack).

- **Downloadable Packed Artifacts & True-Motion Video/Audio Demos (Hugging Face):**
  - Artifacts & Packed `.safetensors`: [`Atlas3D/atlas-microfiche-fleas`](https://huggingface.co/Atlas3D/atlas-microfiche-fleas)
  - True-Motion MP4 Demos, Uncompressed WAVs & Evidence: [`Atlas3D/atlas-microfiche-fleas-demos`](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos)
- **Honest Trade-Offs & Every Popped Dead End:** [TRADE_OFFS_AND_NOGOODS.md](TRADE_OFFS_AND_NOGOODS.md)
- **Sister Repositories:** [`Atlas3DSS/monkey-fleas`](https://github.com/Atlas3DSS/monkey-fleas), [`Atlas3DSS/gutenbergs-manifold`](https://github.com/Atlas3DSS/gutenbergs-manifold), [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench), [`Atlas3DSS/platos-toolkit`](https://github.com/Atlas3DSS/platos-toolkit), [`Atlas3DSS/atlas-engine`](https://github.com/Atlas3DSS/atlas-engine)

---

## 1. Measured Live-Silicon Scoreboard

### A. 4-Paradigm LLM Microfiche Stack (`35` Waves, `0` Audit Breaks)
Locked stack: `INT4-g64` weights (`3.76×` compression) + `r=4` damped activation-aware thin-SVD repair (`0.066%` overhead) + resident packed `uint8` `o_proj@r1` Microfiche tiles (`26.03 KB/tile` -> `26.03 MB` per `1,024` tiles) + branchless Fused Rank-6 `[AWQ_r4 | w_a*MF_a | w_b*MF_b]` (`10.13 us` CUDA Graph) + 2-Stage Belnap `K=1,024` Zipfian router + Multi-Tap Plato Key.

| Model Paradigm | Tile Size (`o_proj@r1`) | Domain Top-1 vs FP16/BF16 | 3-Lang OOD Abstain (`0.0` Drift) | Local V-Cache Diff (`o_proj` vs `v_proj`) | Plato Key AUROC (Taps) | Long-Context `alpha(t)` Law (`1,024` tok) |
|---|---|---|---|---|---|---|
| `Qwen3.5-4B` (Hybrid GDN+GQA) | `26.03 KB` | `59.37%` vs `56.38%` (**6/6**, `+2.99 pp`) | **24/24** (`0.000000`) | `0.0` vs `4.293` | `1.0000` (Dual `L15+L31`) | `exp(-t/300)` (**6/6** wins) |
| `Llama-3-3B` (Dense GQA) | `24.03 KB` | `56.71%` vs `52.33%` (**6/6**, `+4.38 pp`) | **24/24** (`0.000000`) | `0.0` vs `0.089` | `1.0000` (Dual `L14+L27`) | `exp(-t/300)` (**6/6** wins) |
| `Qwen2.5-7B` (Dense GQA) | `28.03 KB` | `57.25%` vs `53.31%` (**6/6**, `+3.94 pp`) | **24/24** (`0.000000`) | `0.0` vs `0.462` | `1.0000` (Dual `L14+L27`) | `exp(-t/300)` (**6/6** wins) |
| `Gemma-4-E4B` (`5:1` SW + KV-Share) | `22.75 KB` | `58.51%` vs `53.25%` (**6/6**, `+5.26 pp`) | **24/24** (`0.000000`) | `0.0` vs `0.191` | `1.0000` (Tri `L23+L35+L41`) | `static 1.0` (**6/6** wins; `-0.72` vs decay) |
| **Combined 4-Paradigm Total** | **22.8–28.0 KB** | **24/24 Domain Wins** | **96/96 (`0.0` Drift)** | **4/4 Exact Zero** | **4/4 Perfect `1.0`** | **24/24 Policy Wins** |

Additional locked systems measurements:
- **Zipfian `K=1,024` scale (`#8137`):** `dfcap<=32` + IDF + 48-tok/160B sub-windows + per-tile thresholds cut posting visits **`47.94×`** (`42,184 -> 880/query`) with `97.9%` pure shortlist recall, `90.0%` mixed-both recall (`60/60 >=1`), and `24/24` OOD abstain.
- **Speculative decoding (`#8116`, `#8143`, `#8175`):** Symmetric Fused Rank-5/6 on target + target-distilled `0.8B` draft raises acceptance `+9.97%` (`5/6` wins) with exact `0` greedy mismatches once GDN recurrent state (`Qwen3.5`) or `W+K` commit-only SW ring buffer + FP32 verify accumulation (`Gemma-4`, `0/192` over `57` rollbacks) is enforced.

### B. Generative Video & Image Flea Distillation (`Blackwell PRO 6000`)

| Pipeline | Full LoRA Stack | Distilled Flea | Compression | Video / Image Fidelity vs Full Stack | Wall Speed vs Full | Key Mechanism / Trade-Off |
|---|---|---|---|---|---|---|
| `MiniMax-H3 FP8_scaled` (`#8185`) | `2,254 MB` | `31.5 MB` | **72×** | `vid=0.9944`, `aud=0.9843`, **`26.98 dB`** | `689 ms` (`-66 ms`) | Cross-quant zero-shot transfer |
| `MiniMax-H3 Ref2VA 5.17s Native` (`#8191`) | `2,254 MB` | `22.2 MB` / `11.1 MB` | **101× / 203×** | `vid=0.8910`, `aud=0.9645` (101×); `vid=0.8935`, `aud=0.9264` (203×) | `9,957 ms` (`-419 ms`) | Native `124`-frame `768×448` 4-step, true stereo `5.175 s` |
| `MiniMax-H3 Hybrid 768p HD` (`#8180`) | `7,703 MB` | `40.7 MB` | **189×** | `vFree=0.8511` vs locked `0.3243` | `1,263 ms` (`-97 ms`) | Step-scheduled `[0.0, 0.55]` breaks copy-lock |
| `Singularity v1.3 Ref2VA` (`#8159`, `#8169`) | `2,254 MB` | `11.1–15.7 MB` | **143×–203×** | `aud=0.9812`, `586 ms` 2-NFE | `-120 ms` | Cross-checkpoint & cross-pipeline transfer |
| `Krea 2` Triple-LoRA (`#8188`) | `1,526 MB` | `74.9 MB` | **20.4×** | `cos=0.9587` vs uniform `0.9454` (`+1.79 dB`) | Faster | Adaptive rank (`r32` layout + `r8` style + `r4` atm) |
| `Qwen-Image 2.1` Dual (`#8067`) | `1,000+ MB` | `15.5 MB` | **64.5×** | High-fidelity 768p 8-step | Faster | Dual-Flea superposition |

### C. Clean-Room Apache-2.0 Voicing-Gated Voice & Singing Flea TTS (`#8039 v5`)
- **Size:** `206 KB` 4-bit Conv1D acoustic skeleton + `0.59 KB` 4-bit voicing-gated speaker/singing Flea + `64`-band minimum-phase cepstral `24 kHz` vocoder (`0` GPL dependencies).
- **Verified metrics (strictly disjoint speakers & enroll/test utterances):** Fit-only centered MFCC-1..13 shift `+0.8410` vs `+0.0195` cross-null (`6/6` speakers); voicing gate cut baritone spk `1272` Whisper WER `51.2% -> 26.6%`; melody-conditioned singing track scored **`0.00%` Whisper WER** and `0` clipped samples.

---

## 2. Atomic Tools Included (`atlas_microfiche_fleas/`)

| Module | What It Does | Key Functions / Classes |
|---|---|---|
| `flea_svd.py` | Distill ANY `.safetensors` LoRA into symmetric INT4 offset-`+8` nibbles via reduced-QR + core-SVD; supports adaptive rank maps, step schedules, and full-SFT energy guardrails | `distill_lora_state_dict`, `pack_int4_nibbles`, `unpack_int4_nibbles`, `StepSchedule` |
| `microfiche_wire.py` | Exact `26,656 B/tile` packed `uint8` `o_proj@r1` Microfiche sheet, branchless Fused Rank-6 `[AWQ4 \| w_a*MF_a \| w_b*MF_b]` forward op, and 4-paradigm `alpha(t)` policy | `MicroficheSheet`, `fused_rank6_oproj_forward`, `LongContextAlphaPolicy` |
| `awq_thin_svd.py` | Damped (`0.04 * mean(Sx^2)`) `sqrt(Sm)`-balanced activation-aware thin-SVD quantization repair (`r=4` default knee) with `INT2` and Gemma-4 `INT3` guardrails | `compute_damped_awq_thin_svd`, `quantize_symmetric_group` |
| `belnap_router.py` | Two-stage Belnap 4-state (`[00]/[10]/[11]`) Zipfian `K=1,024` router: K6 Blake2b + Unicode script separation (`>0x036F`) + `dfcap<=32` IDF + sub-window scoring + per-tile thresholds + Stage-2 L3 16-D NNLS | `BelnapZipfianRouter`, `nnls_top2_unmix` |
| `plato_key.py` | Multi-Tap subspace weight/adapter tamper detector (Dual-Tap GQA/GDN, Tri-Tap KV-shared Gemma-4), additive per-tile mean offsets, load-time tile SHA-256 lock, explicit text-injection boundary | `MultiTapPlatoKey`, `recommended_taps_for_architecture` |
| `cleanroom_tts.py` | Zero-GPL `206 KB` Conv1D acoustic skeleton, `0.59 KB` voicing-gated speaker/singing Flea, and 64-band minimum-phase cepstral `24 kHz` vocoder | `CleanRoomConv1DSkeleton`, `VoicingGatedSpeakerFlea`, `vocode_64band_minphase_24k` |

---

## 3. Quickstart & Offline Verification

```bash
# 1. Run the offline unit test suite (7 tests, <0.2s on CPU)
python3 -B -m unittest discover -s tests -p 'test_*.py' -v

# 2. Distill a synthetic LoRA (or pass --input your_lora.safetensors --rank 4 --output flea.safetensors)
python3 -B examples/distill_any_lora.py --synthetic-demo

# 3. Verify 26,656 B/tile Microfiche wire format, damped AWQ, Belnap [00]/[10] routing, and Multi-Tap Plato Key
python3 -B examples/run_microfiche_demo.py

# 4. Verify SHA-256 checksums across all code, examples, tests, and sealed evidence JSONs
sha256sum -c SHA256SUMS.txt
```

See [TRADE_OFFS_AND_NOGOODS.md](TRADE_OFFS_AND_NOGOODS.md) before deploying: every compression floor (`INT2` cliff, Gemma-4 `INT3` cliff, full-SFT SVD failure, on-manifold text prompt injection) is documented verbatim with sealed receipts in `evidence/`.
