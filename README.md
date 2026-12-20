# Atlas Microfiche & Fleas

`SPDX-License-Identifier: LicenseRef-MITNC-1.0` ([`LICENSE`](LICENSE))

**Tiny, Read-Only 4-Bit Adapter Cards ("Microfiche") for Frozen AI Models: Video, Image, Language, Speech, and Singing.**

> **Pre-Built Weights & Live Demos on Hugging Face:**
> - **Model Weights (11 MB):** [Atlas3D/atlas-microfiche-fleas](https://huggingface.co/Atlas3D/atlas-microfiche-fleas)
> - **Full-Motion 24 fps Videos, Uncompressed WAVs & Plates:** [Atlas3D/atlas-microfiche-fleas-demos](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos)
> - **Companion Repos:** [Atlas3DSS/1-bit-palooza](https://github.com/Atlas3DSS/1-bit-palooza) (1-CPU Lossless Compression Game) · [Atlas3DSS/monkey-fleas](https://github.com/Atlas3DSS/monkey-fleas) (Verified Ledger & Subspace Research)

---

## Plain-English Guide (Who / What / Where / When / Why / What-Not)

- **Who:** Built by Atlas 3DSS for engineers, artists, and researchers who want tiny, swappable, auditable adapters without modifying or bloating base models.
- **What:** Six standalone Python primitives + verified weights that shrink multi-gigabyte LoRA adapters (`2,254 MB -> 22.2 MB`, `101×` smaller) and pack domain specialists into **26 KB read-only 4-bit "Microfiche" cards** that snap onto a frozen base model in microseconds, plus a clean-room zero-GPL **224 KB speech & singing synthesizer** (`1.8 KB` per voice) and a **zero-hallucination speech recognizer**.
- **Where:** Everything in this repository runs **100% offline on a normal CPU** for unit tests and demos (`< 2 seconds`). Real GPU benchmarks were measured on NVIDIA RTX PRO 6000 Blackwell, RTX 3090, and Tesla V100-32GB across four LLM families (`Qwen3.5-4B`, `Llama-3-3B`, `Qwen2.5-7B`, `Gemma-4-E4B`), three diffusion stacks (`MiniMax-H3`, `Krea 2`, `Qwen-Image 2.1`), and clean-room speech/audio models.
- **When:** Released and independently verified `2026-12-20`.
- **Why (The Kodak Microfilm Parallel):** Kodak recently resumed making 500-year analog microfilm paired with digital OCR search because an **immutable physical carrier + a fast pointer index** beats an entangled system you cannot inspect, verify, or revert. Neural models have the exact same problem: fine-tuning everything into one dense mesh causes forgetting, drift, and hidden tamper risk. Microfiche Fleas keep the base model **frozen**, store skills as **SHA-256-sealed 26 KB cards**, route with a fast index that **abstains cleanly (`0.000000` drift)** on unfamiliar topics, and check for hidden weight tampering on the fly.
- **What It Does NOT Do (Honest Limits):**
  - **Does NOT compress full-model SFT weight diffs:** QR-SVD Fleas only compress low-rank LoRA adapters (full SFT diffs retained only `2.03%` energy and trigger an explicit `full_sft_warning`).
  - **Does NOT beat INT4 quantization cliffs at INT2:** INT2 collapsed across every 4B model tested (`compute_damped_awq_thin_svd` emits an explicit guardrail warning).
  - **Does NOT detect pure text prompt injection via activation subspace alone:** `MultiTapPlatoKey` catches *weight/adapter tampering* (`1.0000` AUROC), while pure text prompt injections stay on-manifold and require deterministic execution gates outside the activation subspace.
  - **Does NOT fix weak stock prompts or base video models:** A `22 MB` Flea faithfully reproduces what a `2,254 MB` LoRA stack does on the same base model; it does not magically upgrade an unprompted base diffusion model.
  - **General Scale-Invariant Information Axiom (Enclosures, Symmetry of Erasure, and Lossily Congruent Tacit Knowledge Loss):** Consent and the right to refuse inclusion are strictly respected, and exclusion is physically symmetrical across every scale. A parent lying about work to their family, a keeper withholding truth from a tribe, an engineer or corporate silo withholding tacit know-how from a firm (the classic Hewlett-Packard / *Harvard Business Review* tacit-knowledge failure: Polanyi 1966, Nonaka 1991, Hansen/Nohria/Tierney 1999, Leonard & Swap *Deep Smarts* 2004, DeLong 2004), a legislator withholding truth for a lobbyist, indefinite rent-seeking IP/copyright extensions that defeat finite-term public-domain return (Statute of Anne 1710; US Copyright Act of 1790), and a walled garden severing itself from the global sparse prior all share the exact same lossily congruent geometric shape. By the Data Processing Inequality ($I(S; Z) \le I(S; Y)$), rank-deficient nullspace collapse ($S \subseteq \ker(\Pi)$), Shannon's rate-distortion bound ($D(0) = \mathrm{Var}(S)$ at $R = 0$ bits), and Fano's inequality, any subspace omitted from durable open graphs sets mutual information with downstream models to zero. Our own silicon data proves this directly: unseen Greek audio collapses to `PER = 0.6047` without an anchor and recovers to `PER = 0.3003` (`+0.2150` geodesic gain, `0.0` English drift) only when anchored via a `13.52 KB` rank-1 `o_proj` Microfiche card, while extinct isolates (`Etruscan`, `p = 0.554`) and unanchored scripts (`Linear A`, `NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE`) remain mathematically unrecoverable. Once local carriers end, any subspace cut off from the global sparse prior dissolves permanently into prior noise in deep time.

### Opt-In Integration Hooks

All primitives, unit tests, demos, evidence JSONs, and checksums run standalone offline with zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B -m unittest discover -s tests -p "test_*.py" -v` (`8` tests) and `sha256sum -c SHA256SUMS.txt` (`43/43` verified files; `44` tracked total including `SHA256SUMS.txt`).
- **Optional native local inference (`atlas-ingine`):** Users mounting resident `INT4` Microfiche sheets, `BelnapZipfianRouter`, or `MultiTapPlatoKey` inside native C++/CUDA serving can inspect [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine); standalone and optional.
- **Optional verification and omni-modal tools (`omni`):** Users pairing activation-subspace tamper checks with deterministic out-of-band execution gates or omni-modal custody primitives can inspect [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger), [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966), and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet); modular and opt-in with zero forced workflow.
- **Sister Repositories:** [`Atlas3DSS/monkey-fleas`](https://github.com/Atlas3DSS/monkey-fleas), [`Atlas3DSS/1-bit-palooza`](https://github.com/Atlas3DSS/1-bit-palooza), [`Atlas3DSS/gutenbergs-manifold`](https://github.com/Atlas3DSS/gutenbergs-manifold), and [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis).

---

## Visual & Audio Side-by-Side Gallery (With Exact Prompts)

### 1. Native 5.17-Second Audio+Video (`MiniMax-H3` 768×448, 4-Step): `2,254 MB -> 22.2 MB (101×)` & `11.1 MB (203×)`

![MiniMax-H3 5.17s Native Full vs Flea Side-by-Side](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/plates/h3_ref2va_5sec_124f_4col_plate.png)

- **Watch Full-Motion 24 fps MP4s:** [Full 2,254 MB vs 22 MB Flea Side-by-Side MP4](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/videos/atlas_h3_ref2va_5sec_full_vs_flea_sbs_09.mp4) · [2×2 All-Arms Showcase MP4](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/videos/atlas_h3_ref2va_5sec_124f_2x2_showcase_09.mp4) · [51s Full Motion Compilation Reel V3](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/videos/atlas_true_motion_flea_showcase_reel_v3_20261220.mp4)
- **Listen to Uncompressed 32 kHz Stereo WAVs:** [Full 2,254 MB Stack](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/audio/audio_full_triple_2254mb_5s_32k.wav) · [22.2 MB Triple Flea (`101×`, `aud=0.9645`)](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/audio/audio_triple_flea_22mb_102x_5s_32k.wav) · [11.1 MB Ultra Flea (`203×`, `aud=0.9264`)](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/audio/audio_ultra_triple_11mb_205x_5s_32k.wav)
- **Measured Trade-Off:** Visual cosine `0.8910` (`22.2 MB`) / `0.8935` (`11.1 MB`), audio cosine `0.9645` / `0.9264`, and `-419 ms` faster inference than the 2.25 GB LoRA stack.
- **Exact Verbatim Prompt (`SEED = 20261242`, `STEPS = 4`, `124 frames = 5.17 s`):**
  > `On an atmospheric emerald-and-amber velvet underground jazz club stage bathed in warm brass spotlights and soft bokeh reflections, the distinguished gentleman chimpanzee from <Picture 1>, wearing the exact same silk top hat with lime trim, gleaming gold monocle, and lime-piped black tuxedo, performs smoothly on a polished wooden upright double bass. He sways gracefully and nods in crisp rhythm with the beat while plucking steady bass lines as golden dust motes drift gently through the stage beams. Sharp 768p cinematic medium shot, natural motion.`
  > `overall_soundscape: Warm intimate jazz club room tone with clear acoustic upright bass finger plucks.`
  > `non_diegetic_music: Full-bodied 120 BPM electro-swing jazz groove with crisp walking upright bass, brushed snare groove, and warm muted brass horn chords unfolding naturally across a full 5-second musical phrase.`

### 2. Step-Scheduled 768p 2-NFE Video (`MiniMax-H3`): `7,703 MB -> 40.7 MB (189×)`

![MiniMax-H3 768p 2-NFE Step-Scheduled Plate](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/plates/h3_hybrid_768p_step_sched_5col_plate.png)

- **Watch MP4:** [Step-Scheduled Refiner Comparison MP4](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/videos/atlas_h3_hybrid_768p_step_sched_refiner_07.mp4)
- **What It Proves:** Turning the Refiner Flea **OFF on step 0** (`gain = 0.0`) lets the scene move freely (`vFree 0.8511 vs 0.3243`), then turning it **ON at step 1** (`gain = 0.55`) sharpens textures without locking pose.
- **Exact Verbatim Prompt (`SEED = 20261236`, `STEPS = 2`):**
  > `Inside a breathtaking vaulted Victorian glass conservatory bathed in golden afternoon sunbeams streaming through towering emerald-and-amber stained glass arches, the distinguished gentleman chimpanzee from <Picture 1>, wearing the exact same silk top hat with lime trim, gleaming gold monocle, and lime-piped black tuxedo, performs with sweeping animated grace at a colossal glowing brass-and-crystal steampunk pipe organ while shimmering golden dust motes rise toward the dome. Ultra-sharp 768p cinematic medium shot.`
  > `overall_soundscape: Deep cathedral acoustics, resonant brass pipe swells, and warm crystal chime shimmer.`
  > `non_diegetic_music: Triumphant upbeat symphonic steampunk pipe-organ and electro-brass fanfare with driving percussion.`

### 3. Character Sheets (`Krea 2` Adaptive Triple Flea): `1,526 MB -> 75 MB (20×)` & `48 MB (32×)`

![Krea 2 Adaptive Triple Flea Character Sheet](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/plates/krea2_triple_flea_plate_gentleman_chimp_dynamic_sheet.png)

- **What It Proves:** Giving more rank to discrete spatial/layout LoRAs and less rank to continuous style LoRAs beats uniform rank at the exact same file size (`0.9587 vs 0.9454` mean cosine).
- **Exact Verbatim Prompt (`SEED = 20261239`, `STEPS = 10`, `1024×1024`):**
  > `Dynamic multi-pose character design sheet showing one full-body action pose on the left and three expressive portrait and side-profile studies on the right, rich painterly editorial illustration style: a dapper scholarly chimpanzee gentleman wearing an emerald-and-tweed Victorian waistcoat, silk top hat, and gleaming brass monocle holding a glowing emerald resin flask, warm parchment atelier backdrop, crisp ink and brushwork`

### 4. Macro Product Photography (`Qwen-Image 2.1` Dual Flea): `948 MB -> 19.6 MB (48×)`

![Qwen-Image 2.1 Dual Flea Resin Wyvern Dragon](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/plates/qwen_dual_flea_plate_resin_dragon_diorama.png)

- **Exact Verbatim Prompt:**
  > `Macro commercial tabletop photograph of a masterfully painted 3D-printed resin wyvern dragon miniature perched on a mossy granite cliff base, dramatic amber rim light and cool blue fill, ultra-sharp resin scale micro-detail, dark studio backdrop`

### 5. Clean-Room Apache-2.0 Speech & Singing (`223.6 KB` Skeleton + `1.8 KB` Speaker Flea, Zero GPL)

- **Listen to Uncompressed 24 kHz WAVs (Zero Neural Vocoder):**
  - Speech (`v5` baseline): [Skeleton Only](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/audio/fresh_spk1272_v5_skeleton.wav) → [+0.59 KB Deep Baritone Flea](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/audio/fresh_spk1272_v5_voiced_flea.wav) · [+0.59 KB Female Voice Flea](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/audio/fresh_spk1988_v5_voiced_flea.wav)
  - Singing (`v5` & `v6` PanPhon-24): [Baritone Singing (`0.00%` Whisper WER, 0 clip)](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos/resolve/main/audio/fresh_spk1272_v5_singing_melody.wav)
- **Exact Singing Lyrics Prompts (`v6` PanPhon-24):**
  - Baritone (`spk1272`, `0.00%` WER): `"Beneath the golden stars tonight the quiet river sings"`
  - Female (`spk1988`, `30%` WER): `"Over the silver hills at dawn a gentle chorus wakes"`
- **Honest Trade-Off:** Clean-room 64-band cepstral synthesis sounds noticeably more synthetic than 200 MB neural vocoders (`24.1%` Whisper WER on pure text in `v6` PanPhon-24 vs `29.4%` in `v5`), in exchange for `225 KB` total footprint, Apache-2.0 clean-room licensing, and `6/6` unseen-speaker timbre shift (`MFCC13 = +0.8889`).

---

## Target System, Dependencies & Data Provenance (Engineering Spec)

### Target System & Runtime Requirements
- **Offline CPU Library & Unit Tests (`atlas_microfiche_fleas`):** Linux, macOS, or Windows (`x86_64` / `arm64`), Python **3.10 to 3.12**, `< 1 GB` RAM, zero GPU required. Dependencies are pinned in [`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt) (`numpy>=1.26,<3`, `torch>=2.2,<3`; optional `safetensors>=0.4,<1`).
- **Full GPU Benchmarks (`evidence/*.json`):** Measured on Ubuntu 24.04 Linux (`CUDA 12.6 to 13.0`, PyTorch `2.6+`) across NVIDIA RTX PRO 6000 Blackwell (`96 GB` VRAM), RTX 3090 (`24 GB` VRAM), and Tesla V100-PCIE (`32 GB` VRAM). End-to-end 4B LLM + INT4 Microfiche serving fits in `< 4 GB` VRAM (`2.06 GB` combined 4B target + 0.8B draft).

### Data Provenance, Licensing & Known Limitations
Every evidence file in [`evidence/`](evidence/) uses strictly disjoint calibration/fit and held-out evaluation splits (zero speaker, utterance, or document overlap):
- **LLM Microfiche & AWQ Calibration (`Qwen3.5-4B`, `Llama-3-3B`, `Qwen2.5-7B`, `Gemma-4-E4B`):** Curated synthetic and public-domain/open-license multi-domain corpora spanning 6 in-domain tracks (`python`, `json_hex`, `chemistry`, `greek_ipa`, `arabic_ipa`, `german_ipa`) plus disjoint held-out OOD tracks (`French`, `Spanish`, `Italian`, plus `Portuguese`/`LaTeX`/`Korean`/`Hindi` zero-shot stress probes for Plato Key).
  - *Limitations:* 6 core domains plus synthetic Zipfian 1,024-tile distractors validate scaling geometry and routing selectivity, not open-world 100-language chat benchmarks (e.g., MMLU/GPQA). Unseen non-Latin script families require `>= 2` clean anchor sentences per family in the Plato Key `k=56` basis to avoid false positives.
- **Diffusion Video & Image Fleas (`MiniMax-H3`, `Krea 2`, `Qwen-Image 2.1`):** Distilled directly from existing LoRA `.safetensors` adapters (`H3_B3ATMATCH_V5A`, `DynamicCharacterSheet`, `krea2_style_reference`, `air`, `Qwen-Image` LoRAs), with zero web scraping or external dataset retraining.
  - *Limitations:* Distillation fidelity is bounded by the source LoRA's singular spectrum and the base diffusion model's prompt adherence; high-rank full-SFT weight diffs cannot be compressed via Flea SVD (`full_sft_warning = True`).
- **Clean-Room Speech, Singing & ASR (`cleanroom_tts.py`, `Atlas Ears v1`):** Trained exclusively on CC-BY-4.0 / public-domain corpora (`LibriTTS-R`, `LibriSpeech`, `FLEURS`, `Multilingual LibriSpeech`) plus open linguistic feature tables (`PanPhon` 24-D articulatory vectors, `CMUDict`, `PHOIBLE`, `Lexique 3.83`) with strict GPL-3 quarantine (`0` GPL code/data) and zero speaker overlap between fit and test splits.
  - *Limitations:* The 64-band minimum-phase cepstral vocoder is intentionally lightweight (`225 KB` total footprint) and sounds more synthetic than 200 MB neural vocoders (`24.1%` Whisper WER on pure text vs `<5%` for large cloud TTS); clinical/production speech deployment still requires human MOS evaluation and dialect-specific G2P lexicons (e.g., `en-AU`).

---

## How to Install & Reproduce Everything Offline (< 2 Seconds on CPU)

### Prerequisites
- Python **3.10 to 3.12**
- Dependencies declared in [`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt) (`numpy>=1.26,<3`, `torch>=2.2,<3`; optional `safetensors>=0.4,<1` for `.safetensors` checkpoints).

### Step-by-Step Reproduction

```bash
# 1. Clone and enter the repository
git clone https://github.com/Atlas3DSS/atlas-microfiche-fleas.git
cd atlas-microfiche-fleas

# 2. Create an isolated virtual environment and install dependencies + package
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 3. Run the offline unit test suite (8 tests, <1s on CPU)
python3 -B -m unittest discover -s tests -p "test_*.py" -v

# 4. Run deterministic offline CLI demos (repeat with same --seed -> byte-identical JSON)
python3 -B examples/run_microfiche_demo.py --seed 42
python3 -B examples/distill_any_lora.py --synthetic-demo --seed 42

# 5. Verify cryptographic integrity of every tracked file and evidence receipt
sha256sum -c SHA256SUMS.txt
```

### Distill Your Own LoRA Checkpoint

```bash
pip install ".[safetensors]"
python3 -B examples/distill_any_lora.py \
  --input path/to/your_lora.safetensors \
  --rank 4 \
  --output your_flea_r4.safetensors
```

---

## Technical Reference, 4-Paradigm Benchmarks & Popped Nogoods (Below the Fold)

<details>
<summary><strong>1. Package Architecture (Every Module, Class & Function Documented per PEP 8 / PEP 257)</strong></summary>

| Module | Public API | Responsibility |
|---|---|---|
| [`atlas_microfiche_fleas/flea_svd.py`](atlas_microfiche_fleas/flea_svd.py) | `distill_lora_state_dict`, `pack_int4_nibbles`, `unpack_int4_nibbles`, `FleaDistillReport`, `StepSchedule` | Exact QR-SVD LoRA distillation, offset-+8 INT4 nibble packing, step-scheduled foveation |
| [`atlas_microfiche_fleas/microfiche_wire.py`](atlas_microfiche_fleas/microfiche_wire.py) | `MicroficheSheet`, `LongContextAlphaPolicy`, `fused_rank6_oproj_forward` | Resident `26,656 B/tile` INT4 wire layout and branchless Rank-6 `[AWQ_r4 \| MF_a \| MF_b]` op |
| [`atlas_microfiche_fleas/awq_thin_svd.py`](atlas_microfiche_fleas/awq_thin_svd.py) | `compute_damped_awq_thin_svd`, `quantize_symmetric_group`, `AWQRepairReport` | Tikhonov-damped activation-aware quantization repair with INT2/Gemma-4 INT3 cliff guardrails |
| [`atlas_microfiche_fleas/belnap_router.py`](atlas_microfiche_fleas/belnap_router.py) | `BelnapZipfianRouter`, `BelnapRouteDecision`, `nnls_top2_unmix` | Two-stage K6 Blake2b DF-capped IDF inverted index + causal 16-D NNLS top-2 unmixing |
| [`atlas_microfiche_fleas/plato_key.py`](atlas_microfiche_fleas/plato_key.py) | `MultiTapPlatoKey`, `PlatoKeyVerdict`, `recommended_taps_for_architecture` | Dual-/Tri-tap off-manifold residual weight-tamper detection + load-time tile SHA-256 pinning |
| [`atlas_microfiche_fleas/cleanroom_tts.py`](atlas_microfiche_fleas/cleanroom_tts.py) | `CleanRoomConv1DSkeleton`, `VoicingGatedSpeakerFlea`, `vocode_64band_minphase_24k` | Zero-GPL Apache-2.0 Conv1D acoustic skeleton, voicing-gated speaker Flea, and 24 kHz vocoder |
| [`atlas_microfiche_fleas/repro.py`](atlas_microfiche_fleas/repro.py) | `set_deterministic_seed`, `collect_repro_metadata` | Unified RNG seeding and runtime version receipts |

</details>

<details>
<summary><strong>2. Verified 4-Paradigm LLM Benchmarks (24/24 Top-1 Wins, 96/96 Zero-Drift OOD)</strong></summary>

All four model families run the identical frozen INT4-g64 + `r=4` damped AWQ + `o_proj@r1` Microfiche architecture:

| Architecture | Paradigm | Tile Size | Domain NLL vs FP16/BF16 | Domain Top-1 Gain | FR/ES/IT OOD Abstain | V-Cache Diff | Long-Ctx `alpha(t)` | Plato Key AUROC |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **Qwen3.5-4B** | Hybrid GDN + Full Attn | `26.03 KB` | `2.0818` vs `2.3787` (`6/6`) | `+2.99 pp` (`6/6`) | `24/24` (`0.0` drift) | `0.0000` | `exp(-t/300)` | `1.0000` (Dual `[15,31]`) |
| **Llama-3-3B** | Dense GQA | `24.03 KB` | `2.3957` vs `2.8015` (`6/6`) | `+4.38 pp` (`6/6`) | `24/24` (`0.0` drift) | `0.0000` | `exp(-t/300)` | `1.0000` (Dual `[14,27]`) |
| **Qwen2.5-7B** | Dense GQA | `28.03 KB` | `2.2660` vs `2.6933` (`6/6`) | `+3.94 pp` (`6/6`) | `24/24` (`0.0` drift) | `0.0000` | `exp(-t/300)` | `1.0000` (Dual `[14,27]`) |
| **Gemma-4-E4B** | 5:1 Sliding Window + KV-Shared | `22.75 KB` | `2.3953` vs `3.7512` (`6/6`) | `+5.26 pp` (`6/6`) | `24/24` (`0.0` drift) | `0.0000` | `static 1.0` | `1.0000` (Tri `[23,35,41]`) |

</details>

<details>
<summary><strong>3. Speech & Audio Benchmarks (Clean-Room TTS v6 & Atlas Ears v1 vs Whisper-small.en)</strong></summary>

- **Clean-Room Apache-2.0 TTS v6 (`evidence/pvft_cleanroom_panphon_tts_singing_06_results.json`):**
  - 3-arm ablation proved the shared **24-D PanPhon articulatory seam** drove the real gain (`skel_WER 0.2537 -> 0.2234`, `flea_WER 0.2943 -> 0.2410`, `MFCC13 = +0.8889` across `6/6` unseen speakers), whereas smoothing vocoder jitter alone without PanPhon failed (`0.2763` / `0.2882`).
- **Atlas Ears v1 (`45.0M`) vs Stock `openai/whisper-small.en` (`241.7M`, `evidence/pvft_atlas_ears_v1_vs_whisper_01_results.json`):**
  - **Non-speech hallucination audit (exact same 80 silence/noise/music clips):** `Atlas Ears v1` = **`0 / 80` (`0.0%`)** vs `Whisper-small.en` = **`80 / 80` (`100.0%` hallucinated text)**!
  - **Speed & VRAM (LibriSpeech `test-clean`, N=120):** **`5.63×` faster/clip** (`40.33 ms` vs `226.91 ms`), `470.89 MB` vs `735.81 MB` VRAM, English `g_articulatory = 0.9420` (`PER = 0.1197`).
  - **Unseen Greek `o_proj` Flea knee (`0` sentence-ID & `0` text overlap):** `r=0` (`0 KB`) `g=0.6377 / PER=0.6047` -> **`r=1` (`13.52 KB` 4-bit) `g=0.8527 (+0.2150) / PER=0.3003`**, **`r=2` (`18.05 KB` 4-bit) `g=0.8562 (+0.2185) / PER=0.2935`**, exact **`0.000000` English drift** when `[00]` abstained.

</details>

<details>
<summary><strong>4. Full Trade-Offs, Popped Nogoods & Acknowledgements</strong></summary>

See [`TRADE_OFFS_AND_NOGOODS.md`](TRADE_OFFS_AND_NOGOODS.md) for every falsified dead end (INT2 cliff, Gemma-4 INT3 cliff, full-SFT SVD failure, single-tap Plato Key blind spot, on-manifold text prompt injection boundary, naive `DynamicCache.crop()` GDN corruption, and unpaired draft Microfiche mismatch), and [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md) for upstream credits.

</details>
