# Measured Trade-Offs & Popped Nogoods (`S = 0` Failure Ledger)

Every primitive in this repository was tested against pre-registered binary kill gates (`0444` JSON receipts in `evidence/`). Epistemic tag: `certifies_zero_unknowns: false` — all wins and dead ends below are bounded to the tested models, datasets, and finite sample sizes (active LLM interventions scoped `<= 4B`; historical `Qwen2.5-7B` evaluation rows in sealed `0444` receipts are archived pre-policy records with `active_deployment_claim: false`). Below are the exact compression-vs-fidelity knees where Fleas and Microfiche hold, and the exact failure modes where they break.

---

## 1. Where Fleas & Microfiche Win vs. Where Monoliths Still Win

### A. Generative LoRA Distillation (`flea_svd.py`)
- **Sweet spot (`100×–200×` compression):** Multi-LoRA inference stacks where each LoRA has a fast-decaying singular spectrum (turbo distillers, beat-sync audio-reactive adapters, style/lighting adapters, refiner sharpeners).
  - `MiniMax-H3 Ref2VA` 3-LoRA stack (`2,254 MB` -> `22.2 MB` @ `r=4`, `101×`): preserves `>=0.98` audio cosine and `>=0.90` video cosine while cutting 4-step wall time.
  - `MiniMax-H3 FP8_scaled` (`2,254 MB` -> `31.5 MB`, `72×`): `vid_cos=0.9944`, `aud_cos=0.9843`, `26.98 dB` RGB PSNR, `-66 ms` wall time.
  - `MiniMax-H3 Hybrid 768p` (`7,703 MB` -> `40.7 MB`, `189×`): works once step-scheduled `[0.0, 0.55]` breaks refiner copy-lock (`vFree=0.8511` vs `0.3243`).
- **Known fidelity trade-offs (do not hide):**
  - **Ultra-compression (`200×–380×`, `r=2`):** Retains primary motion/rhythm structure (`aud_cos ~0.95–0.98`) but softens micro-texture, hand anatomy, and fine high-frequency detail (`RGB PSNR` drops ~`2–4 dB` relative to `r=4`).
  - **Discrete spatial/layout LoRAs (`DynamicCharacterSheet`, `Krea 2`):** Uniform low rank (`r=16+16+12`) degrades multi-panel character-sheet geometry (`0.9454` mean cos); adaptive rank allocation (`r=32` layout + `r=8` style + `r=4` atmosphere = `74.9 MB`, `20.4×`) recovers `+1.79 dB` PSNR (`0.9587` cos, `#8188`).
  - **Base-pipeline ceiling:** A Flea faithfully tracks its teacher LoRA stack on the base diffusion model; it does **not** fix upstream base-model artifacts (e.g., `2-NFE` motion smear or short `39`-frame `1.625 s` audio truncation outside MiniMax-H3's native `124`-frame `17k+5` trained grid).

### B. LLM Microfiche + Damped AWQ (`microfiche_wire.py`, `awq_thin_svd.py`, `belnap_router.py`)
- **Sweet spot (`<= 4B` active scope):** Domain-specialized serving on `INT4-g64` compressed weights (`3.76×` smaller than FP16/BF16) across up to `1,024` resident domains (`26.03 MB` total VRAM for `1,024` `o_proj@r1` tiles) with `0.000000` measured OOD drift (`0-ULP` logit diff when Belnap `[00]` routes zero adapter weight on tested OOD inputs).
- **Known trade-offs:**
  - **OOD quantization floor:** Even with `0.000000` measured Microfiche drift (`0-ULP` on `[00]` abstain) on tested French/Spanish/Italian OOD prose, the underlying `INT4-g64 + r=4 AWQ` base pays a small `+0.048` to `+0.067` nat OOD tax vs full FP16 (`INT3-g32` pays `+0.485` nats on Qwen3.5-4B and `+6.064` nats on Gemma-4-E4B).
  - **Mixed-domain `[11]` superposition cap:** Branchless Rank-6 `[AWQ_r4 | w_a*MF_a | w_b*MF_b]` caps active simultaneous tiles at `<=2` per token (`10.13 us` CUDA Graph vs `9.80 us` Rank-5). Blending `>=3` domains simultaneously falls back to top-2 NNLS weights.
  - **Long-context architecture split:** Full-context `<= 4B` models (`Qwen3.5-4B` GDN, `Llama-3-3B`; plus archived historical `Qwen2.5-7B` pre-cap record) suffer tail drag under static `alpha=1.0` once KV-cached in-context induction heads warm up — they require `alpha(t) = exp(-t_seg / 300)` (`12/12` active `<= 4B` wins; `18/18` including archived `7B`). Conversely, `5:1` sliding-window `Gemma-4-E4B` (`W=512`) evicts >512 tokens and drops `+0.72` nats if decayed — it requires `static alpha=1.0` (`6/6` wins).

---

## 2. Popped Nogoods — Verified Dead Ends (Do Not Rebuild)

| Run ID | Hypothesis Tested | Measured Result | Engineering Rule Locked |
|---|---|---|---|
| `#8058` | `INT2` weight quantization + `r=32` AWQ + Microfiche on `Qwen3.5-4B` | NLL `9.133 -> 5.249` (AWQ) `-> 3.324` (`+0.946` behind FP16, `0/6` domains) | **NO INT2.** Hard floor is `INT4-g64` default / `INT3-g32` Qwen-only edge. |
| `#8184` | `INT3-g32` + damped `r=4` AWQ on `Gemma-4-E4B` | Raw `8.134 -> 7.997` damped AWQ (`+6.064` nat OOD tax) | **INT4-g64 ONLY on Gemma-4.** `INT3` cliff is real physics, not an AWQ bug. |
| `#8182` | Undamped `1.0 / Sx` AWQ weighting without `sqrt(Sm)` balancing | AWQ recovery collapsed to `4.02%` due to near-zero `Sx` blow-up | **Always damp (`0.04 * mean(Sx^2)`) + `sqrt(Sm)` balance** before 4-bit pack. |
| `#8071` | SVD Flea extraction on full-weight SFT diffs (`185` matrices) | Top-rank SVD captured only `2.03%` Frobenius energy (`MC1 FLOP`) | **LoRA adapters only, never full-SFT weight diffs.** |
| `#8046` | Detecting pure text prompt injection via Plato Key residual subspace | Off-manifold AUROC `0.1736` (Mahalanobis `0.5972`) — prompt injection stays ON-manifold | **Plato Key = weight/adapter tamper only.** Use deterministic ExecVL / structural gates for text injection. |
| `#8094` | Single-tap `L19` Plato Key against downstream `L27` weight tamper | `L19` blind spot = `0.5000` AUROC (`#8160` confirmed same for KV-shared `Gemma-4`) | **Always Multi-Tap:** Dual-Tap `[L_mid, L_last]` (GQA/GDN) or Tri-Tap `[L_mid, L_kv_mid, L_last]` (KV-shared). |
| `#8060` | Per-tile z-score (`std_tile` division) Plato Key compensation | Overall AUROC dropped `0.9838 -> 0.9554` (small-sample `std_tile` noise) | **Additive per-tile mean offset ONLY** on single tiles; RAW + SHA-256 on `[11]`. |
| `#8053` | Unpaired corpus-CE Microfiche / HashTrace bias on speculative draft alone | Acceptance dropped `-6.52%` (`3.091 -> 2.890`, `1/6` improved) | **Lockstep paired target-distilled draft tiles ONLY** (`#8116`: `+9.97%`, `5/6` wins). |
| `#8131` | Unconstrained `1,024`-candle 16-D NNLS routing without Stage-1 shortlist | Collapsed to `8/48` (`16.7%`) pure and `0/60` mixed (`3.254 > 3.202` FP16) | **Mandatory 2-Stage:** DF-capped (`<=32`) IDF HashTrace top-`<=4` shortlist -> Stage-2 NNLS. |
| `#8125` | Collapsing 2 active `[11]` tiles into one Rank-1 tile via SVD | Lost `26.8%` energy (`+0.0361` NLL penalty) | **Use branchless Rank-6 `[AWQ4 \| MF_a \| MF_b]`** (`+0.33 us`, `0.00004` NLL diff). |
| `#8143` | Naive `DynamicCache.crop()` speculative rollback on Hybrid GDN (`Qwen3.5`) | `94/192` (`48.96%`!) silent corruption when recurrent GDN state is not restored | **Explicit GDN `recurrent_state` ring buffer** (and `W+K` commit-only evict + FP32 verify accum on `Gemma-4`, `#8175`). |
| `#8017` | Periodic `SE(d)` (rotation + translation) OOD projection vs pure `SO(d)` | `SE(d)` error `5.97` vs pure `SO(d)` `2.96` (`K3 FLOP`) | **Pure `SO(d)` / rigid Procrustes only**; drop translation term. |
| `#8048` | Layer-12 off-manifold curvature surprise token skip | Negative correlation `r = -0.4737` (`CS1/CS2 FLOP`) | **Do not build curvature-based layer skipping.** |
| `#8178` | Mounting 5.6 GB 2K Refiner at `[0.70, 0.70]` on Hybrid Ref2VA 2-NFE | Copy-locked `<Picture 1>`'s front pose (`motion=0.022`, `vFree=0.324`) | **Step-schedule `[0.0, 0.55]`** (`#8180`: skips step 0, `vFree=0.8511`). |
