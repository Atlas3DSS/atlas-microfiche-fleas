# Acknowledgements & Upstream Provenance

`atlas-microfiche-fleas` builds on open models, corpora, and tooling from the broader research community. We ship zero stock upstream base model weights and zero third-party LoRA weights; all evaluation measurements were run on local open-weight models and corpora with upstream attribution preserved below.

- **Evaluated LLM Architectures:**
  - `Qwen/Qwen3.5-4B` & `Qwen/Qwen3.5-0.8B` (Hybrid Gated DeltaNet + GQA, Apache-2.0) — Alibaba Qwen Team
  - `Qwen/Qwen2.5-7B` (Dense GQA, Apache-2.0) — Alibaba Qwen Team
  - `meta-llama/Llama-3.2-3B` (Dense GQA, Llama 3.2 Community License) — Meta AI
  - `google/gemma-4-E4B-it` (5:1 Sliding-Window + KV-Shared + Per-Layer Embeddings, Gemma Terms of Use) — Google DeepMind
- **Evaluated Generative Pipelines (Distillation Tool Benchmarks):**
  - `MiniMax-H3` (`FL2VA`, `Ref2VA`, `Singularity v1.3`, `FP8_scaled`), `Krea 2`, `Qwen-Image 2.1`, `ComfyUI`
- **Clean-Room Speech & Phonetic Baseline (`#8039 v5`, Apache-2.0 / zero GPL):**
  - `LibriTTS-R` (`dev-clean` held-out splits, CC-BY-4.0) — Koizumi et al.
  - `CMU Pronouncing Dictionary` (`CMUdict`, BSD-2-Clause) — Carnegie Mellon University
  - `OpenAI Whisper` (MIT, used strictly as a frozen independent WER/timestamp evaluator; never trained into the TTS skeleton)
- **Mathematical & Systems Lineage:**
  - Belnap (1977) four-valued logic (`[00]`, `[01]`, `[10]`, `[11]`)
  - Activation-Aware Weight Quantization (Lin et al., MLSys 2024) & low-rank quantization repair
  - Blake2b keyed hashing (RFC 7693), PyTorch, NumPy, Safetensors, FFmpeg
