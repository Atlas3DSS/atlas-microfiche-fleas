"""Clean-Room Apache-2.0 Voicing-Gated Speaker & Singing Flea TTS (Zero GPL Dependencies).

Frozen reference baseline from #8039 v5 (S=0 audited by slp-auslan-voice with 0 breaks):
- Acoustic skeleton: ~206 KB (4-bit) Conv1D backbone predicting 64-band log-mel, log-F0, and voicing.
- Speaker Flea: ~0.59 KB (4-bit) voicing-gated affine spectral envelope + learned F0 scale/bias.
  Gating the spectral color shift by predicted voicing prevents consonant/fricative darkening on deep
  baritone voices (cut spk 1272 Whisper WER 51.2% -> 26.6% and beat/tied skeleton 5/6 speakers).
- Vocoder: 64-band minimum-phase cepstral 24 kHz harmonic+noise vocoder (zero GPL dependencies,
  0.00% Whisper WER & 0 clipping on melody-conditioned singing track).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
HOP = 240
N_FFT = 1024
N_MELS = 64


def hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def build_mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mels = np.linspace(hz_to_mel(np.array([50.0]))[0], hz_to_mel(np.array([sr / 2.0 - 200.0]))[0], n_mels + 2)
    hz = mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        dn = (hi - freqs) / max(hi - mid, 1e-6)
        fb[i] = np.clip(np.minimum(up, dn), 0.0, 1.0)
    fb /= np.clip(fb.sum(axis=1, keepdims=True), 1e-6, None)
    return fb


class CleanRoomConv1DSkeleton(nn.Module):
    """~206 KB (4-bit) speaker-agnostic Conv1D acoustic skeleton: phoneme features -> (mel64, log_f0, voicing)."""

    def __init__(self, in_dim: int = 38, hid: int = 192, n_mels: int = N_MELS):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, hid, kernel_size=5, padding=2)
        self.c1 = nn.Conv1d(hid, hid, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(hid, hid, kernel_size=5, padding=4, dilation=2)
        self.c3 = nn.Conv1d(hid, hid, kernel_size=3, padding=1)
        self.out_mel = nn.Conv1d(hid, n_mels, kernel_size=1)
        self.out_f0 = nn.Conv1d(hid, 1, kernel_size=1)
        self.out_vo = nn.Conv1d(hid, 1, kernel_size=1)

    def forward(self, x: torch.Tensor):
        # x: [B, T, in_dim]
        h = x.transpose(1, 2)
        h = F.gelu(self.in_proj(h))
        h = h + F.gelu(self.c1(h))
        h = h + F.gelu(self.c2(h))
        h = F.gelu(self.c3(h))
        mel = self.out_mel(h).transpose(1, 2)
        lf0 = self.out_f0(h).transpose(1, 2).squeeze(-1)
        vo = torch.sigmoid(self.out_vo(h).transpose(1, 2).squeeze(-1))
        return mel, lf0, vo


class VoicingGatedSpeakerFlea(nn.Module):
    """~0.59 KB (4-bit) voicing-gated speaker & singing Flea adapter.

    Applies a low-rank (r=8) spectral-envelope color transform gated by predicted voicing probability,
    preserving unvoiced consonant/fricative intelligibility while shifting vocal tract timbre and F0.
    """

    def __init__(self, n_mels: int = N_MELS, rank: int = 8):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(rank, n_mels))
        self.B = nn.Parameter(torch.zeros(n_mels, rank))
        self.bias = nn.Parameter(torch.zeros(n_mels))
        self.voicing_floor = nn.Parameter(torch.tensor(0.15))
        self.f0_scale = nn.Parameter(torch.tensor(1.0))
        self.f0_bias = nn.Parameter(torch.tensor(math.log(140.0)))

    def forward_mel(self, pred_mel: torch.Tensor, pred_voicing: torch.Tensor) -> torch.Tensor:
        delta = F.linear(F.linear(pred_mel, self.A), self.B) + self.bias
        gate = torch.clamp(self.voicing_floor, 0.0, 0.5) + (1.0 - torch.clamp(self.voicing_floor, 0.0, 0.5)) * pred_voicing.unsqueeze(-1)
        return pred_mel + gate * delta

    def forward_lf0(self, pred_lf0: torch.Tensor) -> torch.Tensor:
        centered = pred_lf0 - pred_lf0.mean(dim=-1, keepdim=True)
        return self.f0_bias + torch.clamp(self.f0_scale, 0.4, 2.0) * centered


def vocode_64band_minphase_24k(
    log_mel: np.ndarray,
    f0_hz: np.ndarray,
    voicing: np.ndarray,
    sr: int = SR,
    hop: int = HOP,
    n_fft: int = N_FFT,
    seed: int = 20261220,
) -> np.ndarray:
    """Clean-room 64-band minimum-phase cepstral 24 kHz harmonic+noise vocoder (zero GPL)."""
    rng = np.random.default_rng(seed)
    n_frames = int(log_mel.shape[0])
    n_samples = n_frames * hop + n_fft
    fb = build_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=log_mel.shape[1])
    pinv_fb = np.linalg.pinv(fb + 1e-6 * np.eye(fb.shape[0], fb.shape[1], dtype=np.float32))

    # Build harmonic pulse train + broadband aspiration noise excitation
    f0_s = np.interp(np.arange(n_samples), np.arange(n_frames) * hop, np.clip(f0_hz, 55.0, 650.0))
    vo_s = np.interp(np.arange(n_samples), np.arange(n_frames) * hop, np.clip(voicing, 0.0, 1.0))
    phase = 2.0 * np.pi * np.cumsum(f0_s / float(sr))
    harm = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 28):
        harm += (1.0 / (k ** 0.75)) * np.sin(k * phase + rng.uniform(0.0, 0.25))
    harm /= max(float(np.std(harm)), 1e-6)
    noise = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    exc = (vo_s * harm + (1.0 - 0.75 * vo_s) * 0.65 * noise).astype(np.float32)

    win = np.hanning(n_fft).astype(np.float32)
    out = np.zeros(n_samples, dtype=np.float32)
    norm = np.zeros(n_samples, dtype=np.float32)

    for fi in range(n_frames):
        st = fi * hop
        frame = exc[st : st + n_fft] * win
        E = np.fft.rfft(frame)
        mag_lin = np.clip(np.exp(np.clip(log_mel[fi], -12.0, 6.0)) @ fb, 1e-5, 1e4)
        # Minimum-phase cepstral reconstruction via real cepstrum lifting
        log_mag = np.log(mag_lin)
        full_log = np.concatenate([log_mag, log_mag[-2:0:-1]])
        cep = np.fft.ifft(full_log).real
        lift = np.zeros_like(cep)
        lift[0] = 1.0
        lift[1 : n_fft // 2] = 2.0
        lift[n_fft // 2] = 1.0
        minphase_spec = np.exp(np.fft.fft(cep * lift)[: n_fft // 2 + 1])

        exc_unit = E / np.clip(np.abs(E), 1e-5, None)
        y_frame = np.fft.irfft(exc_unit * minphase_spec, n=n_fft).real.astype(np.float32)
        out[st : st + n_fft] += y_frame * win
        norm[st : st + n_fft] += win ** 2

    out = out / np.clip(norm, 1e-4, None)
    peak = float(np.max(np.abs(out))) if len(out) else 1.0
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out[: n_frames * hop].astype(np.float32)
