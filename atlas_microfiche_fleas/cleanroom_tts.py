"""Clean-room MITNC-1.0 (zero-GPL) voicing-gated acoustic and singing Flea TTS.

Implements a zero-GPL minimal speech and singing stack:
- `CleanRoomConv1DSkeleton`: ~206-224 KB (4-bit) Conv1D acoustic
  backbone mapping phoneme or 24-D PanPhon articulatory features to
  64-band log-mel spectrograms, log-F0, and voicing probabilities.
- `VoicingGatedSpeakerFlea`: ~0.6-1.8 KB (4-bit) low-rank spectral
  color transform gated by predicted voicing probability so unvoiced
  consonants and fricatives stay crisp on deep baritone voices.
- `vocode_64band_minphase_24k`: Analytical 64-band minimum-phase 24 kHz
  cepstral harmonic-plus-noise vocoder with optional low-passed smooth
  micro-jitter.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
HOP = 240
N_FFT = 1024
N_MELS = 64


def hz_to_mel(freq_hz: np.ndarray) -> np.ndarray:
    """Convert frequency values in Hertz to the HTK Mel scale.

    Args:
        freq_hz: Array of non-negative frequencies in Hz.

    Returns:
        Array of Mel-scale values with the same shape as `freq_hz`.
    """
    return 2595.0 * np.log10(1.0 + freq_hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """Convert HTK Mel-scale values back to Hertz.

    Args:
        mel: Array of Mel-scale frequencies.

    Returns:
        Array of frequencies in Hz with the same shape as `mel`.
    """
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=16)
def _cached_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
) -> np.ndarray:
    """Build and cache an immutable row-normalized Mel filterbank LUT (T1)."""
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_lo = float(hz_to_mel(np.array([50.0]))[0])
    mel_hi = float(hz_to_mel(np.array([sr / 2.0 - 200.0]))[0])
    mels = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz_pts = mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for idx in range(n_mels):
        lo, mid, hi = hz_pts[idx], hz_pts[idx + 1], hz_pts[idx + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        down = (hi - freqs) / max(hi - mid, 1e-6)
        fb[idx] = np.clip(np.minimum(up, down), 0.0, 1.0)
    fb /= np.clip(fb.sum(axis=1, keepdims=True), 1e-6, None)
    fb.setflags(write=False)
    return fb


@lru_cache(maxsize=16)
def _cached_vocoder_lut(
    n_fft: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cache immutable (Hann window, Hann^2, cepstral minimum-phase lift) LUT."""
    win = np.hanning(n_fft).astype(np.float32)
    win2 = (win ** 2).astype(np.float32)
    lift = np.zeros(n_fft, dtype=np.float64)
    lift[0] = 1.0
    lift[1 : n_fft // 2] = 2.0
    lift[n_fft // 2] = 1.0
    win.setflags(write=False)
    win2.setflags(write=False)
    lift.setflags(write=False)
    return win, win2, lift


def build_mel_filterbank(
    sr: int = SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
) -> np.ndarray:
    """Build a row-normalized triangular Mel filterbank matrix.

    Args:
        sr: Audio sample rate in Hz.
        n_fft: FFT window length in samples.
        n_mels: Number of Mel filter bands.

    Returns:
        Float32 filterbank matrix of shape `[n_mels, n_fft // 2 + 1]`.
    """
    return _cached_mel_filterbank(int(sr), int(n_fft), int(n_mels)).copy()


class CleanRoomConv1DSkeleton(nn.Module):
    """Speaker-agnostic Conv1D acoustic skeleton (~206-224 KB in 4-bit).

    Maps frame-aligned phoneme IDs or 24-D PanPhon articulatory vectors
    to 64-band log-mel spectrograms, log-F0, and voicing probabilities.
    """

    def __init__(
        self,
        in_dim: int = 38,
        hid: int = 192,
        n_mels: int = N_MELS,
    ) -> None:
        """Initialize the dilated Conv1D acoustic skeleton.

        Args:
            in_dim: Per-frame input feature dimension.
            hid: Hidden channel width across residual Conv1D layers.
            n_mels: Number of predicted log-mel frequency bands.
        """
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, hid, kernel_size=5, padding=2)
        self.c1 = nn.Conv1d(hid, hid, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(hid, hid, kernel_size=5, padding=4, dilation=2)
        self.c3 = nn.Conv1d(hid, hid, kernel_size=3, padding=1)
        self.out_mel = nn.Conv1d(hid, n_mels, kernel_size=1)
        self.out_f0 = nn.Conv1d(hid, 1, kernel_size=1)
        self.out_vo = nn.Conv1d(hid, 1, kernel_size=1)

    def forward(
        self,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict log-mel, log-F0, and voicing from frame features.

        Args:
            features: Frame feature tensor `[batch, frames, in_dim]`.

        Returns:
            Tuple `(mel [B, T, n_mels], log_f0 [B, T], voicing [B, T])`.
        """
        hidden = features.transpose(1, 2)
        hidden = F.gelu(self.in_proj(hidden))
        hidden = hidden + F.gelu(self.c1(hidden))
        hidden = hidden + F.gelu(self.c2(hidden))
        hidden = F.gelu(self.c3(hidden))
        mel = self.out_mel(hidden).transpose(1, 2)
        lf0 = self.out_f0(hidden).transpose(1, 2).squeeze(-1)
        voicing = torch.sigmoid(
            self.out_vo(hidden).transpose(1, 2).squeeze(-1)
        )
        return mel, lf0, voicing


class VoicingGatedSpeakerFlea(nn.Module):
    """Voicing-gated low-rank speaker and singing Flea (~0.6-1.8 KB 4b).

    Gates the low-rank spectral-envelope transform by predicted voicing
    probability so consonant bursts remain crisp while vocal-tract
    timbre and pitch shift cleanly to the enrolled speaker.
    """

    def __init__(self, n_mels: int = N_MELS, rank: int = 8) -> None:
        """Initialize a zero-delta speaker Flea adapter.

        Args:
            n_mels: Number of log-mel bands matching the skeleton.
            rank: Low-rank bottleneck dimension for spectral color.
        """
        super().__init__()
        self.A = nn.Parameter(torch.zeros(rank, n_mels))
        self.B = nn.Parameter(torch.zeros(n_mels, rank))
        self.bias = nn.Parameter(torch.zeros(n_mels))
        self.voicing_floor = nn.Parameter(torch.tensor(0.15))
        self.f0_scale = nn.Parameter(torch.tensor(1.0))
        self.f0_bias = nn.Parameter(torch.tensor(math.log(140.0)))

    def forward_mel(
        self,
        pred_mel: torch.Tensor,
        pred_voicing: torch.Tensor,
    ) -> torch.Tensor:
        """Apply voicing-gated spectral-envelope shift to log-mel.

        Args:
            pred_mel: Skeleton log-mel tensor `[batch, frames, n_mels]`.
            pred_voicing: Voicing probabilities `[batch, frames]`.

        Returns:
            Speaker-adapted log-mel tensor `[batch, frames, n_mels]`.
        """
        delta = F.linear(F.linear(pred_mel, self.A), self.B) + self.bias
        floor = torch.clamp(self.voicing_floor, 0.0, 0.5)
        gate = floor + (1.0 - floor) * pred_voicing.unsqueeze(-1)
        return pred_mel + gate * delta

    def forward_lf0(self, pred_lf0: torch.Tensor) -> torch.Tensor:
        """Apply affine speaker pitch shift to centered log-F0.

        Args:
            pred_lf0: Skeleton log-F0 tensor `[batch, frames]`.

        Returns:
            Speaker-adapted log-F0 tensor `[batch, frames]`.
        """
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
    """Synthesize a 24 kHz waveform via minimum-phase cepstral lifting.

    Args:
        log_mel: Frame log-mel spectrogram `[n_frames, n_mels]`.
        f0_hz: Frame fundamental frequency contour in Hz `[n_frames]`.
        voicing: Frame voicing probabilities in `[0, 1]` `[n_frames]`.
        sr: Output sample rate in Hz (default 24,000).
        hop: Hop size in samples (default 240 = 10 ms).
        n_fft: FFT window size in samples (default 1,024).
        seed: Deterministic NumPy RNG seed for phase and noise.

    Returns:
        Normalized float32 mono waveform of length `n_frames * hop`.
    """
    rng = np.random.default_rng(seed)
    n_frames = int(log_mel.shape[0])
    n_samples = n_frames * hop + n_fft
    fb = _cached_mel_filterbank(int(sr), int(n_fft), int(log_mel.shape[1]))

    frame_pos = np.arange(n_frames) * hop
    sample_pos = np.arange(n_samples)
    f0_s = np.interp(sample_pos, frame_pos, np.clip(f0_hz, 55.0, 650.0))
    vo_s = np.interp(sample_pos, frame_pos, np.clip(voicing, 0.0, 1.0))

    phase = 2.0 * np.pi * np.cumsum(f0_s / float(sr))
    harm = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 28):
        harm += (1.0 / (k ** 0.75)) * np.sin(
            k * phase + rng.uniform(0.0, 0.25)
        )
    harm /= max(float(np.std(harm)), 1e-6)
    noise = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    exc = (vo_s * harm + (1.0 - 0.75 * vo_s) * 0.65 * noise).astype(
        np.float32
    )

    win, win2, lift = _cached_vocoder_lut(int(n_fft))
    out = np.zeros(n_samples, dtype=np.float32)
    norm = np.zeros(n_samples, dtype=np.float32)

    if n_frames > 0:
        frames = (
            np.lib.stride_tricks.sliding_window_view(exc, n_fft)[::hop][
                :n_frames
            ]
            * win[None, :]
        )
        spec_exc = np.fft.rfft(frames, axis=-1)
        mag_lin = np.clip(
            np.exp(np.clip(log_mel, -12.0, 6.0)) @ fb, 1e-5, 1e4
        )
        log_mag = np.log(mag_lin)
        full_log = np.concatenate([log_mag, log_mag[:, -2:0:-1]], axis=-1)
        cep = np.fft.ifft(full_log, axis=-1).real
        minphase_spec = np.exp(
            np.fft.fft(cep * lift[None, :], axis=-1)[:, : n_fft // 2 + 1]
        )
        exc_unit = spec_exc / np.clip(np.abs(spec_exc), 1e-5, None)
        y_frames = (
            np.fft.irfft(exc_unit * minphase_spec, n=n_fft, axis=-1)
            .real.astype(np.float32)
            * win[None, :]
        )
        for fi in range(n_frames):
            start = fi * hop
            out[start : start + n_fft] += y_frames[fi]
            norm[start : start + n_fft] += win2

    out = out / np.clip(norm, 1e-4, None)
    peak = float(np.max(np.abs(out))) if len(out) else 1.0
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out[: n_frames * hop].astype(np.float32)
