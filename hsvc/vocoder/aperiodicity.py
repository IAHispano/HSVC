"""Gain-invariant, sample-rate-independent 100 Hz aperiodicity (breathiness) and tension cues.

Computed directly on GPU from waveform and 100 Hz F0 in a single STFT pass.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

FRAME_RATE: int = 100
WINDOW_SECONDS: float = 0.04
MIN_HZ: float = 50.0
MAX_HZ: float = 8000.0
HARMONIC_LOBE_HZ: float = 52.0
HARMONIC_VIBRATO_RATIO: float = 0.025
HARMONIC_MAX_F0_FRAC: float = 0.40
FLOOR_DB: float = -30.0


def _harmonic_bands(
    audio: torch.Tensor, sample_rate: int, f0: torch.Tensor, frames: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute STFT power [B, bins, T] in 50-8000 Hz, harmonic weights, and fundamental mask."""
    hop = max(1, int(round(float(sample_rate) / float(FRAME_RATE))))
    window = max(64, int(round(WINDOW_SECONDS * float(sample_rate))))
    if window % 2 != 0:
        window += 1

    if audio.ndim == 3:
        audio = audio[:, 0]
    audio_f = audio.float()
    short = max(0, frames * hop - audio_f.shape[-1])
    padded = F.pad(audio_f, (window // 2, window // 2 + short))
    hann = torch.hann_window(window, device=audio_f.device, dtype=torch.float32)
    power = (
        torch.stft(
            padded,
            n_fft=window,
            hop_length=hop,
            win_length=window,
            window=hann,
            center=False,
            return_complex=True,
        )
        .abs()
        .square()[..., :frames]
    )

    freqs = torch.fft.rfftfreq(window, 1.0 / float(sample_rate)).to(audio_f.device)
    band = (freqs >= MIN_HZ) & (freqs <= min(MAX_HZ, float(sample_rate) * 0.49))
    power = power[:, band]
    freqs = freqs[band]

    f0_f = f0.float()
    if f0_f.shape[-1] < frames:
        f0_f = F.pad(f0_f, (0, frames - f0_f.shape[-1]))
    f0_f = f0_f[:, :frames]

    ratio = freqs[None, :, None] / f0_f.clamp_min(1.0)[:, None, :]
    nearest = ratio.round()
    distance = (ratio - nearest).abs() * f0_f[:, None, :]
    # Exclude the 40 ms Hann main lobe (+/-50 Hz) + proportional vibrato drift,
    # capped at 0.40 * F0 so inter-harmonic valley bins remain populated at low bass F0.
    lobe = (HARMONIC_LOBE_HZ + HARMONIC_VIBRATO_RATIO * freqs[None, :, None]).minimum(
        HARMONIC_MAX_F0_FRAC * f0_f.clamp_min(1.0)[:, None, :]
    )
    is_voiced_harm = (nearest >= 1) & (f0_f[:, None, :] > 1.0)
    periodic = torch.where(is_voiced_harm, (distance < lobe).float(), torch.zeros_like(distance))
    return power, periodic, nearest == 1


@torch.no_grad()
def compute_aperiodicity_tension_100hz(
    audio: torch.Tensor,
    sample_rate: int,
    f0: torch.Tensor,
    frames: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute aligned 100 Hz aperiodicity (breathiness) and vocal tension in a single STFT pass.

    Args:
        audio: Waveform tensor of shape ``[B, Samples]`` or ``[B, 1, Samples]`` at ``sample_rate``.
        sample_rate: Audio sampling rate in Hz.
        f0: 100 Hz pitch contour in Hz, shape ``[B, T]`` (0 for unvoiced).
        frames: Number of 100 Hz frames ``T`` to return.

    Returns:
        Tuple of ``(aperiodicity, tension)``, each of shape ``[B, frames]`` in float32:
            - ``aperiodicity`` in ``[-1, 1]`` (``-1`` = pure harmonic, ``+1`` = fully aperiodic/breathy).
            - ``tension`` centered per utterance around the speaker's median voiced harmonic tilt
              (positive = tense/pressed/bright upper harmonics, negative = relaxed/hooty, ``0`` unvoiced).
    """
    with torch.amp.autocast(device_type=audio.device.type, enabled=False):
        power, periodic, fundamental = _harmonic_bands(audio, sample_rate, f0, frames)

        # 1. Aperiodicity: fraction of band power sitting between harmonics
        between = 1.0 - periodic
        noise = (power * between).sum(dim=1) / between.sum(dim=1).clamp_min(1e-3) * float(power.shape[1])
        total = power.sum(dim=1)
        share = torch.where(total > 1e-8, noise / total.clamp_min(1e-10), torch.ones_like(total))
        share = share.clamp(1e-10, 1.0)
        db = (10.0 * torch.log10(share)).clamp(FLOOR_DB, 0.0)
        aper = db / (-FLOOR_DB / 2.0) + 1.0

        # 2. Tension: share of harmonic amplitude above the fundamental, median-centered per clip
        harmonic = (power * periodic).sum(dim=1)
        above = (power * periodic * (~fundamental).float()).sum(dim=1)
        t_share = (above / harmonic.clamp_min(1e-10)).sqrt().clamp(1e-4, 1.0 - 1e-4)
        voiced = harmonic > 1e-8
        t_val = torch.logit(t_share) * 0.1
        t_masked = t_val.masked_fill(~voiced, float("nan"))
        t_med = torch.nanmedian(t_masked, dim=1, keepdim=True).values.nan_to_num(0.0)
        tens = torch.where(voiced, (t_val - t_med).clamp(-3.0, 3.0), torch.zeros_like(t_val))

        return aper.float(), tens.float()
