"""Tests for pure-NumPy/PyTorch DSP utilities (Slaney mel scale, energy, soft noise gate)."""

import numpy as np
import torch

from hsvc.audio import (
    apply_soft_noise_gate,
    compute_energy_100hz_torch,
    mel_filterbank,
    mel_frequencies,
)


def test_mel_frequencies_monotonic_and_bounds():
    freqs = mel_frequencies(n_mels=256, fmin=0.0, fmax=24000.0)
    assert freqs.shape == (256,)
    assert np.isclose(freqs[0], 0.0, atol=1e-9)
    assert np.isclose(freqs[-1], 24000.0, rtol=1e-6)
    assert np.all(np.diff(freqs) > 0)


def test_mel_filterbank_shape_nonnegative_and_slaney_norm():
    fb = mel_filterbank(sr=48000, n_fft=2048, n_mels=128, fmin=0.0, fmax=24000.0)
    assert fb.shape == (128, 1025)
    assert fb.dtype == np.float32
    assert np.all(fb >= 0.0)
    # Every band should have positive energy support
    assert np.all(fb.sum(axis=1) > 0.0)


def test_compute_energy_100hz_tracks_amplitude_and_hf():
    sr = 48000
    n_frames = 50
    t = np.arange(n_frames * (sr // 100), dtype=np.float32) / sr

    # Low frequency sine (200 Hz) vs high frequency sine (6000 Hz)
    low = torch.from_numpy(0.5 * np.sin(2 * np.pi * 200.0 * t))
    high = torch.from_numpy(0.5 * np.sin(2 * np.pi * 6000.0 * t))
    silence = torch.zeros_like(low)

    e_low, hf_low = compute_energy_100hz_torch(low, sr, n_frames)
    e_high, hf_high = compute_energy_100hz_torch(high, sr, n_frames)
    e_sil, hf_sil = compute_energy_100hz_torch(silence, sr, n_frames)

    assert e_low.shape == (1, n_frames)
    assert hf_low.shape == (1, n_frames)
    # Both sines have similar full-band RMS (~ -9 dBFS), far above silence (-120 dBFS)
    assert abs(float(e_low.mean()) - float(e_high.mean())) < 1.5
    assert float(e_sil.mean()) < -100.0
    # 6 kHz sine has vastly higher >3 kHz HF energy than 200 Hz sine
    assert float(hf_high.mean()) > float(hf_low.mean()) + 20.0


def test_soft_noise_gate_attenuates_quiet_floor_and_preserves_speech():
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    # First 0.5s loud tone (-12 dBFS), last 0.5s quiet hum (-60 dBFS)
    wav = np.zeros(sr, dtype=np.float32)
    wav[: sr // 2] = 0.25 * np.sin(2 * np.pi * 300.0 * t[: sr // 2])
    wav[sr // 2 :] = 0.001 * np.sin(2 * np.pi * 100.0 * t[sr // 2 :])

    # Threshold <= -95 disables gate
    passthrough = apply_soft_noise_gate(wav, sr, threshold_db=-100.0)
    assert np.allclose(passthrough, wav)

    gated = apply_soft_noise_gate(wav, sr, threshold_db=-45.0)
    assert gated.shape == wav.shape
    loud_in_rms = float(np.sqrt(np.mean(wav[: sr // 4] ** 2)))
    loud_out_rms = float(np.sqrt(np.mean(gated[: sr // 4] ** 2)))
    quiet_in_rms = float(np.sqrt(np.mean(wav[int(0.75 * sr) :] ** 2)))
    quiet_out_rms = float(np.sqrt(np.mean(gated[int(0.75 * sr) :] ** 2)))

    # Loud region preserved closely, quiet region attenuated substantially (>15 dB)
    assert abs(20.0 * np.log10(loud_out_rms / loud_in_rms)) < 0.5
    assert 20.0 * np.log10(quiet_out_rms / quiet_in_rms) < -15.0
