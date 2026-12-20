"""Tests for pure-NumPy/PyTorch DSP utilities (Slaney mel scale, energy, soft noise gate)."""

import numpy as np
import torch

from hsvc.audio import (
    apply_soft_noise_gate,
    clean_hsvc_controls,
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


def test_compute_energy_100hz_hf_consistent_across_sample_rates():
    # A 5 kHz tone sits inside the >3 kHz band for 16k, 32k, 44.1k, and 48k.
    n_frames = 40
    hf_vals = {}
    for sr in (16000, 32000, 44100, 48000):
        t = np.arange(n_frames * (sr // 100), dtype=np.float32) / sr
        tone = torch.from_numpy(0.25 * np.sin(2 * np.pi * 5000.0 * t))
        _, hf = compute_energy_100hz_torch(tone, sr, n_frames)
        hf_vals[sr] = float(hf[0, 5:-5].median())
    for sr in (16000, 32000, 44100):
        assert abs(hf_vals[sr] - hf_vals[48000]) < 0.5, f"HF bias at {sr} Hz: {hf_vals}"


def test_clean_hsvc_controls_bridges_micro_dropouts_and_preserves_tails():
    T = 40
    f0 = torch.full((1, T), 180.0)
    vuv = torch.full((1, T), 0.75)
    e_db = torch.full((1, T), -18.0)
    hf_db = torch.full((1, T), -32.0)

    # 1. Isolated 2-frame voicing glitch mid-vowel with steady energy should be bridged
    f0[0, 12:14] = 0.0
    vuv[0, 12:14] = 0.02

    # 2. Voiceless stop closure (energy plunges 20 dB) must NOT be bridged
    f0[0, 22:24] = 0.0
    vuv[0, 22:24] = 0.01
    e_db[0, 22:24] = -40.0

    # 3. Smooth decaying tail below main floor (-46 dB, vuv=0.15) should stay voiced
    e_db[0, 30:33] = torch.tensor([-44.0, -47.0, -49.0])
    vuv[0, 30:33] = torch.tensor([0.16, 0.14, 0.11])
    f0[0, 30:33] = torch.tensor([176.0, 173.0, 170.0])

    # 4. Isolated 2-frame noise-floor hallucination in silence must still be removed
    e_db[0, 34:] = -70.0
    f0[0, 34:] = 0.0
    vuv[0, 34:] = 0.0
    f0[0, 36:38] = 250.0
    vuv[0, 36:38] = 0.4

    f0_c, vuv_c, _, _, _ = clean_hsvc_controls(f0, vuv, e_db, hf_db)
    assert float(f0_c[0, 12]) > 170.0 and float(f0_c[0, 13]) > 170.0
    assert float(vuv_c[0, 12]) > 0.3
    assert float(f0_c[0, 22]) == 0.0 and float(f0_c[0, 23]) == 0.0
    assert float(f0_c[0, 30]) > 160.0 and float(f0_c[0, 32]) > 160.0
    assert float(f0_c[0, 36]) == 0.0 and float(f0_c[0, 37]) == 0.0


def test_clean_hsvc_controls_quiet_calibration_preserves_room_noise_floor():
    T = 50
    f0 = torch.zeros((1, T))
    vuv = torch.zeros((1, T))
    # Quiet speech (-34 dBFS) with -50 dBFS room noise floor
    e_db = torch.full((1, T), -50.0)
    e_db[0, 10:35] = -34.0
    f0[0, 10:35] = 200.0
    vuv[0, 10:35] = 0.8
    hf_db = e_db - 10.0

    _, _, e_c, _, _ = clean_hsvc_controls(f0, vuv, e_db, hf_db, calibrate_quiet=True)
    # Active quiet speech is lifted near -15.5 dBFS, while room noise stays near -50 dBFS (not lifted +18 dB!)
    assert float(e_c[0, 20]) > -20.0
    assert float(e_c[0, 2]) < -46.0


def test_clean_hsvc_controls_active_level_stabilizes_quiet_loud_and_ignores_noise():
    T = 60
    # 1. Moderately quiet speech (-24 dBFS) and hot speech (-9 dBFS) both converge near -17.5 dBFS active RMS
    f0 = torch.zeros((2, T))
    vuv = torch.zeros((2, T))
    e_db = torch.full((2, T), -80.0)
    e_db[0, 10:45] = -24.0
    e_db[1, 10:45] = -9.0
    f0[:, 10:45] = 200.0
    vuv[:, 10:45] = 0.85
    hf_db = e_db - 12.0
    _, _, e_c, _, _ = clean_hsvc_controls(f0, vuv, e_db, hf_db, calibrate_quiet=True)
    assert abs(float(e_c[0, 25]) - (-17.5)) < 1.0
    assert abs(float(e_c[1, 25]) - (-17.5)) < 1.0

    # 2. Pure unvoiced flat noise must remain completely untouched
    f0_n = torch.zeros((1, T))
    vuv_n = torch.zeros((1, T))
    e_n = torch.full((1, T), -32.0)
    _, _, e_nc, _, _ = clean_hsvc_controls(f0_n, vuv_n, e_n, e_n - 8.0, calibrate_quiet=True)
    torch.testing.assert_close(e_nc, e_n)

    # 3. Continuous voiced singing with narrow dynamic range gets calibrated cleanly
    f0_s = torch.full((1, T), 330.0)
    vuv_s = torch.full((1, T), 0.9)
    e_s = torch.full((1, T), -25.0)
    _, _, e_sc, _, _ = clean_hsvc_controls(f0_s, vuv_s, e_s, e_s - 10.0, calibrate_quiet=True)
    assert abs(float(e_sc[0, 30]) - (-17.5)) < 0.5

    # 4. Dynamic peaky utterance respects p98 <= -10.5 dBFS headroom cap
    e_dyn = torch.full((1, T), -80.0)
    e_dyn[0, 10:45] = -24.0
    e_dyn[0, 20:22] = -12.0  # brief +12 dB peak above active body
    _, _, e_dc, _, _ = clean_hsvc_controls(f0[:1], vuv[:1], e_dyn, e_dyn - 12.0, calibrate_quiet=True)
    assert float(torch.quantile(e_dc, 0.98)) <= -10.4
