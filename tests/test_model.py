"""Tests for HSVCGenerator, multi-SR adaptation, checkpoint export/load, silence floor, and ReferenceEncoder."""

import numpy as np
import pytest
import torch

from hsvc import (
    HSVCConfig,
    HSVCGenerator,
    HSVCReferenceEncoder,
    HSVCReferenceEncoderConfig,
    is_hsvc_checkpoint,
)


def _tiny_config(sr: int = 48000) -> HSVCConfig:
    stft = HSVCConfig.stft_params_for_sr(sr, ref_sr=48000)
    return HSVCConfig(
        sample_rate=stft["sample_rate"],
        ref_sample_rate=48000,
        hop_in=stft["hop_in"],
        hop_dec=stft["hop_dec"],
        win_dec=stft["win_dec"],
        n_fft_dec=stft["n_fft_dec"],
        n_erb_bands=64,
        erb_2d_bins=32,
        num_speakers=8,
        content_dim=768,
        bottleneck_dim=64,
        hidden_dim=64,
        spk_dim=64,
        num_protos=4,
        n_enc_layers=2,
        n_dec_1d_layers=2,
        n_spec_2d_layers=2,
        spec_2d_channels=16,
        use_spec_res=False,
    )


def _make_dummy_inputs(batch: int = 2, frames: int = 24, voiced: bool = True):
    content = torch.randn(batch, frames, 768)
    f0 = torch.full((batch, frames), 220.0 if voiced else 0.0)
    vuv = torch.full((batch, frames), 0.95 if voiced else 0.0)
    energy = torch.full((batch, frames), -18.0 if voiced else -95.0)
    hf_energy = torch.full((batch, frames), -28.0 if voiced else -95.0)
    sid = torch.zeros(batch, dtype=torch.long)
    return content, f0, vuv, energy, hf_energy, sid


def test_generator_forward_and_bottleneck():
    cfg = _tiny_config(48000)
    model = HSVCGenerator(cfg).eval()
    content, f0, vuv, energy, hf, sid = _make_dummy_inputs(batch=2, frames=20)
    with torch.no_grad():
        wav, z, final_turns = model(content, f0, vuv, energy, hf, sid, return_bottleneck=True)
    assert wav.shape == (2, 1, 20 * cfg.hop_in)
    assert z.shape == (2, 20, cfg.bottleneck_dim)
    assert final_turns.shape == (2, 1)
    assert torch.isfinite(wav).all()
    assert torch.isfinite(final_turns).all()


def test_generator_silence_floor_below_100dbfs():
    cfg = _tiny_config(48000)
    model = HSVCGenerator(cfg).eval()
    content, f0, vuv, energy, hf, sid = _make_dummy_inputs(batch=1, frames=30, voiced=False)
    with torch.no_grad():
        wav = model(content, f0, vuv, energy, hf, sid)
    rms = float(torch.sqrt(wav.pow(2).mean() + 1e-24))
    dbfs = 20.0 * np.log10(max(rms, 1e-12))
    assert dbfs < -100.0, f"Expected digital silence <-100 dBFS, got {dbfs:.2f} dBFS"


@pytest.mark.parametrize("target_sr", [24000, 32000, 40000, 44100, 48000])
def test_universal_multi_sr_adaptation(target_sr: int):
    cfg = _tiny_config(48000)
    model = HSVCGenerator(cfg).eval()
    model.adapt_sample_rate(target_sr)
    assert model.config.sample_rate == target_sr
    content, f0, vuv, energy, hf, sid = _make_dummy_inputs(batch=1, frames=16)
    with torch.no_grad():
        wav = model(content, f0, vuv, energy, hf, sid)
    assert wav.shape == (1, 1, 16 * model.config.hop_in)
    assert torch.isfinite(wav).all()


@pytest.mark.parametrize("fp16", [False, True])
def test_package_export_and_reload(tmp_path, fp16: bool):
    cfg = _tiny_config(48000)
    model = HSVCGenerator(cfg).eval()
    pkg_path = tmp_path / f"tiny_{'fp16' if fp16 else 'fp32'}.pth"
    speaker_map = {"alice": 0, "bob": 1}
    model.export_package(str(pkg_path), speaker_map=speaker_map, fp16=fp16, metadata={"epoch": 5, "step": 100})

    raw = torch.load(str(pkg_path), map_location="cpu", weights_only=True)
    assert is_hsvc_checkpoint(raw)
    assert not is_hsvc_checkpoint({"architecture": "rvc"})

    loaded, loaded_map = HSVCGenerator.from_package(str(pkg_path), device="cpu", target_sr=32000)
    assert loaded.config.sample_rate == 32000
    assert loaded_map == speaker_map


def test_reference_encoder_one_shot_integration(tmp_path):
    cfg = _tiny_config(48000)
    gen = HSVCGenerator(cfg).eval()
    ref_cfg = HSVCReferenceEncoderConfig(
        sample_rate=48000, n_mels=80, channels=64, spk_dim=cfg.spk_dim, num_protos=cfg.num_protos
    )
    enc = HSVCReferenceEncoder(ref_cfg).eval()
    ref_wav = np.random.randn(48000).astype(np.float32) * 0.05
    global_emb, proto_vals = enc.encode_audio(ref_wav, 48000)
    assert global_emb.shape == (1, cfg.spk_dim)
    assert proto_vals.shape == (1, cfg.num_protos, cfg.spk_dim)

    content, f0, vuv, energy, hf, sid = _make_dummy_inputs(batch=1, frames=16)
    with torch.no_grad():
        out = gen(content, f0, vuv, energy, hf, sid, ref_timbre=(global_emb, proto_vals))
    assert out.shape == (1, 1, 16 * cfg.hop_in)
    assert torch.isfinite(out).all()

    enc_path = tmp_path / "ref_enc.pth"
    enc.export_package(str(enc_path))
    enc2 = HSVCReferenceEncoder.from_package(str(enc_path), device="cpu")
    g2, p2 = enc2.encode_audio(ref_wav, 48000)
    assert torch.allclose(global_emb, g2, atol=1e-5)
    assert torch.allclose(proto_vals, p2, atol=1e-5)


def test_synthesis_tapers_preserve_unvoiced_midband_and_lower_harmonics():
    from hsvc.vocoder.spectral import synthesis_artifact_gains

    f0 = torch.tensor([[0.0, 0.0, 0.0, 400.0, 400.0, 400.0, 400.0, 400.0]])
    confidence = torch.tensor([[0.0, 0.0, 0.0, 0.1, 0.9, 0.9, 0.9, 0.9]])
    nyquist = 24000.0
    frequency = torch.tensor([40.0, 200.0, 800.0, 8000.0, 12000.0, nyquist])[None, :, None]
    harmonic, noise = synthesis_artifact_gains(f0, confidence, frequency, 8, nyquist)
    assert harmonic[0, 0, 3] == 1
    assert harmonic[0, 4, 3] < 0.1
    assert harmonic[0, 4, -1] == 1
    assert noise[0, 0, -1] == 0
    assert noise[0, 2, 0] == 1
    assert noise[0, 2, -1] < 0.11
    assert noise[0, 3, -1] == 1
    assert noise[0, 1, -1] < 0.02
    assert noise[0, -1, -1] == 0


def test_weak_voiced_offset_tapers_upper_harmonics():
    from hsvc.vocoder.spectral import synthesis_artifact_gains

    f0 = torch.tensor([[400.0] * 5 + [0.0] * 4])
    confidence = torch.tensor([[0.9] * 4 + [0.1] + [0.0] * 4])
    frequency = torch.tensor([800.0, 12000.0])[None, :, None]
    harmonic, _ = synthesis_artifact_gains(f0, confidence, frequency, 9, 24000.0)
    assert harmonic[0, 0, 4] == 1
    assert harmonic[0, 1, 4] < 0.1
    assert harmonic[0, 1, 0] == 1
    assert harmonic[0, 1, -1] == 1


def test_weak_voicing_tapers_low_aperiodic_energy():
    from hsvc.vocoder.spectral import synthesis_artifact_gains

    f0 = torch.tensor([[0.0, 120.0]])
    confidence = torch.tensor([[0.0, 0.9]])
    frequency = torch.tensor([140.0, 700.0])[None, :, None]
    _, noise = synthesis_artifact_gains(f0, confidence, frequency, 2, 24000.0)
    torch.testing.assert_close(noise[0, 0], torch.tensor([0.2, 1.0]))
    torch.testing.assert_close(noise[0, 1], torch.ones(2))


def test_interleaved_harmonic_synthesis_rejects_decoder_hop_image():
    model = HSVCGenerator(_tiny_config(48000)).eval()
    samples = model.config.sample_rate
    phase = (2 * torch.pi * 437 / samples) * torch.arange(samples)
    excitation = torch.stack((phase.sin(), torch.zeros(samples)))[None]
    spectrum = model._stft(excitation.flatten(0, 1)).unsqueeze(0)
    response = torch.zeros_like(spectrum)
    response[:, :, 16] = 1.0
    original = model._istft((spectrum * response).sum(dim=1), length=samples)
    shifted = model._shifted_harmonic_synthesis(excitation, response)
    window = torch.hann_window(samples)
    original_power = torch.fft.rfft(original[0] * window).abs()
    interleaved_power = torch.fft.rfft((original[0] + shifted[0]) * (0.5 * window)).abs()
    assert original_power[237] > 1.0
    assert interleaved_power[237] < original_power[237] / 100
    torch.testing.assert_close(interleaved_power[437], original_power[437], rtol=0.001, atol=0)


def test_upper_noise_taper_limits_excess_during_unvoiced_frames():
    from hsvc.vocoder.spectral import taper_excess_upper_noise

    frequency = torch.tensor([6000.0, 8000.0, 12000.0, 14000.0])[None, :, None]
    spectrum = torch.tensor([1.0, 1.0, 3.0, 3.0], dtype=torch.complex64)
    spectrum = spectrum[None, :, None].expand(1, 4, 6)
    confidence = torch.tensor([[0.0, 0.0, 0.0, 0.8, 0.8, 0.8]])
    filtered = taper_excess_upper_noise(spectrum, confidence, frequency)
    torch.testing.assert_close(filtered[:, :2], spectrum[:, :2], atol=0, rtol=0)
    torch.testing.assert_close(filtered[:, :, 3:], spectrum[:, :, 3:], atol=0, rtol=0)
    assert filtered[0, 2, 0].abs() < 1
    balanced = spectrum.clone()
    balanced[:, 2:] *= 0.1
    torch.testing.assert_close(taper_excess_upper_noise(balanced, confidence, frequency), balanced)


def test_upper_noise_taper_allows_mild_excess_and_has_monotonic_output():
    from hsvc.vocoder.spectral import taper_excess_upper_noise

    frequency = torch.tensor([6000.0, 13000.0])[None, :, None]
    excess_db = torch.tensor([0.0, 0.2, 0.5, 1.0, 1.75, 4.0, 14.0, 20.0])
    upper = torch.sqrt(0.45 * 10.0 ** (excess_db / 10.0))
    spectrum = torch.stack((torch.ones_like(upper), upper), dim=1)
    spectrum = spectrum[:, :, None].expand(-1, -1, 3).to(torch.complex64)
    filtered = taper_excess_upper_noise(spectrum, torch.zeros(len(upper), 3), frequency)
    measured = filtered[:, 1, 1].abs()
    torch.testing.assert_close(measured[:2], upper[:2])
    assert torch.all(measured.diff() >= -1e-6)
    assert measured[-1] < upper[-1] / 3


@pytest.mark.parametrize("target_sr", [32000, 44100, 48000])
def test_synthesis_tapers_are_on_by_default_at_multiple_rates(target_sr):
    model = HSVCGenerator(_tiny_config(target_sr)).eval()
    inputs = _make_dummy_inputs(batch=1, frames=12)
    inputs[1].fill_(450.0)
    source_noise = torch.randn(1, 12 * model.config.hop_in)
    with torch.inference_mode():
        baseline = model(*inputs, source_noise=source_noise)
        disabled = model(*inputs, source_noise=source_noise, reduce_artifacts=False)
        enabled = model(*inputs, source_noise=source_noise, reduce_artifacts=True)
    torch.testing.assert_close(baseline, enabled, atol=0, rtol=0)
    assert torch.isfinite(enabled).all()
    assert enabled.shape == baseline.shape
    assert not torch.equal(disabled, baseline)


def test_stabilize_harmonic_envelope_suppresses_boundary_and_midvowel_spikes():
    from hsvc.audio import mel_frequencies
    from hsvc.vocoder.spectral import stabilize_harmonic_log_envelope

    E, T_100 = 64, 20
    T_stft = 2 * T_100 + 1
    erb_hz = torch.from_numpy(mel_frequencies(n_mels=E, fmin=0.0, fmax=24000.0).astype(np.float32))
    f0 = torch.tensor([[200.0] * 12 + [0.0] * 8])
    h_log = torch.full((1, 2, E, T_stft), -5.0)
    # Inject a +5.5 neper (+48 dB) mid-vowel 1-frame spike on ch0 high bands
    h_log[0, 0, 40:, 10] = 0.5
    # Inject a +5.5 neper (+48 dB) voicing-offset spike right at the boundary
    h_log[0, 0, 40:, 24] = 0.5

    stab = stabilize_harmonic_log_envelope(h_log, f0, erb_hz)
    # Interior smooth frames stay untouched
    torch.testing.assert_close(stab[0, 0, :, 6], h_log[0, 0, :, 6])
    # Both spikes are strongly suppressed (at least 3.5 nepers / 30 dB lower)
    assert float(stab[0, 0, 50, 10]) < -3.5
    assert float(stab[0, 0, 50, 24]) < -4.0


def test_shifted_harmonic_synthesis_polar_avoids_phase_cancellation():
    model = HSVCGenerator(_tiny_config(48000)).eval()
    samples = 4800
    phase = (2 * torch.pi * 400 / 48000) * torch.arange(samples)
    excitation = torch.stack((phase.sin(), torch.zeros(samples)))[None]
    spectrum = model._stft(excitation.flatten(0, 1)).unsqueeze(0)
    # Alternating +1 and -1 complex filter across adjacent frames would cancel to 0 under Cartesian lerp!
    T_stft = spectrum.shape[-1]
    signs = torch.where(torch.arange(T_stft) % 2 == 0, 1.0, -1.0).view(1, 1, 1, T_stft)
    response = torch.complex(signs, torch.zeros_like(signs)).expand_as(spectrum)
    shifted = model._shifted_harmonic_synthesis(excitation, response)
    assert float(shifted.abs().max()) > 0.5


def test_low_mid_pitch_sub_f0_attenuation():
    from hsvc.vocoder.spectral import synthesis_artifact_gains

    f0 = torch.tensor([[160.0] * 4])
    confidence = torch.tensor([[0.9] * 4])
    frequency = torch.tensor([80.0, 160.0, 500.0])[None, :, None]
    _, noise = synthesis_artifact_gains(f0, confidence, frequency, 4, 24000.0)
    # Below 0.8*F0 (80 Hz < 128 Hz) is strongly attenuated; F0 and above remain preserved
    assert float(noise[0, 0, 2]) < 0.25
    assert float(noise[0, 1, 2]) > 0.95
    assert float(noise[0, 2, 2]) > 0.95


def test_training_mode_bypasses_inference_artifact_tapers():
    """Training must never backpropagate through inference-only spectral tapers."""
    model = HSVCGenerator(_tiny_config(48000)).train()
    inputs = _make_dummy_inputs(batch=1, frames=12)
    inputs[1].fill_(450.0)
    source_noise = torch.randn(1, 12 * model.config.hop_in)
    torch.manual_seed(0)
    out_default = model(*inputs, source_noise=source_noise)
    torch.manual_seed(0)
    out_disabled = model(*inputs, source_noise=source_noise, reduce_artifacts=False)
    torch.testing.assert_close(out_default, out_disabled, atol=0, rtol=0)
