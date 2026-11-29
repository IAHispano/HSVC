"""Tests for bounded-context phase-continuous HSVCStreamer."""

import numpy as np
import torch

from hsvc import HSVCConfig, HSVCGenerator, HSVCStreamer


def _tiny_model() -> HSVCGenerator:
    cfg = HSVCConfig(
        sample_rate=48000,
        ref_sample_rate=48000,
        hop_in=480,
        hop_dec=240,
        win_dec=960,
        n_fft_dec=2048,
        n_erb_bands=64,
        erb_2d_bins=32,
        num_speakers=4,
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
    return HSVCGenerator(cfg).eval()


def test_streamer_full_features_length_and_continuity():
    torch.manual_seed(0)
    model = _tiny_model()
    streamer = HSVCStreamer(model, context_frames=16, lookahead_frames=2, device="cpu")

    n_frames = 40
    content = np.random.randn(n_frames, 768).astype(np.float32) * 0.5
    f0 = np.full(n_frames, 210.0, dtype=np.float32)
    vuv = np.full(n_frames, 0.95, dtype=np.float32)
    energy = np.full(n_frames, -18.0, dtype=np.float32)
    hf = np.full(n_frames, -28.0, dtype=np.float32)

    out = streamer.stream_full_features(content, f0, vuv, energy, hf, sid=0, chunk_frames=8)
    assert out.shape == (n_frames * model.config.hop_in,)
    assert np.isfinite(out).all()


def test_streamer_silence_chunk_stays_silent():
    model = _tiny_model()
    streamer = HSVCStreamer(model, context_frames=12, lookahead_frames=2, device="cpu")
    n_frames = 24
    content = np.zeros((n_frames, 768), dtype=np.float32)
    f0 = np.zeros(n_frames, dtype=np.float32)
    vuv = np.zeros(n_frames, dtype=np.float32)
    energy = np.full(n_frames, -96.0, dtype=np.float32)
    hf = np.full(n_frames, -96.0, dtype=np.float32)

    out = streamer.stream_full_features(content, f0, vuv, energy, hf, sid=0, chunk_frames=8)
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2) + 1e-24))
    assert 20.0 * np.log10(max(rms, 1e-12)) < -100.0


def test_streamed_harmonics_follow_full_pitch_contour():
    """Isolate harmonic synthesis so bounded neural context and noise cannot mask phase errors."""
    from types import SimpleNamespace

    from hsvc.source import BandlimitedSourceGenerator

    class HarmonicOnly(torch.nn.Module):
        def __init__(self, sr):
            super().__init__()
            self.config = SimpleNamespace(hop_in=sr // 100, sample_rate=sr)
            self.source = BandlimitedSourceGenerator(sample_rate=sr, hop_in=self.config.hop_in)

        def forward(self, content, f0, vuv, energy, hf_energy, sid,
                    init_turns=None, noise_scale=1.0, ref_timbre=None, source_f0_sr=None):
            harmonic, _, _ = self.source(
                f0, vuv, torch.ones_like(vuv), init_turns=init_turns, source_f0_sr=source_f0_sr
            )
            return harmonic[:, :1]

    frames = 51
    f0 = np.linspace(130, 410, frames, dtype=np.float32)
    f0[[7, 12, 13, 26, 40]] = 0
    vuv = (f0 > 0).astype(np.float32)
    content = np.zeros((frames, 1), dtype=np.float32)
    for sr in (32000, 44100, 48000):
        model = HarmonicOnly(sr)
        with torch.no_grad():
            expected = model(None, torch.from_numpy(f0)[None], torch.from_numpy(vuv)[None],
                             None, None, None)[0, 0].clamp(-1, 1).numpy()
        streamer = HSVCStreamer(model, context_frames=4, lookahead_frames=2, device="cpu")
        actual = streamer.stream_full_features(content, f0, vuv, vuv, vuv, sid=0, chunk_frames=8)
        rms_error = np.sqrt(np.mean((actual - expected) ** 2))
        assert rms_error < 1e-4, (sr, rms_error)
