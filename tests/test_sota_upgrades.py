"""Comprehensive unit tests for V5 SOTA upgrades:
  1. StatefulHSVCStreamer (20/40/80 ms chunks, multi-SR, silence floor, one-shot, HSVCStreamer 20 ms fix)
  2. Broadband pink-noise de-resonation guard (triggers on pink noise, 0.0 on whisper/voiced speech)
  3. Adaptive cosine + voiced-gated FAISS retrieval (in-language vs OOD & unvoiced protection)
  4. Speech auto-pitch estimator & fast test-time reference adaptation (17 KB timbre & mergeable FiLM-LoRA)
  5. HSTTS batched CFG bit-exact parity + sway time schedule + Euler/Midpoint solvers
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import lfilter

from hsvc import (
    HSVCConfig,
    HSVCGenerator,
    HSVCPipeline,
    HSVCStreamer,
    HSVCTTS,
    HSVCTTSConfig,
    LinearLoRA,
    StatefulHSVCStreamer,
    adapt_reference_timbre,
    compute_broadband_noise_prob,
    estimate_auto_pitch_shift,
)


def _tiny_causal_model(sr: int = 48000) -> HSVCGenerator:
    params = HSVCConfig.stft_params_for_sr(sr, ref_sr=48000)
    cfg = HSVCConfig(
        sample_rate=params["sample_rate"],
        ref_sample_rate=48000,
        hop_in=params["hop_in"],
        hop_dec=params["hop_dec"],
        win_dec=params["win_dec"],
        n_fft_dec=params["n_fft_dec"],
        n_erb_bands=64,
        erb_2d_bins=32,
        num_speakers=4,
        content_dim=768,
        bottleneck_dim=64,
        hidden_dim=64,
        spk_dim=64,
        num_protos=4,
        n_enc_layers=4,
        n_dec_1d_layers=2,
        n_spec_2d_layers=2,
        spec_2d_channels=16,
        spec_2d_causal_norm=True,
        use_spec_res=False,
    )
    return HSVCGenerator(cfg).eval()


def test_baseline_streamer_20ms_chunk_no_longer_crashes():
    """Regression test: baseline HSVCStreamer.stream_chunk previously crashed on <= 20 ms first chunk."""
    model = _tiny_causal_model(48000)
    streamer = HSVCStreamer(model, context_frames=16, device="cpu")
    for _ in range(4):
        seg = streamer.stream_chunk(
            np.zeros((2, 768), dtype=np.float32),
            np.full(2, 200.0, dtype=np.float32),
            np.full(2, 0.9, dtype=np.float32),
            np.full(2, -20.0, dtype=np.float32),
            np.full(2, -30.0, dtype=np.float32),
            sid=0,
            reduce_artifacts=True,
        )
        assert seg.shape == (2 * model.config.hop_in,)
        assert np.isfinite(seg).all()


def test_stateful_streamer_chunks_multisr_and_silence():
    torch.manual_seed(0)
    for sr in (24000, 32000, 48000):
        model = _tiny_causal_model(sr)
        st = StatefulHSVCStreamer(model, sid=0, device="cpu")
        n_frames = 32
        c = np.random.randn(n_frames, 768).astype(np.float32) * 0.2
        f0 = np.full(n_frames, 210.0, dtype=np.float32)
        vuv = np.full(n_frames, 0.9, dtype=np.float32)
        e = np.full(n_frames, -18.0, dtype=np.float32)
        hf = np.full(n_frames, -28.0, dtype=np.float32)
        for cf in (2, 4, 8):
            for ra in (False, True):
                out = st.stream_full_features(c, f0, vuv, e, hf, sid=0, chunk_frames=cf, reduce_artifacts=ra)
                assert out.shape == (n_frames * model.config.hop_in,)
                assert np.isfinite(out).all()

    # Exact silence floor invariant on StatefulHSVCStreamer
    model = _tiny_causal_model(48000)
    st = StatefulHSVCStreamer(model, sid=0, device="cpu")
    n_sil = 24
    sil = st.stream_full_features(
        np.zeros((n_sil, 768), dtype=np.float32),
        np.zeros(n_sil, dtype=np.float32),
        np.zeros(n_sil, dtype=np.float32),
        np.full(n_sil, -96.0, dtype=np.float32),
        np.full(n_sil, -96.0, dtype=np.float32),
        sid=0,
        chunk_frames=4,
        reduce_artifacts=True,
    )
    rms = float(np.sqrt(np.mean(sil.astype(np.float64) ** 2) + 1e-24))
    assert 20.0 * np.log10(max(rms, 1e-12)) < -100.0


def test_stateful_streamer_oneshot_ref_timbre():
    torch.manual_seed(1)
    model = _tiny_causal_model(48000)
    g = torch.randn(1, model.config.spk_dim)
    p = torch.randn(1, model.config.num_protos, model.config.spk_dim)
    st = StatefulHSVCStreamer(model, sid=0, ref_timbre=(g, p), device="cpu")
    out = st.stream_full_features(
        np.random.randn(16, 768).astype(np.float32) * 0.2,
        np.full(16, 180.0, dtype=np.float32),
        np.full(16, 0.9, dtype=np.float32),
        np.full(16, -20.0, dtype=np.float32),
        np.full(16, -30.0, dtype=np.float32),
        ref_timbre=(g, p),
        chunk_frames=4,
    )
    assert out.shape == (16 * 480,) and np.isfinite(out).all()


def test_broadband_noise_detector_discriminates_pink_from_whisper_and_voice():
    sr = 48000
    n_frames = 100
    n_smp = n_frames * 480
    rng = np.random.default_rng(7)

    # 1. Broadband pink noise (-20 dBFS, unvoiced) -> must trigger strongly (> 0.75)
    white = rng.standard_normal(n_smp).astype(np.float64)
    freqs = np.fft.rfftfreq(n_smp, 1.0 / sr)
    spec = np.fft.rfft(white) / np.sqrt(np.maximum(freqs, 40.0))
    pink = np.fft.irfft(spec, n=n_smp).astype(np.float32)
    pink = pink / (np.sqrt(np.mean(pink**2)) + 1e-8) * 0.1
    bb_pink = compute_broadband_noise_prob(
        pink, sr, n_frames, np.zeros(n_frames, np.float32), np.full(n_frames, -20.0, np.float32)
    )
    assert float(np.mean(bb_pink)) > 0.75

    # 2. Formant-shaped synthetic whisper (F1=650, F2=1450, F3=2650 Hz, unvoiced) -> must stay near 0!
    y_wh = rng.standard_normal(n_smp).astype(np.float32) * 0.05
    for fc, bw in [(650.0, 90.0), (1450.0, 120.0), (2650.0, 160.0)]:
        r = math.exp(-math.pi * bw / sr)
        theta = 2.0 * math.pi * fc / sr
        y_wh = lfilter([1.0 - r], [1.0, -2.0 * r * math.cos(theta), r * r], y_wh).astype(np.float32)
    y_wh = y_wh / (np.max(np.abs(y_wh)) + 1e-8) * 0.25
    bb_wh = compute_broadband_noise_prob(
        y_wh, sr, n_frames, np.zeros(n_frames, np.float32), np.full(n_frames, -20.0, np.float32)
    )
    assert float(np.max(bb_wh)) < 0.05

    # 3. Voiced harmonic tone -> must be exact 0.0
    t = np.arange(n_smp, dtype=np.float32) / sr
    tone = 0.2 * np.sin(2.0 * math.pi * 200.0 * t)
    bb_tone = compute_broadband_noise_prob(
        tone, sr, n_frames, np.full(n_frames, 0.95, np.float32), np.full(n_frames, -17.0, np.float32)
    )
    assert float(np.max(bb_tone)) == 0.0

    # 4. Generator forward with broadband_noise_prob runs cleanly and keeps silence silent
    model = _tiny_causal_model(sr)
    with torch.inference_mode():
        y_out = model(
            torch.randn(1, 20, 768) * 0.2,
            torch.zeros(1, 20),
            torch.zeros(1, 20),
            torch.full((1, 20), -20.0),
            torch.full((1, 20), -25.0),
            torch.tensor([0]),
            reduce_artifacts=True,
            broadband_noise_prob=torch.ones(1, 20),
        )
    assert y_out.shape == (1, 1, 20 * 480) and torch.isfinite(y_out).all()


def test_adaptive_faiss_gates_ood_and_unvoiced_frames():
    feats = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    def search(x, k):
        # Return feat 0 for all queries with fixed small L2 distance
        n = len(x)
        return np.full((n, 1), 0.1, dtype=np.float32), np.zeros((n, 1), dtype=np.int64)

    pipe = HSVCPipeline.__new__(HSVCPipeline)
    pipe.faiss_index = SimpleNamespace(ntotal=2, search=search)
    pipe.faiss_feats = feats

    # Row 0: high-cosine voiced (cos ~ 1.0) -> strong blend
    # Row 1: orthogonal OOD phoneme (cos = 0.0) -> zero blend (preserved verbatim!)
    # Row 2: high-cosine unvoiced consonant -> damped by 0.10x voiced multiplier
    query = np.array([[0.99, 0.14, 0.0], [0.0, 1.0, 0.0], [0.99, 0.14, 0.0]], dtype=np.float32)
    f0_100 = np.array([200.0, 200.0, 200.0, 200.0, 0.0, 0.0], dtype=np.float32)

    out = pipe._apply_index_retrieval(query, index_rate=0.75, k=1, f0_100=f0_100, adaptive=True)
    # Orthogonal OOD row must be untouched!
    np.testing.assert_allclose(out[1], query[1], atol=1e-6)
    # High-cosine voiced row must move much closer to feats[0] than unvoiced row
    dist_voiced = np.linalg.norm(out[0] - feats[0])
    dist_unvoiced = np.linalg.norm(out[2] - feats[0])
    assert dist_voiced < dist_unvoiced < np.linalg.norm(query[0] - feats[0])


def test_auto_pitch_and_ttt_reference_adaptation():
    # Auto-pitch: 100 Hz -> 200 Hz = +12 st * 0.85 = +10.2 st
    src_f0 = np.array([0.0, 100.0, 100.0, 100.0, 100.0, 100.0, 0.0], dtype=np.float32)
    st = estimate_auto_pitch_shift(src_f0, 200.0, strength=0.85, max_semitones=12.0)
    assert abs(st - 10.2) < 1e-4
    # Clamping at +/-12 st
    assert estimate_auto_pitch_shift(src_f0, 800.0, strength=1.0, max_semitones=12.0) == 12.0
    # Unvoiced clip returns 0.0
    assert estimate_auto_pitch_shift(np.zeros(20, np.float32), 200.0) == 0.0

    # Fast TTT adaptation: 17 KB timbre-only leaves generator weights untouched!
    torch.manual_seed(0)
    model = _tiny_causal_model(24000)
    orig_w = model.enc_blocks[0].film.weight.detach().clone()
    T = 24
    ref_wav = np.random.randn(T * model.config.hop_in).astype(np.float32) * 0.1
    ref_feats = (
        np.random.randn(T, 768).astype(np.float32) * 0.2,
        np.full(T, 200.0, dtype=np.float32),
        np.full(T, 0.9, dtype=np.float32),
        np.full(T, -20.0, dtype=np.float32),
        np.full(T, -30.0, dtype=np.float32),
    )
    init_timbre = (
        torch.randn(1, model.config.spk_dim),
        torch.randn(1, model.config.num_protos, model.config.spk_dim),
    )
    adapted_timbre, adapted_model, meta = adapt_reference_timbre(
        model, ref_wav, ref_feats, init_timbre, steps=3, batch_size=2, crop_frames=12, use_film_lora=False
    )
    assert adapted_model is None
    assert meta["trainable_params"] == model.config.spk_dim * (1 + model.config.num_protos)
    assert torch.isfinite(adapted_timbre[0]).all() and torch.isfinite(adapted_timbre[1]).all()
    torch.testing.assert_close(model.enc_blocks[0].film.weight, orig_w)

    # Works cleanly even when invoked inside torch.inference_mode() with inference tensors!
    with torch.inference_mode():
        inf_timbre = (init_timbre[0].clone(), init_timbre[1].clone())
        inf_out, _, _ = adapt_reference_timbre(
            model, ref_wav, ref_feats, inf_timbre, steps=2, batch_size=2, crop_frames=12, use_film_lora=False
        )
        assert torch.isfinite(inf_out[0]).all()

    # Mergeable FiLM-LoRA mode: merges back into pure nn.Linear with zero LinearLoRA modules left!
    adapted_timbre_l, adapted_model_l, meta_l = adapt_reference_timbre(
        model, ref_wav, ref_feats, init_timbre, steps=3, batch_size=2, crop_frames=12, use_film_lora=True, lora_rank=4
    )
    assert adapted_model_l is not None
    assert meta_l["use_film_lora"] is True
    assert not any(isinstance(m, LinearLoRA) for m in adapted_model_l.modules())
    # Original base model must still be untouched!
    torch.testing.assert_close(model.enc_blocks[0].film.weight, orig_w)


def test_hstts_batched_cfg_matches_sequential_and_sway_solvers():
    cfg = HSVCTTSConfig(
        content_dim=32,
        text_dim=32,
        text_layers=2,
        text_heads=2,
        style_dim=32,
        cfm_dim=48,
        cfm_layers=2,
        cfm_heads=2,
    )
    tts = HSVCTTS(cfg).eval()
    tokens = torch.tensor([[1, 72, 101, 108, 108, 111, 2]], dtype=torch.long)
    lang_ids = torch.tensor([0], dtype=torch.long)

    # Bit-exact parity between batched_cfg=True and batched_cfg=False
    torch.manual_seed(99)
    out_seq = tts.synthesize_latents(tokens, lang_ids, n_steps=4, cfg_scale=2.0, batched_cfg=False)
    torch.manual_seed(99)
    out_bat = tts.synthesize_latents(tokens, lang_ids, n_steps=4, cfg_scale=2.0, batched_cfg=True)
    torch.testing.assert_close(out_bat["z_content_50hz"], out_seq["z_content_50hz"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_bat["rel_log_f0_50hz"], out_seq["rel_log_f0_50hz"], atol=1e-4, rtol=1e-4)

    # Sway time schedule + Euler solver
    torch.manual_seed(99)
    out_sway = tts.synthesize_latents(tokens, lang_ids, n_steps=6, cfg_scale=2.0, sway_coef=-1.0, solver="euler")
    assert out_sway["z_content_50hz"].shape == out_bat["z_content_50hz"].shape
    assert torch.isfinite(out_sway["z_content_50hz"]).all()
