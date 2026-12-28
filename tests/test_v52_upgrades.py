"""Unit tests for HSVC v5.2 upgrades:
  1. EmbeddedFeatureIndex cosine + norm-preserving + adaptive + silent-frame filtering
  2. HSVCPipeline 2x half-stride TTA (tta2x) 100 Hz interleaving & adaptive_index default
  3. match_integrated_loudness (LUFS matching, peak ceiling, silence preservation)
  4. HSVCGenerator.encode_content Bottleneck De-Leak FT regularization (train vs eval parity)
  5. 48000_v5.json De-Leak fine-tune defaults & CLI v5.2 flags
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from hsvc import (
    EmbeddedFeatureIndex,
    HSVCConfig,
    HSVCGenerator,
    __version__,
    get_config_path,
    match_integrated_loudness,
)
from hsvc.cli import build_parser
from hsvc.vc.index import _load_feature_file
from hsvc.vc.pipeline import HSVCPipeline


def test_version_and_v52_config_deleak_defaults():
    assert __version__ == "5.2.1"
    cfg_path = get_config_path("48000_v5")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    tcfg = cfg["train"]
    assert tcfg["finetune_content_lr"] == 0.0
    assert tcfg["finetune_timbre_lr"] == 1.0e-3
    assert tcfg["finetune_decoder_lr"] == 2.5e-4
    assert tcfg["finetune_content_noise_std"] > 0.0
    assert tcfg["finetune_content_dropout"] > 0.0
    assert tcfg["finetune_bottleneck_noise_std"] > 0.0
    assert tcfg["finetune_bottleneck_dropout"] > 0.0
    assert tcfg["finetune_content_aug_prob"] >= 0.80


def test_embedded_index_cosine_norm_preserve_and_silent_frame_drop():
    rng = np.random.default_rng(11)
    # Build bank vectors with large norm (norm ~ 10) vs query with small norm (norm ~ 1)
    base_dir = rng.standard_normal((8, 32)).astype(np.float32)
    base_dir /= np.linalg.norm(base_dir, axis=1, keepdims=True)
    bank = base_dir * 10.0

    idx = EmbeddedFeatureIndex(torch.from_numpy(bank), quant="int8", device="cpu")
    q = torch.from_numpy((base_dir[:3] * 1.25).astype(np.float32)).unsqueeze(0)  # norm == 1.25

    # Cosine + norm_preserve=True must keep exact query norm while matching direction
    out_np = idx.retrieve_torch(q, index_rate=1.0, k=1, metric="cosine", norm_preserve=True)
    q_norms = q.norm(dim=-1)
    out_norms = out_np.norm(dim=-1)
    torch.testing.assert_close(out_norms, q_norms, atol=1e-4, rtol=1e-4)
    cos = torch.nn.functional.cosine_similarity(out_np[0], q[0], dim=-1)
    assert float(cos.min()) > 0.999

    # Legacy metric="l2", norm_preserve=False returns unscaled bank norm (~10.0)
    out_l2 = idx.retrieve_torch(q, index_rate=1.0, k=1, metric="l2", norm_preserve=False)
    assert float(out_l2.norm(dim=-1).mean()) > 8.0

    # Silent-frame filtering in _load_feature_file drops frames <= -52 dBFS
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "clip.npz")
        c50 = rng.standard_normal((20, 32)).astype(np.float32)
        # First 10 frames (20 x 100 Hz) silent (-70 dB), last 10 frames active (-20 dB)
        e100 = np.concatenate([np.full(20, -70.0, dtype=np.float32), np.full(20, -20.0, dtype=np.float32)])
        np.savez(fp, content_50hz=c50, energy_db=e100)

        active_only = _load_feature_file(fp, drop_silent_db=-52.0)
        assert active_only is not None
        assert 8 <= active_only.shape[0] <= 12

        all_frames = _load_feature_file(fp, drop_silent_db=None)
        assert all_frames is not None
        assert all_frames.shape[0] == 20


def test_encode_content_deleak_train_active_and_eval_clean():
    cfg = HSVCConfig(
        content_dim=32,
        bottleneck_dim=16,
        hidden_dim=16,
        spk_dim=16,
        num_protos=2,
        n_enc_layers=1,
        n_dec_1d_layers=1,
        n_spec_2d_layers=1,
        spec_2d_channels=8,
        erb_2d_bins=8,
        n_erb_bands=8,
        num_speakers=2,
        use_spec_res=False,
    )
    gen = HSVCGenerator(cfg)
    x = torch.randn(2, 20, 32)

    # Eval mode must be deterministic and unaffected by FT De-Leak attributes
    gen.eval()
    z_eval_clean = gen.encode_content(x)
    gen._ft_content_noise_std = 0.12
    gen._ft_content_dropout = 0.10
    gen._ft_bottleneck_noise_std = 0.08
    gen._ft_bottleneck_dropout = 0.08
    z_eval_with_attrs = gen.encode_content(x)
    torch.testing.assert_close(z_eval_with_attrs, z_eval_clean, atol=0.0, rtol=0.0)

    # Train mode must inject stochastic De-Leak perturbation
    gen.train()
    torch.manual_seed(1)
    z_tr_1 = gen.encode_content(x)
    torch.manual_seed(2)
    z_tr_2 = gen.encode_content(x)
    assert not torch.allclose(z_tr_1, z_tr_2)
    assert torch.isfinite(z_tr_1).all()


def test_match_integrated_loudness_converges_guards_peaks_and_preserves_silence():
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr  # 1.0 s (> 400 ms BS.1770 window)
    tone = np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)

    ref = tone * 0.25
    quiet_out = tone * 0.08
    matched = match_integrated_loudness(quiet_out, ref, sr, min_loudness_lufs=-18.0)
    assert matched.shape == quiet_out.shape
    # RMS of matched quiet signal should move close to reference RMS
    ref_rms = float(np.sqrt(np.mean(ref**2)))
    out_rms = float(np.sqrt(np.mean(matched**2)))
    assert abs(20.0 * math.log10(out_rms / ref_rms)) < 1.0

    # Peak ceiling must hold even with very hot target
    hot_ref = tone * 0.95
    hot_matched = match_integrated_loudness(tone * 0.5, hot_ref, sr, peak_ceiling=0.99)
    assert float(np.max(np.abs(hot_matched))) <= 0.99 + 1e-6

    # Silence must NEVER be amplified
    sil = np.zeros(sr, dtype=np.float32)
    sil_out = match_integrated_loudness(sil, ref, sr)
    assert float(np.max(np.abs(sil_out))) == 0.0

    # Very short clip (< 400 ms) returns unchanged without error
    short = tone[:4800] * 0.1
    short_out = match_integrated_loudness(short, short * 2.0, sr)
    np.testing.assert_array_equal(short_out, short)


def test_pipeline_tta2x_interleaving_and_cli_flags():
    # Verify CLI v5.2 parser defaults
    parser = build_parser()
    args = parser.parse_args(["infer", "-i", "in.wav", "-o", "out.wav"])
    assert args.adaptive_index is True
    assert args.tta2x is False
    assert args.match_loudness is False
    assert args.min_loudness_lufs == -18.0

    args_custom = parser.parse_args(
        ["infer", "-i", "in.wav", "-o", "out.wav", "--no-adaptive-index", "--tta2x", "--match-loudness", "--min-loudness-lufs", "-16"]
    )
    assert args_custom.adaptive_index is False
    assert args_custom.tta2x is True
    assert args_custom.match_loudness is True
    assert args_custom.min_loudness_lufs == -16.0

    # Mock embedder + RMVPE to test extract_features(tta2x=True) calls embedder twice and aligns to n_frames
    calls = []

    def fake_embedder(audio_t):
        calls.append(int(audio_t.shape[-1]))
        t50 = max(1, int(audio_t.shape[-1]) // 320)
        # Encode call index in feature values to confirm interleaving uses both passes
        val = float(len(calls))
        return {"last_hidden_state": torch.full((1, t50, 16), val, dtype=torch.float32)}

    class FakeRMVPE:
        def mel_extractor(self, audio_t, center=True):
            return torch.zeros((1, 128, max(1, audio_t.shape[-1] // 160)), dtype=torch.float32)

        def mel2hidden(self, mel):
            return torch.ones((1, mel.shape[-1], 360), dtype=torch.float32) * 0.9

        def decode(self, hidden, thred=0.03):
            return np.full(hidden.shape[0], 200.0, dtype=np.float32)

    pipe = object.__new__(HSVCPipeline)
    pipe.device = "cpu"
    pipe.sr = 48000
    pipe.hop = 480
    pipe.hspe = None
    pipe.rmvpe = FakeRMVPE()
    pipe.contentvec = fake_embedder
    pipe.faiss_index = None
    pipe.faiss_feats = None
    pipe.embedded_index = None

    wav = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(48000, dtype=np.float32) / 48000.0)).astype(np.float32)
    content, f0, vuv, e_db, hf_db = pipe.extract_features(wav, 48000, index_rate=0.0, tta2x=True)
    assert len(calls) == 2
    assert calls[1] == calls[0] + 320
    assert content.shape == (100, 16)
    # Interleaved rows must alternate cleanly between pass 2 (shifted, even rows) and pass 1 (orig, odd rows) without blur
    assert float(content[0::2].min()) == 2.0 and float(content[0::2].max()) == 2.0
    assert float(content[1::2].min()) == 1.0 and float(content[1::2].max()) == 1.0
    assert f0.shape == (100,) and vuv.shape == (100,) and e_db.shape == (100,) and hf_db.shape == (100,)
