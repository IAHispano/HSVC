"""Unit and integration tests for HSVC v4.2 (spin-v2 + Causal Spec2D + Fast Pretraining)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch

from hsvc.audio import limit_loudness_lookahead
from hsvc.hub import get_config_path
from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.vc.prepare_pretrain import feat_path_for, quantize_content_int8
from hsvc.vc.pretrain import (
    linear_upsample_content,
    linear_upsample_content_slice,
    main as pretrain_main,
)
from hsvc.vc.reextract_embedder import reextract_embedder_features
from hsvc.vc.streaming import HSVCStreamer
from hsvc.vocoder.discriminators import DualDomainDiscriminator, MultiDomainSANDiscriminator
from hsvc.vocoder.losses import compute_five_band_log_energy, five_band_log_energy_from_power


def _make_inputs(B: int = 1, T: int = 80, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    content = torch.randn(B, T, 768, generator=g)
    f0 = torch.full((B, T), 220.0)
    vuv = torch.full((B, T), 0.9)
    edb = torch.full((B, T), -18.0)
    hfdb = torch.full((B, T), -28.0)
    sid = torch.zeros(B, dtype=torch.long)
    noise = torch.randn(B, T * 480, generator=g)
    return content, f0, vuv, edb, hfdb, sid, noise


def test_causal_spec2d_strict_bounded_lookahead():
    """Perturbing inputs beyond the bounded lookahead (t >= 50) must have ~0 effect at t <= 44."""
    c_causal = HSVCConfig(use_soft_limiter=True, use_spec_res=False, spec_2d_causal_norm=True)
    c_global = HSVCConfig(use_soft_limiter=True, use_spec_res=False, spec_2d_causal_norm=False)

    torch.manual_seed(7)
    m_causal = HSVCGenerator(c_causal).eval()
    m_global = HSVCGenerator(c_global).eval()
    m_global.load_state_dict(m_causal.state_dict(), strict=True)
    # Give head_2d & block gammas realistic trained-scale magnitudes so Spec2D actively shapes output
    with torch.no_grad():
        m_causal.head_2d.weight.normal_(0.0, 0.25)
        m_global.head_2d.weight.copy_(m_causal.head_2d.weight)
        for b1, b2 in zip(m_causal.spec_2d_blocks, m_global.spec_2d_blocks):
            b1.gamma.fill_(1.0)
            b2.gamma.fill_(1.0)

    content, f0, vuv, edb, hfdb, sid, noise = _make_inputs(B=1, T=80, seed=42)
    content_p = content.clone()
    f0_p = f0.clone()
    edb_p = edb.clone()
    hfdb_p = hfdb.clone()
    # Realistic streaming scenario: future frames switch from voiced speech to deep silence
    content_p[:, 50:, :] = 0.0
    f0_p[:, 50:] = 0.0
    edb_p[:, 50:] = -90.0
    hfdb_p[:, 50:] = -90.0

    with torch.no_grad():
        y_c1 = m_causal(content, f0, vuv, edb, hfdb, sid, source_noise=noise, reduce_artifacts=False)
        y_c2 = m_causal(content_p, f0_p, vuv, edb_p, hfdb_p, sid, source_noise=noise, reduce_artifacts=False)

        y_g1 = m_global(content, f0, vuv, edb, hfdb, sid, source_noise=noise, reduce_artifacts=False)
        y_g2 = m_global(content_p, f0_p, vuv, edb_p, hfdb_p, sid, source_noise=noise, reduce_artifacts=False)

    # 44 frames = 440 ms; perturbation starts at 500 ms (60 ms gap > 30 ms generator + 10 ms STFT window)
    cut = 44 * 480
    causal_leak = float((y_c1[..., :cut] - y_c2[..., :cut]).abs().max().item())
    global_leak = float((y_g1[..., :cut] - y_g2[..., :cut]).abs().max().item())

    assert causal_leak < 1e-6, f"Expected strict bounded lookahead (<1e-6), got {causal_leak}"
    assert global_leak > 1e-4, f"Expected non-causal GroupNorm to leak across time, got {global_leak}"


def test_v4_2_config_and_export_roundtrip(tmp_path: Path):
    cfg_path = get_config_path("48000_v4_2_spin")
    with open(cfg_path, encoding="utf-8") as f:
        cfg_json = json.load(f)

    mcfg = HSVCConfig.from_dict(cfg_json["model"])
    assert mcfg.spec_2d_causal_norm is True
    assert mcfg.embedder_model == "spin-v2"
    assert mcfg.use_soft_limiter is True
    assert mcfg.use_spec_res is False

    model = HSVCGenerator(mcfg).eval()
    pkg_path = tmp_path / "hsvc_v4_2_spin.pth"
    model.export_package(str(pkg_path), speaker_map={"spk0": 0})

    raw = torch.load(pkg_path, map_location="cpu", weights_only=True)
    assert raw["embedder_model"] == "spin-v2"
    assert raw["config"]["spec_2d_causal_norm"] is True

    loaded, smap = HSVCGenerator.from_package(str(pkg_path), device="cpu")
    assert loaded.config.embedder_model == "spin-v2"
    assert loaded.config.spec_2d_causal_norm is True
    assert smap == {"spk0": 0}


def test_discriminator_forward_single_matches_forward():
    torch.manual_seed(0)
    y = torch.randn(2, 1, 16384) * 0.1
    y_hat = torch.randn(2, 1, 16384) * 0.1

    for disc in (MultiDomainSANDiscriminator(sample_rate=48000).eval(), DualDomainDiscriminator().eval()):
        with torch.no_grad():
            y_rs, y_gs, f_rs, f_gs = disc(y, y_hat)
            y_gs_s, f_gs_s = disc.forward_single(y_hat, san_training=False, return_fmaps=True)
            y_gs_nf, f_empty = disc.forward_single(y_hat, san_training=False, return_fmaps=False)

        assert f_empty == []
        assert len(y_gs_s) == len(y_gs) == len(y_gs_nf)
        for a, b, c in zip(y_gs, y_gs_s, y_gs_nf):
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
            assert torch.allclose(a, c, atol=1e-5, rtol=1e-4)
        for fm_a, fm_b in zip(f_gs, f_gs_s):
            for la, lb in zip(fm_a, fm_b):
                assert torch.allclose(la, lb, atol=1e-5, rtol=1e-4)


def test_linear_upsample_content_slice_exact():
    rng = np.random.default_rng(123)
    for L, n_frames, start, end in [(50, 100, 10, 90), (137, 275, 43, 123), (39, 80, 0, 80), (1, 80, 0, 40)]:
        c50 = rng.standard_normal((L, 16)).astype(np.float32)
        ref = linear_upsample_content(c50, n_frames)[start:end]
        fast = linear_upsample_content_slice(c50, n_frames, start, end)
        assert fast.shape == ref.shape
        assert float(np.max(np.abs(fast - ref))) < 1e-5


def test_five_band_log_energy_reuse_exact():
    torch.manual_seed(1)
    wav = torch.randn(2, 1, 480 * 60) * 0.1
    mask1 = torch.ones(2, 60)
    mask2 = (torch.rand(2, 60) > 0.3).float()
    _, _, _, _, _, pwr, freqs = compute_five_band_log_energy(wav, sr=48000, frame_mask_bt=mask1)
    ref = compute_five_band_log_energy(wav, sr=48000, frame_mask_bt=mask2)[:5]
    fast = five_band_log_energy_from_power(pwr, freqs, sr=48000, frame_mask_bt=mask2)
    for a, b in zip(ref, fast):
        assert torch.allclose(a, b, atol=1e-5)


def test_limit_loudness_lookahead_stability_and_silence():
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Quiet speech-like sine with a loud transient spike and a 0.4 s exact-zero silence tail
    sig = 0.04 * np.sin(2.0 * np.pi * 440.0 * t)
    sig[sr // 2 : sr // 2 + 200] += 0.45 * np.sin(2.0 * np.pi * 1200.0 * t[:200])
    sig[int(1.6 * sr) :] = 0.0

    out = limit_loudness_lookahead(sig, sr, target_lufs=-18.0, ceiling_db=-1.0)
    ceiling = 10.0 ** (-1.0 / 20.0)
    assert out.shape == sig.shape
    assert float(np.max(np.abs(out))) <= ceiling + 1e-4
    # Exact digital silence preserved
    assert float(np.max(np.abs(out[int(1.6 * sr) :]))) == 0.0
    # Louder than original quiet signal
    assert float(np.sqrt(np.mean(out[: int(1.5 * sr)] ** 2))) > float(np.sqrt(np.mean(sig[: int(1.5 * sr)] ** 2)))


def test_reextract_and_v4_2_pretrain_smoke(tmp_path: Path):
    """End-to-end CPU smoke test: reextract_embedder -> pretrain 0->2 -> resume 2->4."""
    sr = 48000
    n_frames = 90
    audio_dir = tmp_path / "audio"
    feat_dir = tmp_path / "features"
    out_dir = tmp_path / "out"
    audio_dir.mkdir()
    feat_dir.mkdir()

    items = []
    rng = np.random.default_rng(9)
    for i in range(4):
        sid = i % 2
        cid = f"spk{sid}_clip{i}"
        wav_p = audio_dir / f"{cid}.wav"
        t = np.arange(n_frames * 480, dtype=np.float32) / sr
        wav = (0.15 * np.sin(2.0 * np.pi * (160.0 + 60.0 * sid) * t)).astype(np.float32)
        sf.write(str(wav_p), wav, sr)

        fp = Path(feat_path_for(str(feat_dir), cid))
        fp.parent.mkdir(parents=True, exist_ok=True)
        cq, cscale = quantize_content_int8(rng.standard_normal((n_frames // 2, 768)).astype(np.float32))
        f0 = np.full(n_frames, 160.0 + 60.0 * sid, dtype=np.float32)
        np.savez(
            str(fp),
            content_q=cq,
            content_scale=cscale,
            f0_100hz=f0,
            vuv_conf=np.full(n_frames, 0.95, dtype=np.float16),
            energy_db=np.full(n_frames, -18.0, dtype=np.float16),
            hf_energy_db=np.full(n_frames, -30.0, dtype=np.float16),
            n_frames=np.int32(n_frames),
        )
        items.append({"id": cid, "path": str(wav_p), "sid": sid, "speaker": f"spk{sid}", "duration": n_frames * 0.01, "lang": "en"})

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"num_speakers": 2, "speaker_to_id": {"spk0": 0, "spk1": 1}, "train": items}),
        encoding="utf-8",
    )

    class _DummyEmbedder(torch.nn.Module):
        def _get_feat_extract_output_lengths(self, input_lengths):
            return torch.clamp(input_lengths // 320, min=1)

        def forward(self, wav, attention_mask=None):
            B, L = wav.shape
            T50 = max(1, L // 320)
            return {"last_hidden_state": torch.full((B, T50, 768), 0.25, device=wav.device, dtype=torch.float32)}

    with mock.patch("hsvc.vc.reextract_embedder.load_embedder", return_value=_DummyEmbedder()):
        n_conv = reextract_embedder_features(
            str(manifest_path), str(feat_dir), embedder_name="spin-v2", device="cpu", readers=1, writers=1
        )
    assert n_conv == 4
    # Re-running is an instant no-op
    with mock.patch("hsvc.vc.reextract_embedder.load_embedder", return_value=_DummyEmbedder()):
        assert reextract_embedder_features(str(manifest_path), str(feat_dir), embedder_name="spin-v2", device="cpu") == 0

    with np.load(feat_path_for(str(feat_dir), "spk0_clip0"), allow_pickle=False) as d:
        assert str(d["embedder"].item()) == "spin-v2"
        assert float(d["f0_100hz"][0]) == pytest.approx(160.0)

    # Run 0 -> 2 and resume 2 -> 4 with 48000_v4_2_spin on CPU (tiny batch, anchor disabled for fast CPU test)
    base_argv = [
        "--manifest", str(manifest_path),
        "--feat-dir", str(feat_dir),
        "--out-dir", str(out_dir),
        "--export-prefix", "v4_2_smoke",
        "--config", "48000_v4_2_spin",
        "--embedder", "spin-v2",
        "--batch-size", "2",
        "--num-workers", "0",
        "--adv-warmup", "1",
        "--swap-start", "2",
        "--swap-every", "1",
        "--content-anchor-weight", "0.0",
        "--log-every", "1",
        "--save-every", "2",
        "--tb-log-every", "100",
        "--tb-media-every", "100",
    ]
    with mock.patch("torch.cuda.is_available", return_value=False):
        pretrain_main([*base_argv, "--steps", "2"])
        pretrain_main([*base_argv, "--steps", "4", "--resume"])

    exported = out_dir / "v4_2_smoke.pth"
    assert exported.is_file()
    raw = torch.load(exported, map_location="cpu", weights_only=True)
    assert raw["embedder_model"] == "spin-v2"
    assert raw["config"]["spec_2d_causal_norm"] is True
    assert raw["step"] == 4
