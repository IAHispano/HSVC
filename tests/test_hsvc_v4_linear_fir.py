"""Unit tests for HSVC-v4 Linear FIR Vocoder and Multi-Domain SAN discriminator stability."""

import json
import pathlib
import tempfile

import torch

from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.vocoder.discriminators import MultiDomainSANDiscriminator
from hsvc.vocoder.glottal_losses import (
    GlottalCycleEnvelopeLoss,
    HarmonicPeakValleyLoss,
    PhaseAlignedSpectralLoss,
)
from hsvc.vocoder.losses import (
    HSVCLoss,
    SubbandEnvelopeLoss,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_sub_f0_noise_loss,
    relative_feature_loss,
)


def _load_v4_config() -> HSVCConfig:
    cfg_path = pathlib.Path(__file__).resolve().parents[1] / "hsvc" / "configs" / "48000_v4.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = HSVCConfig.from_dict(data["model"])
    cfg.num_speakers = 8
    return cfg


def test_linear_fir_forward_silence_and_soprano_stopband():
    cfg = _load_v4_config()
    net = HSVCGenerator(cfg).eval()
    B, T = 1, 40
    content = torch.randn(B, T, cfg.content_dim)
    f0 = torch.full((B, T), 850.0)
    vuv = torch.full((B, T), 0.9)
    edb = torch.full((B, T), -20.0)
    edb[:, 25:] = -90.0  # digital silence tail
    hf = torch.full((B, T), -30.0)
    sid = torch.zeros(B, dtype=torch.long)

    with torch.no_grad():
        wav = net(content, f0, vuv, edb, hf, sid)

    assert wav.shape == (B, 1, T * cfg.hop_in)
    assert torch.isfinite(wav).all()
    sil_rms = wav[:, :, -10 * cfg.hop_in :].pow(2).mean().sqrt().item()
    assert sil_rms < 1e-10, f"Expected exact silence tail, got RMS={sil_rms}"

    active = wav[0, 0, : 20 * cfg.hop_in].float()
    spec = torch.fft.rfft(active)
    freqs = torch.fft.rfftfreq(active.numel(), 1.0 / cfg.sample_rate)
    sub_db = 20.0 * torch.log10(spec[(freqs >= 40) & (freqs < 600)].abs().pow(2).mean().sqrt().clamp_min(1e-12)).item()
    fun_db = 20.0 * torch.log10(spec[(freqs >= 800) & (freqs < 900)].abs().pow(2).mean().sqrt().clamp_min(1e-12)).item()
    assert (sub_db - fun_db) < -35.0, f"Sub-F0 leakage too high on 850 Hz soprano: {sub_db - fun_db:.1f} dB"


def test_linear_fir_multi_sample_rate_and_package_roundtrip():
    cfg = _load_v4_config()
    net = HSVCGenerator(cfg).eval()

    with tempfile.TemporaryDirectory() as tmp:
        pkg_path = pathlib.Path(tmp) / "hsvc_v4_test.pth"
        net.export_package(str(pkg_path), speaker_map={"spk0": 0})
        reloaded, spk_map = HSVCGenerator.from_package(str(pkg_path), device="cpu")
        assert spk_map == {"spk0": 0}
        assert reloaded.config.use_v4_vocoder is True
        assert reloaded.config.v4_control_dim == 256
        assert reloaded.config.v4_residual_dim == 320

        for target_sr in (32000, 40000, 44100, 48000):
            reloaded.adapt_sample_rate(target_sr)
            T = 20
            content = torch.randn(1, T, cfg.content_dim)
            f0 = torch.full((1, T), 320.0)
            vuv = torch.ones(1, T)
            edb = torch.full((1, T), -20.0)
            hf = torch.full((1, T), -30.0)
            sid = torch.zeros(1, dtype=torch.long)
            with torch.no_grad():
                wav = reloaded(content, f0, vuv, edb, hf, sid)
            assert wav.shape == (1, 1, T * reloaded.config.hop_in)
            assert torch.isfinite(wav).all()


def test_v3_to_v4_upgrade_from_package():
    """Verify legacy v3 checkpoint upgrades cleanly to HSVC-v4 preserving encoder & timbre weights."""
    v3_cfg = HSVCConfig(num_speakers=8, use_v4_vocoder=False)
    v3_net = HSVCGenerator(v3_cfg).eval()
    v4_cfg = _load_v4_config()

    with tempfile.TemporaryDirectory() as tmp:
        v3_path = pathlib.Path(tmp) / "legacy_v3.pth"
        v3_net.export_package(str(v3_path), speaker_map={"spk0": 0})
        v4_net, spk_map, new_keys = HSVCGenerator.upgrade_from_package(
            str(v3_path), v4_overrides=v4_cfg.to_dict(), device="cpu"
        )
        assert spk_map == {"spk0": 0}
        assert v4_net.config.use_v4_vocoder is True
        assert len(new_keys) > 50
        assert torch.allclose(
            v3_net.timbre_bank.global_emb.weight, v4_net.timbre_bank.global_emb.weight
        )
        T = 16
        wav = v4_net(
            torch.randn(1, T, v4_cfg.content_dim),
            torch.full((1, T), 260.0),
            torch.ones(1, T),
            torch.full((1, T), -20.0),
            torch.full((1, T), -30.0),
            torch.zeros(1, dtype=torch.long),
        )
        assert wav.shape == (1, 1, T * v4_cfg.hop_in)
        assert torch.isfinite(wav).all()


def test_v4_disc_and_losses_finite_on_digital_silence():
    """Guard against complex .abs() 0/0 NaN gradients on pure-zero silence batches."""
    sr, hop, T = 48000, 480, 30
    S = T * hop
    net_d = MultiDomainSANDiscriminator(sample_rate=sr)
    env_c = SubbandEnvelopeLoss(sr)
    ps_c = PhaseAlignedSpectralLoss(sr, hop, max_hz=6000.0)
    ce_c = GlottalCycleEnvelopeLoss(sr, hop)
    hv_c = HarmonicPeakValleyLoss(sr, hop)
    hsvc_c = HSVCLoss(sr, hop)

    w = torch.cat([torch.randn(1, 1, S) * 0.1, torch.zeros(1, 1, S)], dim=0)
    g = torch.cat([torch.randn(1, 1, S) * 0.1, torch.zeros(1, 1, S)], dim=0).requires_grad_(True)
    f0 = torch.tensor([[300.0] * T, [0.0] * T])
    edb = torch.tensor([[-20.0] * T, [-90.0] * T])
    turns = torch.rand(2, S, dtype=torch.float64)

    yr, yg, _, _ = net_d(w, g.detach(), san_training=True)
    ld, _, _ = bigvsan_discriminator_loss(yr, yg)
    ld.backward()
    assert torch.isfinite(ld)
    assert all(torch.isfinite(p.grad).all() for p in net_d.parameters() if p.grad is not None)

    net_d.zero_grad()
    _, yg2, fr, fg = net_d(w, g)
    lg, _ = bigvsan_generator_loss(yg2)
    lfm = relative_feature_loss(fr, fg)
    losses = hsvc_c(w, g, energy_db=edb)
    total = (
        lg
        + lfm
        + env_c(g, w)
        + ps_c(g, w, f0)
        + ce_c(g, w, turns, f0)
        + hv_c(g, w, f0)
        + compute_sub_f0_noise_loss(g, w, f0, edb, sr, hop)
        + sum(losses.values())
    )
    total.backward()
    assert torch.isfinite(total)
    assert torch.isfinite(g.grad).all()
