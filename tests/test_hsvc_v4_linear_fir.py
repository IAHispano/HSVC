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


def test_aperiodicity_f0_and_vibrato_invariance():
    """Verify aperiodicity spans [-1, +1] consistently across low bass, speech, and 550 Hz vibrato."""
    import math
    from hsvc.vocoder.aperiodicity import compute_aperiodicity_tension_100hz

    sr, T = 48000, 120
    N = T * 480
    t = torch.arange(N, dtype=torch.float64) / sr

    def synth(f0_hz: float, vib_pct: float = 0.0, noise_db: float = -99.0):
        f0_t = f0_hz * (1.0 + (vib_pct / 100.0) * torch.sin(2.0 * math.pi * 5.5 * t))
        ph = 2.0 * math.pi * torch.cumsum(f0_t / sr, dim=0)
        y = torch.zeros(N, dtype=torch.float64)
        k = 1
        while k * f0_hz < 8000.0:
            y = y + (1.0 / (k**1.2)) * torch.sin(k * ph)
            k += 1
        y = y / y.pow(2).mean().sqrt() * 0.1
        if noise_db > -90.0:
            n = torch.randn(N, dtype=torch.float64)
            n = n / n.pow(2).mean().sqrt() * 0.1 * (10.0 ** (noise_db / 20.0))
            y = y + n
        return y.float().unsqueeze(0), f0_t[::480][:T].float().unsqueeze(0)

    y_170, f_170 = synth(170.0)
    y_550_vib, f_550 = synth(550.0, vib_pct=3.0)
    y_550_br, f_550_br = synth(550.0, vib_pct=3.0, noise_db=-12.0)
    y_bass, f_bass = synth(75.0)
    y_noise = torch.randn(1, N) * 0.1

    ap_170, _ = compute_aperiodicity_tension_100hz(y_170, sr, f_170, T)
    ap_550, _ = compute_aperiodicity_tension_100hz(y_550_vib, sr, f_550, T)
    ap_550_br, _ = compute_aperiodicity_tension_100hz(y_550_br, sr, f_550_br, T)
    ap_bass, _ = compute_aperiodicity_tension_100hz(y_bass, sr, f_bass, T)
    ap_noise, _ = compute_aperiodicity_tension_100hz(y_noise, sr, f_170, T)

    assert torch.isfinite(ap_bass).all()
    assert ap_170[0, 15:-15].median().item() < -0.85
    assert ap_550[0, 15:-15].median().item() < -0.85
    assert -0.35 < ap_550_br[0, 15:-15].median().item() < 0.15
    assert ap_noise[0, 15:-15].median().item() > 0.90


def test_swap_contrast_loss_penalizes_interharmonic_noise():
    """Verify HarmonicPeakValleyLoss.swap_contrast_loss stays ~0 on clean swaps and penalizes noise flooding."""
    import math

    sr, hop, T = 48000, 480, 40
    S = T * hop
    t = torch.arange(S, dtype=torch.float32) / sr
    clean = sum((1.0 / k) * torch.sin(2.0 * math.pi * k * 520.0 * t) for k in range(1, 16))
    clean = (clean / clean.pow(2).mean().sqrt() * 0.1).view(1, 1, S)
    f0 = torch.full((1, T), 520.0)
    hv = HarmonicPeakValleyLoss(sr, hop)

    # Different spectral tilt (simulated target speaker) with clean harmonics -> near-zero penalty
    tilted = sum((1.0 / (k**1.5)) * torch.sin(2.0 * math.pi * k * 520.0 * t) for k in range(1, 16))
    tilted = (tilted / tilted.pow(2).mean().sqrt() * 0.1).view(1, 1, S).requires_grad_(True)
    l_clean = hv.swap_contrast_loss(tilted, clean, f0, f0, margin=0.15)
    assert l_clean.item() < 0.25

    # Inter-harmonic broadband noise flooding -> strong positive penalty + finite gradients
    noisy = (clean + 0.04 * torch.randn_like(clean)).detach().requires_grad_(True)
    l_noisy = hv.swap_contrast_loss(noisy, clean, f0, f0, margin=0.15)
    assert l_noisy.item() > l_clean.item() + 0.5
    l_noisy.backward()
    assert torch.isfinite(noisy.grad).all()
    assert noisy.grad.abs().sum().item() > 0.0


def test_v4_spec_soft_limiter_forward_and_roundtrip():
    """Verify Path A (Spec2D + soft_headroom_limit) loads v3 weights with 0 mismatches and passes cleanly."""
    cfg_path = pathlib.Path(__file__).resolve().parents[1] / "hsvc" / "configs" / "48000_v4_spec.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = HSVCConfig.from_dict(data["model"])
    cfg.num_speakers = 8
    assert cfg.use_v4_vocoder is False
    assert cfg.use_soft_limiter is True

    v3_net = HSVCGenerator(HSVCConfig(num_speakers=8, use_v4_vocoder=False, use_soft_limiter=False)).eval()
    v4s_net = HSVCGenerator(cfg).eval()
    missing, unexpected = v4s_net.load_state_dict(v3_net.state_dict(), strict=True)
    assert not missing and not unexpected

    T = 20
    wav = v4s_net(
        torch.randn(1, T, cfg.content_dim),
        torch.full((1, T), 440.0),
        torch.ones(1, T),
        torch.full((1, T), -20.0),
        torch.full((1, T), -30.0),
        torch.zeros(1, dtype=torch.long),
    )
    assert wav.shape == (1, 1, T * cfg.hop_in)
    assert torch.isfinite(wav).all()
    assert wav.abs().max().item() <= 1.0
