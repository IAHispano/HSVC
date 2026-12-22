"""Tests for HSVCLoss, MultiDomainSANDiscriminator, HarmonicPeakValleyLoss, speaker disentanglement, and SAN GAN losses."""

import math
import torch

from hsvc import (
    HSVCLoss,
    HardenedSpectralSpeakerCritic,
    HarmonicPeakValleyLoss,
    MultiDomainSANDiscriminator,
    SubbandEnvelopeLoss,
    UtteranceSpeakerAdversary,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_10ms_log_rms,
    compute_band_log_energy,
    compute_f0_fundamental_loss,
    compute_five_band_log_energy,
    relative_feature_loss,
)
from hsvc.vocoder.losses import compute_sub_f0_noise_loss


def test_hsvc_loss_and_band_energy():
    crit = HSVCLoss(sr=48000, hop_in=480)
    y = torch.randn(2, 1, 480 * 40) * 0.1
    y_hat = y + torch.randn_like(y) * 0.01
    energy_db = torch.full((2, 40), -20.0)
    energy_db[:, :10] = -80.0

    losses = crit(y, y_hat, energy_db=energy_db)
    for k in ("mel", "stft_mag", "stft_sc", "delta", "rms", "silence"):
        assert k in losses
        assert torch.isfinite(losses[k])
        assert float(losses[k]) >= 0.0

    rms = compute_10ms_log_rms(y, hop=480)
    assert rms.shape == (2, 40)

    mask = (energy_db > -55.0).float()
    e_sub, e_low, e_mid, e_hf = compute_band_log_energy(y, sr=48000, frame_mask_bt=mask)
    for band in (e_sub, e_low, e_mid, e_hf):
        assert band.shape == (2,)
        assert torch.isfinite(band).all()


def test_multi_domain_san_discriminator_and_losses_finite_on_digital_silence():
    """Verify MultiDomainSANDiscriminator + SAN GAN + auxiliary losses have finite gradients on digital silence."""
    sr, hop, T = 48000, 480, 30
    S = T * hop
    net_d = MultiDomainSANDiscriminator(sample_rate=sr)
    env_c = SubbandEnvelopeLoss(sr)
    hv_c = HarmonicPeakValleyLoss(sr, hop)
    hsvc_c = HSVCLoss(sr, hop)

    w = torch.cat([torch.randn(1, 1, S) * 0.1, torch.zeros(1, 1, S)], dim=0)
    g = torch.cat([torch.randn(1, 1, S) * 0.1, torch.zeros(1, 1, S)], dim=0).requires_grad_(True)
    f0 = torch.tensor([[300.0] * T, [0.0] * T])
    edb = torch.tensor([[-20.0] * T, [-90.0] * T])

    yr, yg, _, _ = net_d(w, g.detach(), san_training=True)
    ld, r_losses, g_losses = bigvsan_discriminator_loss(yr, yg)
    ld.backward()
    assert len(r_losses) == len(g_losses) == 12
    assert torch.isfinite(ld)
    assert all(torch.isfinite(p.grad).all() for p in net_d.parameters() if p.grad is not None)
    net_d.normalize_san_weights()

    net_d.zero_grad()
    _, yg2, fr, fg = net_d(w, g)
    lg, gen_losses = bigvsan_generator_loss(yg2)
    lfm = relative_feature_loss(fr, fg)
    assert len(gen_losses) == 12
    losses = hsvc_c(w, g, energy_db=edb)
    total = (
        lg
        + lfm
        + env_c(g, w)
        + hv_c(g, w, f0)
        + compute_sub_f0_noise_loss(g, w, f0, edb, sr, hop)
        + sum(losses.values())
    )
    total.backward()
    assert torch.isfinite(total)
    assert torch.isfinite(g.grad).all()


def test_swap_contrast_loss_penalizes_interharmonic_noise():
    """Verify HarmonicPeakValleyLoss.swap_contrast_loss stays ~0 on clean swaps and penalizes noise flooding."""
    sr, hop, T = 48000, 480, 40
    S = T * hop
    t = torch.arange(S, dtype=torch.float32) / sr
    clean = sum((1.0 / k) * torch.sin(2.0 * math.pi * k * 520.0 * t) for k in range(1, 16))
    clean = (clean / clean.pow(2).mean().sqrt() * 0.1).view(1, 1, S)
    f0 = torch.full((1, T), 520.0)
    hv = HarmonicPeakValleyLoss(sr, hop)

    tilted = sum((1.0 / (k**1.5)) * torch.sin(2.0 * math.pi * k * 520.0 * t) for k in range(1, 16))
    tilted = (tilted / tilted.pow(2).mean().sqrt() * 0.1).view(1, 1, S).requires_grad_(True)
    l_clean = hv.swap_contrast_loss(tilted, clean, f0, f0, margin=0.15)
    assert l_clean.item() < 0.25

    noisy = (clean + 0.04 * torch.randn_like(clean)).detach().requires_grad_(True)
    l_noisy = hv.swap_contrast_loss(noisy, clean, f0, f0, margin=0.15)
    assert l_noisy.item() > l_clean.item() + 0.5
    l_noisy.backward()
    assert torch.isfinite(noisy.grad).all()
    assert noisy.grad.abs().sum().item() > 0.0


def test_speaker_adversary_and_critic():
    adv = UtteranceSpeakerAdversary(in_dim=64, num_speakers=8)
    z = torch.randn(2, 30, 64, requires_grad=True)
    mask = torch.ones(2, 30)
    logits = adv(z, mask, lambd=0.25)
    assert logits.shape == (2, 8)
    logits.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    critic = HardenedSpectralSpeakerCritic(num_speakers=8, sr=48000)
    wav = torch.randn(2, 1, 480 * 30) * 0.1
    sid = torch.tensor([0, 1], dtype=torch.long)
    sc_logits, emb = critic(wav, mask, apply_specaug=True)
    assert sc_logits.shape == (2, 8)
    assert emb.shape == (2, 512)
    critic.update_centroids(emb.detach(), sid)
    assert bool(critic.centroid_init[0]) and bool(critic.centroid_init[1])
    sd = critic.state_dict()
    assert "centroids" in sd and "centroid_init" in sd
    critic2 = HardenedSpectralSpeakerCritic(num_speakers=8, sr=48000)
    critic2.load_state_dict(sd, strict=True)
    assert bool(critic2.centroid_init[0]) and bool(critic2.centroid_init[1])
    sd_old = {k: v for k, v in sd.items() if k not in ("centroids", "centroid_init")}
    critic3 = HardenedSpectralSpeakerCritic(num_speakers=8, sr=48000)
    critic3.load_state_dict(sd_old, strict=False)
    assert not bool(critic3.centroid_init.any())


def test_five_band_and_f0_fundamental_loss():
    sr = 48000
    t = torch.arange(sr // 2, dtype=torch.float32) / sr
    y_ref = (0.30 * torch.sin(2.0 * torch.pi * 160.0 * t) + 0.15 * torch.sin(2.0 * torch.pi * 320.0 * t)).view(1, 1, -1)
    y_sup = (0.07 * torch.sin(2.0 * torch.pi * 160.0 * t) + 0.15 * torch.sin(2.0 * torch.pi * 320.0 * t)).view(1, 1, -1)
    f0 = torch.full((1, 50), 160.0)
    e_db = torch.full((1, 50), -18.0)
    mask = torch.ones((1, 50))

    e_sub, e_low, e_mid, e_hi48, e_hf, pwr_r, freqs = compute_five_band_log_energy(y_ref, sr=sr, frame_mask_bt=mask)
    _, _, _, _, _, pwr_s, _ = compute_five_band_log_energy(y_sup, sr=sr, frame_mask_bt=mask)
    for b in (e_sub, e_low, e_mid, e_hi48, e_hf):
        assert b.shape == (1,) and torch.isfinite(b).all()

    loss_same = compute_f0_fundamental_loss(pwr_r, pwr_r, freqs, f0, e_db, margin_db=3.0)
    loss_drop = compute_f0_fundamental_loss(pwr_s, pwr_r, freqs, f0, e_db, margin_db=3.0)
    assert float(loss_same) == 0.0
    assert float(loss_drop) > 5.0
