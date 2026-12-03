"""Tests for HSVCLoss, DualDomainDiscriminator, speaker disentanglement modules, and GAN losses."""

import torch

from hsvc import (
    DualDomainDiscriminator,
    HSVCLoss,
    HardenedSpectralSpeakerCritic,
    UtteranceSpeakerAdversary,
    compute_10ms_log_rms,
    compute_band_log_energy,
    compute_f0_fundamental_loss,
    compute_five_band_log_energy,
    discriminator_loss,
    feature_loss,
    generator_loss,
)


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


def test_dual_domain_discriminator_and_gan_losses():
    disc = DualDomainDiscriminator()
    y = torch.randn(2, 1, 480 * 20) * 0.1
    y_hat = torch.randn(2, 1, 480 * 20) * 0.1
    y_d_r, y_d_g, fmap_r, fmap_g = disc(y, y_hat)

    loss_d, r_losses, g_losses = discriminator_loss(y_d_r, y_d_g)
    loss_g, gen_losses = generator_loss(y_d_g)
    loss_fm = feature_loss(fmap_r, fmap_g)

    assert len(r_losses) == len(g_losses) == len(gen_losses) > 0
    assert torch.isfinite(loss_d)
    assert torch.isfinite(loss_g)
    assert torch.isfinite(loss_fm)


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
    # Backward compatibility: loading an older checkpoint without persisted centroids
    sd_old = {k: v for k, v in sd.items() if k not in ("centroids", "centroid_init")}
    critic3 = HardenedSpectralSpeakerCritic(num_speakers=8, sr=48000)
    critic3.load_state_dict(sd_old, strict=False)
    assert not bool(critic3.centroid_init.any())


def test_five_band_and_f0_fundamental_loss():
    sr = 48000
    t = torch.arange(sr // 2, dtype=torch.float32) / sr
    # Reference has strong 160 Hz fundamental + 320 Hz 2nd harmonic; swap suppresses 160 Hz by -12 dB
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
