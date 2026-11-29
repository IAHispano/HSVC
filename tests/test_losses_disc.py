"""Tests for HSVCLoss, DualDomainDiscriminator, speaker disentanglement modules, and GAN losses."""

import torch

from hsvc import (
    DualDomainDiscriminator,
    HSVCLoss,
    HardenedSpectralSpeakerCritic,
    UtteranceSpeakerAdversary,
    compute_10ms_log_rms,
    compute_band_log_energy,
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
