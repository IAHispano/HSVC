"""Phase-invariant multi-resolution spectral, mel, delta, dynamics, and silence losses for HSVC."""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvc.audio import mel_filterbank, mel_frequencies


def compute_10ms_log_rms(wav: torch.Tensor, hop: int = 480) -> torch.Tensor:
    """
    Compute frame-level 10 ms natural-log RMS loudness for dynamics matching.

    Args:
        wav (torch.Tensor): Audio tensor of shape [B, 1, Samples].
        hop (int): Frame hop length in samples (480 = 10 ms at 48 kHz).

    Returns:
        torch.Tensor: Per-frame log-RMS envelope of shape [B, Samples // hop].
    """
    B, _, S = wav.shape
    n_f = S // hop
    frames = wav[:, 0, : n_f * hop].view(B, n_f, hop)
    rms = torch.sqrt(frames.float().pow(2).mean(dim=-1) + 1e-10)
    return torch.log(rms.clamp_min(1e-5))


class HSVCLoss(nn.Module):
    """
    Composite reconstruction objective for 48 kHz HSVC training.

    Combines 4-scale STFT spectral convergence and log-magnitude L1, high-frequency-weighted
    (>= 4 kHz boosted 1.35x) multi-resolution log-Mel L1, time/frequency Mel derivative deltas,
    10 ms RMS loudness matching, and an explicit time-domain silence-floor penalty.

    Args:
        sr (int): Audio sampling rate in Hz (default: 48000).
        hop_in (int): Frontend frame hop in samples (default: 480).
    """

    def __init__(self, sr: int = 48000, hop_in: int = 480):
        super().__init__()
        self.sr = sr
        self.hop_in = hop_in
        self.stft_cfgs = [
            (512, max(64, hop_in // 4), 512, 48),
            (1024, max(128, hop_in // 2), 1024, 80),
            (2048, hop_in, 2048, 128),
            (4096, hop_in * 2, 4096, 128),
        ]
        for i, (n_fft, hop, win, n_mels) in enumerate(self.stft_cfgs):
            self.register_buffer(f"win_{i}", torch.hann_window(win), persistent=False)
            fb = torch.from_numpy(
                mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=sr / 2)
            ).float()
            self.register_buffer(f"mel_{i}", fb, persistent=False)
            mel_f = mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=sr / 2)
            w_hf = torch.from_numpy(np.where(mel_f >= 4000.0, 1.35, 1.0).astype(np.float32)).view(1, n_mels, 1)
            self.register_buffer(f"mel_w_{i}", w_hf, persistent=False)

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor, energy_db: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all spectral, dynamics, and silence loss components.

        Args:
            y (torch.Tensor): Reference 48 kHz audio, shape [B, 1, Samples].
            y_hat (torch.Tensor): Synthesized 48 kHz audio, shape [B, 1, Samples].
            energy_db (Optional[torch.Tensor]): 100 Hz input loudness in dBFS, shape [B, T],
                used to mask frames below -62 dBFS for explicit silence suppression.

        Returns:
            Dict[str, torch.Tensor]: Dictionary with keys ``mel``, ``stft_mag``, ``stft_sc``,
                ``delta``, ``rms``, and ``silence``.
        """
        y_f = y.float().squeeze(1)
        yh_f = y_hat.float().squeeze(1)

        loss_mel = 0.0
        loss_stft_mag = 0.0
        loss_stft_sc = 0.0
        loss_delta = 0.0

        for i, (n_fft, hop, win, _) in enumerate(self.stft_cfgs):
            w = getattr(self, f"win_{i}")
            fb = getattr(self, f"mel_{i}")
            mw = getattr(self, f"mel_w_{i}")
            sr_c = torch.stft(y_f, n_fft, hop, win, w, center=True, return_complex=True)
            sg_c = torch.stft(yh_f, n_fft, hop, win, w, center=True, return_complex=True)

            mr = torch.sqrt(sr_c.real.pow(2) + sr_c.imag.pow(2) + 1e-7)
            mg = torch.sqrt(sg_c.real.pow(2) + sg_c.imag.pow(2) + 1e-7)

            loss_stft_sc = loss_stft_sc + torch.norm(mr - mg, p="fro") / (torch.norm(mr, p="fro") + 1e-6)
            loss_stft_mag = loss_stft_mag + F.l1_loss(
                torch.log(mr.clamp_min(1e-5)), torch.log(mg.clamp_min(1e-5))
            )

            mel_r = torch.log((fb @ mr).clamp_min(1e-5))
            mel_g = torch.log((fb @ mg).clamp_min(1e-5))
            loss_mel = loss_mel + (torch.abs(mel_r - mel_g) * mw).mean()

            if n_fft == 2048:
                dt_r = mel_r[..., 1:] - mel_r[..., :-1]
                dt_g = mel_g[..., 1:] - mel_g[..., :-1]
                df_r = mel_r[:, 1:, :] - mel_r[:, :-1, :]
                df_g = mel_g[:, 1:, :] - mel_g[:, :-1, :]
                loss_delta = F.l1_loss(dt_r, dt_g) + F.l1_loss(df_r, df_g)

        n = float(len(self.stft_cfgs))
        loss_mel = loss_mel / n
        loss_stft_mag = loss_stft_mag / n
        loss_stft_sc = loss_stft_sc / n
        loss_rms = F.l1_loss(compute_10ms_log_rms(y_hat, self.hop_in), compute_10ms_log_rms(y, self.hop_in))

        loss_sil = y_f.new_tensor(0.0)
        if energy_db is not None:
            sil_mask_100 = (energy_db < -62.0).float()
            if sil_mask_100.sum() > 0:
                sil_mask_sr = F.interpolate(
                    sil_mask_100.unsqueeze(1), size=y_f.shape[-1], mode="nearest"
                ).squeeze(1)
                loss_sil = (torch.abs(yh_f - y_f) * sil_mask_sr).sum() / sil_mask_sr.sum().clamp_min(1.0)

        return {
            "mel": loss_mel,
            "stft_mag": loss_stft_mag,
            "stft_sc": loss_stft_sc,
            "delta": loss_delta,
            "rms": loss_rms,
            "silence": loss_sil,
        }


def feature_loss(fmap_r, fmap_g):
    """L1 feature-matching loss between real and generated discriminator feature maps."""
    return 2.0 * sum(
        torch.mean(torch.abs(rl - gl))
        for dr, dg in zip(fmap_r, fmap_g)
        for rl, gl in zip(dr, dg)
    )


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    """LS-GAN discriminator loss."""
    loss = 0.0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1.0 - dr.float()) ** 2)
        g_loss = torch.mean(dg.float() ** 2)
        loss = loss + r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())
    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    """LS-GAN generator adversarial loss."""
    loss = 0.0
    gen_losses = []
    for dg in disc_outputs:
        l = torch.mean((1.0 - dg.float()) ** 2)
        loss = loss + l
        gen_losses.append(l.item())
    return loss, gen_losses


def compute_band_log_energy(
    wav_b1t: torch.Tensor,
    sr: int = 48000,
    n_fft: int = 2048,
    hop: int = 480,
    frame_mask_bt: Optional[torch.Tensor] = None,
):
    """Frame-masked per-utterance log-power (dB) in sub (60-150 Hz), low (150-320 Hz), mid (320-8000 Hz), and HF (8000-20000 Hz)."""
    x = wav_b1t[:, 0].float()
    win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    S = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    pwr = S.real.pow(2) + S.imag.pow(2)
    T_s = pwr.shape[2]
    if frame_mask_bt is not None:
        m = F.interpolate(frame_mask_bt.float().unsqueeze(1), size=T_s, mode="nearest")[:, 0]
        denom = m.sum(dim=1).clamp_min(1.0)
    else:
        m = None
        denom = None
    freqs = torch.linspace(0.0, sr * 0.5, pwr.shape[1], device=x.device)
    m_sub = (freqs >= 60.0) & (freqs <= 150.0)
    m_low = (freqs > 150.0) & (freqs <= 320.0)
    m_mid = (freqs > 320.0) & (freqs <= min(8000.0, sr * 0.45))
    m_hf = (freqs > 8000.0) & (freqs <= min(20000.0, sr * 0.48))
    scale = 10.0 / float(np.log(10.0))

    def _band(bmask):
        bp = pwr[:, bmask, :].mean(dim=1)
        avg_p = ((bp * m).sum(dim=1) / denom) if m is not None else bp.mean(dim=1)
        return torch.log(avg_p + 1e-10) * scale

    e_sub = _band(m_sub)
    e_low = _band(m_low)
    e_mid = _band(m_mid)
    e_hf = _band(m_hf) if m_hf.any() else e_mid
    return e_sub, e_low, e_mid, e_hf


def compute_sub_f0_noise_loss(
    y_hat: torch.Tensor,
    y_ref: torch.Tensor,
    f0_100hz: torch.Tensor,
    energy_db: torch.Tensor,
    sr: int,
    hop_in: int,
) -> torch.Tensor:
    """Penalize excess sub-fundamental noise energy (60 Hz .. 0.72*f0) on voiced singing frames."""
    n_fft = 2048 if sr >= 32000 else 1024
    hop = hop_in
    win = torch.hann_window(n_fft, device=y_hat.device, dtype=torch.float32)
    sg_c = torch.stft(y_hat[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True)
    sr_c = torch.stft(y_ref[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True)
    sg = sg_c.real.square() + sg_c.imag.square()
    sr_p = sr_c.real.square() + sr_c.imag.square()
    T = min(sg.shape[-1], f0_100hz.shape[-1])
    sg, sr_p = sg[..., :T], sr_p[..., :T]
    f0_t = f0_100hz[:, :T].float()
    e_t = energy_db[:, :T].float()

    voiced_high = (f0_t > 220.0) & (e_t > -50.0)
    if not voiced_high.any():
        return y_hat.new_tensor(0.0)

    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=y_hat.device, dtype=torch.float32).view(1, -1, 1)
    sub_mask = (freqs >= 60.0) & (freqs <= (0.72 * f0_t).unsqueeze(1)) & voiced_high.unsqueeze(1)
    if not sub_mask.any():
        return y_hat.new_tensor(0.0)

    sub_g = torch.log(sg.clamp_min(1e-10))
    sub_r = torch.log(sr_p.clamp_min(1e-10))
    excess = F.relu(sub_g - sub_r - 0.35)
    return (excess * sub_mask.float()).sum() / sub_mask.float().sum().clamp_min(1.0)


def five_band_log_energy_from_power(
    pwr: torch.Tensor,
    freqs: torch.Tensor,
    sr: int = 48000,
    frame_mask_bt: Optional[torch.Tensor] = None,
):
    """Aggregate precomputed STFT power ``[B, F, T]`` into 5 log-power bands (dB) under ``frame_mask_bt``."""
    T_s = pwr.shape[2]
    if frame_mask_bt is not None:
        m = F.interpolate(frame_mask_bt.float().unsqueeze(1), size=T_s, mode="nearest")[:, 0]
        denom = m.sum(dim=1).clamp_min(1.0)
    else:
        m = None
        denom = None
    scale = 10.0 / float(np.log(10.0))

    def _band(lo: float, hi: float) -> torch.Tensor:
        bmask = (freqs >= lo) & (freqs <= hi)
        if not bmask.any():
            return pwr.new_zeros((pwr.shape[0],))
        bp = pwr[:, bmask, :].mean(dim=1)
        avg_p = ((bp * m).sum(dim=1) / denom) if m is not None else bp.mean(dim=1)
        return torch.log(avg_p + 1e-10) * scale

    e_sub = _band(60.0, 150.0)
    e_low = _band(150.0, 320.0)
    e_mid = _band(320.0, min(4000.0, sr * 0.45))
    e_hi48 = _band(4000.0, min(8000.0, sr * 0.48))
    e_hf = _band(8000.0, min(20000.0, sr * 0.48)) if sr > 16000 else e_hi48
    return e_sub, e_low, e_mid, e_hi48, e_hf


def compute_five_band_log_energy(
    wav_b1t: torch.Tensor,
    sr: int = 48000,
    n_fft: int = 2048,
    hop: int = 480,
    frame_mask_bt: Optional[torch.Tensor] = None,
):
    """Frame-masked log-power (dB) in sub (60-150), low (150-320), mid (320-4k), hi48 (4k-8k), and hf (8k-20k), plus STFT power & freqs."""
    x = wav_b1t[:, 0].float()
    win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    S = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    pwr = S.real.pow(2) + S.imag.pow(2)
    freqs = torch.linspace(0.0, sr * 0.5, pwr.shape[1], device=x.device)
    e_sub, e_low, e_mid, e_hi48, e_hf = five_band_log_energy_from_power(
        pwr, freqs, sr=sr, frame_mask_bt=frame_mask_bt
    )
    return e_sub, e_low, e_mid, e_hi48, e_hf, pwr, freqs


def compute_f0_fundamental_loss(
    pwr_swap: torch.Tensor,
    pwr_ref: torch.Tensor,
    freqs: torch.Tensor,
    f0_100hz: torch.Tensor,
    energy_db: torch.Tensor,
    margin_db: float = 3.0,
) -> torch.Tensor:
    """Penalize fundamental (0.78*f0 .. 1.32*f0) energy attenuation beyond ``margin_db`` on unshifted voiced swaps."""
    T_s = pwr_swap.shape[2]
    f0_s = F.interpolate(f0_100hz.float().unsqueeze(1), size=T_s, mode="nearest")[:, 0]
    e_s = F.interpolate(energy_db.float().unsqueeze(1), size=T_s, mode="nearest")[:, 0]
    voiced = (f0_s >= 55.0) & (f0_s <= 600.0) & (e_s > -45.0)
    if not voiced.any():
        return pwr_swap.new_tensor(0.0)

    fr = freqs.view(1, -1, 1)
    f0_b = f0_s.unsqueeze(1)
    fund_mask = (fr >= 0.78 * f0_b) & (fr <= 1.32 * f0_b) & voiced.unsqueeze(1)
    if not fund_mask.any():
        return pwr_swap.new_tensor(0.0)

    fm = fund_mask.float()
    denom = fm.sum(dim=1).clamp_min(1.0)
    scale = 10.0 / float(np.log(10.0))
    db_s = torch.log((pwr_swap * fm).sum(dim=1) / denom + 1e-10) * scale
    db_r = torch.log((pwr_ref * fm).sum(dim=1) / denom + 1e-10) * scale
    v_f = voiced.float()
    drop = F.relu((db_r - db_s) - margin_db)
    return (drop * v_f).sum() / v_f.sum().clamp_min(1.0)


class SubbandEnvelopeLoss(nn.Module):
    """High-band Hilbert analytic-envelope modulation spectrum loss for HSVC-v4.

    Compares the log modulation power spectrum (up to 1500 Hz) of normalized Hilbert envelopes
    in 3-6, 6-10, and 10-16 kHz bands so high-frequency glottal bursts, breath air, and fricative
    textures match natural recordings rather than getting smoothed away by STFT magnitude losses.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        band_edges=(3000.0, 6000.0, 10000.0, 16000.0),
        fft_size: int = 2048,
        hop: int = 512,
        max_hz: float = 1500.0,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        nyq = float(sample_rate) / 2.0
        edges = []
        for hz in band_edges:
            v = min(float(hz), nyq)
            if not edges or v > edges[-1] + 50.0:
                edges.append(v)
        self.edges = edges
        self.fft_size = int(fft_size)
        self.hop = int(hop)
        self.bins = max(2, int(max_hz * self.fft_size / float(sample_rate)) + 1)
        win = torch.hann_window(self.fft_size)
        self.register_buffer("window", win / win.sum(), persistent=False)

    def _envelopes(self, x: torch.Tensor):
        length = x.shape[-1]
        spec = torch.fft.rfft(x)
        freqs = torch.fft.rfftfreq(length, 1.0 / float(self.sample_rate), device=x.device)
        masks = torch.stack([(freqs >= lo) & (freqs < hi) for lo, hi in zip(self.edges[:-1], self.edges[1:])])
        one_sided = spec.unsqueeze(1) * masks
        analytic = torch.fft.ifft(F.pad(one_sided, (0, length - one_sided.shape[-1])), n=length) * 2.0
        env = (analytic.real.square() + analytic.imag.square() + 1e-12).sqrt()
        mean = env.mean(dim=-1, keepdim=True)
        return env / mean.clamp_min(1e-5), mean

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if len(self.edges) < 2 or y.shape[-1] < self.fft_size:
            return y_hat.new_tensor(0.0)
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            batch = y.shape[0]
            envs, means = self._envelopes(torch.cat((y_hat, y), dim=0).squeeze(1).float())
            bands = envs.shape[1]
            spec = torch.stft(
                (envs - 1.0).flatten(0, 1),
                self.fft_size,
                self.hop,
                window=self.window,
                return_complex=True,
            )[:, : self.bins]
            power = torch.log((spec.real.square() + spec.imag.square()).mean(dim=-1) + 1e-6).view(2, batch, bands, -1)
            audible = (means[batch:] > 1e-4).to(power.dtype)
            diff = (power[0] - power[1]).abs().mean(dim=-1, keepdim=True) * audible
            return diff.sum() / audible.sum().clamp_min(1.0)


def bigvsan_discriminator_loss(disc_real_outputs, disc_generated_outputs):
    """BigVSAN discriminator loss normalized across SAN heads (arXiv:2301.12811)."""
    loss_real = 0.0
    loss_fake = 0.0
    r_losses = []
    g_losses = []
    n = max(1, len(disc_real_outputs))
    for (real_fun, real_dir), (fake_fun, fake_dir) in zip(disc_real_outputs, disc_generated_outputs):
        r_l = torch.mean(F.softplus(1.0 - real_fun.float()).square()) + torch.mean(
            F.softplus(1.0 - real_dir.float()).square()
        )
        g_l = torch.mean(F.softplus(fake_fun.float()).square()) - torch.mean(
            F.softplus(1.0 - fake_dir.float()).square()
        )
        loss_real = loss_real + r_l
        loss_fake = loss_fake + g_l
        r_losses.append(float(r_l.item()))
        g_losses.append(float(g_l.item()))
    return (loss_real + loss_fake) / float(n), r_losses, g_losses


def bigvsan_generator_loss(disc_outputs):
    """BigVSAN generator softplus loss normalized across SAN heads."""
    loss = 0.0
    gen_losses = []
    n = max(1, len(disc_outputs))
    for dg in disc_outputs:
        if isinstance(dg, (list, tuple)):
            dg = dg[0]
        l = torch.mean(F.softplus(1.0 - dg.float()).square())
        loss = loss + l
        gen_losses.append(float(l.item()))
    return loss / float(n), gen_losses


def lecam_discriminator_reg(
    disc_real_outputs,
    disc_generated_outputs,
    ema_real: Optional[List[float]] = None,
    ema_fake: Optional[List[float]] = None,
):
    """Per-head LeCam GAN logit regularization (Tseng et al., CVPR 2021).

    Prevents SAN discriminator heads from drifting into unbounded negative margin
    collapse during single-speaker or limited-diversity fine-tuning while adding
    zero bias at Nash equilibrium.
    """
    n = max(1, len(disc_real_outputs))
    r_means: List[float] = []
    f_means: List[float] = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        rf = dr[0] if isinstance(dr, (list, tuple)) else dr
        ff = dg[0] if isinstance(dg, (list, tuple)) else dg
        r_means.append(float(rf.detach().float().mean().item()))
        f_means.append(float(ff.detach().float().mean().item()))
    if ema_real is None or len(ema_real) != len(r_means):
        ema_real = list(r_means)
    if ema_fake is None or len(ema_fake) != len(f_means):
        ema_fake = list(f_means)
    reg = None
    for (dr, dg), er, ef in zip(zip(disc_real_outputs, disc_generated_outputs), ema_real, ema_fake):
        rf = (dr[0] if isinstance(dr, (list, tuple)) else dr).float()
        ff = (dg[0] if isinstance(dg, (list, tuple)) else dg).float()
        term = F.relu(rf - float(ef)).square().mean() + F.relu(float(er) - ff).square().mean()
        reg = term if reg is None else (reg + term)
    if reg is None:
        return torch.tensor(0.0), r_means, f_means
    return reg / float(n), r_means, f_means


def relative_feature_loss(fmap_r, fmap_g):
    """Scale-invariant relative L1 feature matching across discriminator layers."""
    total = 0.0
    n_heads = max(1, len(fmap_r))
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl_f = rl.float()
            err = torch.mean(torch.abs(rl_f - gl.float()))
            total = total + err / (rl_f.abs().mean().detach() + 1e-6)
    return 2.0 * total / float(n_heads)
