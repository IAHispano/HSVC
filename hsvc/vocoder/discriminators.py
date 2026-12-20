"""Dual-domain discriminators and SpecAugment-hardened speaker disentanglement critics for HSVC."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.nn.utils.parametrizations import weight_norm

from hsvc.audio import mel_filterbank


class _GradReverse(Function):
    """Autograd Gradient Reversal Layer (GRL) for adversarial speaker invariance."""

    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    """Apply identity forward and negated-scaled backward gradient reversal."""
    return _GradReverse.apply(x, lambd)


class CompactPeriodDisc(nn.Module):
    """
    Lightweight Multi-Period Discriminator sub-network operating on 2D reshaped waveforms.

    Args:
        period (int): Prime period used to fold the 1D waveform into 2D periodic columns.
    """

    def __init__(self, period: int):
        super().__init__()
        self.period = period
        chs = [1, 16, 64, 256, 512, 512]
        strides = [3, 3, 3, 3, 1]
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), (strides[i], 1), padding=(2, 0)))
                for i in range(len(strides))
            ]
        )
        self.post = weight_norm(nn.Conv2d(512, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        B, C, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - (T % self.period)), mode="reflect")
        x = x.view(B, C, -1, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class HannSTFTDisc(nn.Module):
    """
    Multi-Resolution STFT Discriminator using a Hann window on linear + log magnitudes.

    Args:
        n_fft (int): STFT FFT size.
        hop (int): STFT hop size in samples.
        win (int): Hann window length in samples.
    """

    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(2, 32, (3, 9), stride=(1, 1), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 64, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 64, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 64, (3, 3), stride=(1, 1), padding=(1, 1))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(64, 1, (3, 3), 1, padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        fmap = []
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            stft = torch.stft(
                x.float().squeeze(1),
                self.n_fft,
                self.hop,
                self.win,
                self.window,
                center=True,
                return_complex=True,
            )
            mag = stft.abs()
            log_mag = torch.log(mag.clamp_min(1e-5))
            h = torch.stack([mag, log_mag], dim=1).transpose(2, 3).to(x.dtype)
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return torch.flatten(h, 1, -1), fmap


class DualDomainDiscriminator(nn.Module):
    """
    Combined waveform-period (MPD: 2, 3, 5, 7, 11) and 3-scale Hann STFT discriminator.

    Evaluates real and generated 48 kHz audio in both time-periodic and time-frequency
    domains, returning logits and intermediate feature maps for hinge/LSGAN + FM losses.
    """

    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList(
            [CompactPeriodDisc(p) for p in [2, 3, 5, 7, 11]]
            + [
                HannSTFTDisc(512, 128, 512),
                HannSTFTDisc(1024, 256, 1024),
                HannSTFTDisc(2048, 512, 2048),
            ]
        )

    def forward_single(self, x: torch.Tensor, san_training: bool = False, return_fmaps: bool = True):
        """Run all discriminators on a single waveform tensor without real/fake concatenation."""
        outs, fmaps_all = [], []
        for d in self.discs:
            out, fm = d(x)
            outs.append(out)
            if return_fmaps:
                fmaps_all.append(fm)
        return outs, fmaps_all

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        """
        Discriminate real waveforms ``y`` against generated waveforms ``y_hat``.

        Args:
            y (torch.Tensor): Real 48 kHz waveforms, shape [B, 1, Samples].
            y_hat (torch.Tensor): Generated 48 kHz waveforms, shape [B, 1, Samples].

        Returns:
            Tuple[list, list, list, list]: (real_logits, gen_logits, real_fmaps, gen_fmaps).
        """
        y_rs, y_gs, f_rs, f_gs = [], [], [], []
        for d in self.discs:
            yr, fr = d(y)
            yg, fg = d(y_hat)
            y_rs.append(yr)
            y_gs.append(yg)
            f_rs.append(fr)
            f_gs.append(fg)
        return y_rs, y_gs, f_rs, f_gs


class UtteranceSpeakerAdversary(nn.Module):
    """
    Utterance-level GRL speaker classifier applied to the content bottleneck during pretraining.

    Pools masked mean and standard deviation across active speech frames so gradient reversal
    removes global speaker bias while leaving local phonetic transitions untouched.

    Args:
        in_dim (int): Bottleneck channel dimension.
        num_speakers (int): Number of training speaker classes.
        hidden (int): Hidden MLP width.
    """

    def __init__(self, in_dim: int, num_speakers: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, num_speakers),
        )

    def forward(self, z_content: torch.Tensor, active_mask: torch.Tensor, lambd: float = 0.14) -> torch.Tensor:
        z_rev = grad_reverse(z_content, lambd)
        w = active_mask.unsqueeze(-1)
        denom = w.sum(dim=1).clamp_min(1.0)
        mean = (z_rev * w).sum(dim=1) / denom
        var = (((z_rev - mean.unsqueeze(1)) ** 2) * w).sum(dim=1) / denom
        std = torch.sqrt(var + 1e-5)
        return self.net(torch.cat([mean, std], dim=-1))


class HardenedSpectralSpeakerCritic(nn.Module):
    """
    SpecAugment-hardened spectral speaker critic with EMA cosine speaker centroids.

    Trained on real audio during multi-speaker pretraining to guide cross-speaker swap
    timbre transfer without allowing narrowband spectral shortcuts.

    Args:
        num_speakers (int): Number of speaker classes.
        n_mels (int): Number of Mel filterbank channels (40 Hz to 16 kHz).
        sr (int): Audio sampling rate in Hz.
    """

    def __init__(self, num_speakers: int, n_mels: int = 80, sr: int = 48000):
        super().__init__()
        self.n_fft = 1024
        self.hop = 480
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        fb = torch.from_numpy(
            mel_filterbank(sr=sr, n_fft=self.n_fft, n_mels=n_mels, fmin=40.0, fmax=min(16000.0, sr / 2.0))
        ).float()
        self.register_buffer("mel_fb", fb, persistent=False)
        self.register_buffer("centroids", torch.zeros(num_speakers, 512), persistent=True)
        self.register_buffer("centroid_init", torch.zeros(num_speakers, dtype=torch.bool), persistent=True)

        self.net = nn.Sequential(
            nn.Conv1d(n_mels, 192, 5, padding=2),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Conv1d(192, 192, 3, dilation=2, padding=2),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Conv1d(192, 256, 3, dilation=3, padding=3),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Conv1d(256, 256, 1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, num_speakers),
        )

    def extract_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute mean-normalized 80-bin log-Mel spectrogram from [B, 1, Samples] audio."""
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            w = wav.float().squeeze(1)
            stft = torch.stft(w, self.n_fft, self.hop, self.n_fft, self.window, center=True, return_complex=True)
            mag = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-7)
            mel = torch.log((self.mel_fb @ mag).clamp_min(1e-5))
            mel = mel - mel.mean(dim=(1, 2), keepdim=True)
        return mel

    def _freq_mask(self, mel: torch.Tensor, max_width: int = 14, num_masks: int = 2) -> torch.Tensor:
        _, M, _ = mel.shape
        out = mel.clone()
        for _ in range(num_masks):
            w = int(torch.randint(4, max_width + 1, (1,)).item())
            f0 = int(torch.randint(0, max(1, M - w), (1,)).item())
            out[:, f0 : f0 + w, :] = 0.0
        return out

    @torch.no_grad()
    def update_centroids(self, emb: torch.Tensor, sid: torch.Tensor, momentum: float = 0.95):
        """Update per-speaker normalized EMA centroids from clean real-audio embeddings."""
        for i in range(sid.shape[0]):
            s = int(sid[i].item())
            if not self.centroid_init[s]:
                self.centroids[s] = emb[i].detach()
                self.centroid_init[s] = True
            else:
                updated = momentum * self.centroids[s] + (1.0 - momentum) * emb[i].detach()
                self.centroids[s] = F.normalize(updated, dim=0)

    def forward(
        self,
        wav: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        apply_specaug: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (speaker_logits [B, num_speakers], l2_normalized_embedding [B, 512])."""
        mel = self.extract_mel(wav)
        if apply_specaug:
            mel = self._freq_mask(mel)
        h = self.net(mel)
        if active_mask is not None:
            m = F.interpolate(active_mask.unsqueeze(1).float(), size=h.shape[-1], mode="nearest")
            denom = m.sum(dim=-1).clamp_min(1.0)
            mean = (h * m).sum(dim=-1) / denom
            var = (((h - mean.unsqueeze(-1)) ** 2) * m).sum(dim=-1) / denom
            std = torch.sqrt(var + 1e-5)
        else:
            mean = h.mean(dim=-1)
            std = h.std(dim=-1, unbiased=False)
        emb = torch.cat([mean, std], dim=-1)
        return self.head(emb), F.normalize(emb, dim=-1)


# ---------------------------------------------------------------------------
# HSVC-v4 Multi-Domain SAN Discriminator Suite
# Slicing-Adversarial Network (SAN, arXiv:2301.12811) heads across multi-period
# waveform, compressed STFT magnitude, STFT phase, and subband Hilbert envelope domains.
# ---------------------------------------------------------------------------


def _normalize_san_weight(weight: torch.Tensor) -> torch.Tensor:
    shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
    norm = weight.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
    return weight / norm.view(shape)


class SANConv2d(nn.Conv2d):
    """Slicing Adversarial Network 2D projection head (BigVSAN / ICLR 2024).

    Splits the final discriminator projection into a unit-sphere direction and a clamped scale.
    Call ``normalize_weight()`` after each discriminator optimizer step.
    """

    SCALE_MIN: float = 1e-4
    SCALE_MAX: float = 4.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        scale = self.weight.detach().flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
        self.weight = nn.Parameter(self.weight.detach() / scale.view(-1, 1, 1, 1))
        self.scale = nn.Parameter(scale)
        if self.bias is not None:
            self.bias = nn.Parameter(
                torch.zeros(self.in_channels, device=self.weight.device, dtype=self.weight.dtype)
            )

    def forward(self, x: torch.Tensor, san_training: bool = False):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            direction = _normalize_san_weight(self.weight.float())
            scale = self.scale.float().clamp(self.SCALE_MIN, self.SCALE_MAX).view(1, self.out_channels, 1, 1)
            if self.bias is not None:
                x_f = x_f + self.bias.float().view(1, self.in_channels, 1, 1)
            if not san_training:
                return F.conv2d(x_f, direction, None, self.stride, self.padding, self.dilation, self.groups) * scale
            fun_out = (
                F.conv2d(x_f, direction.detach(), None, self.stride, self.padding, self.dilation, self.groups) * scale
            )
            dir_out = (
                F.conv2d(x_f.detach(), direction, None, self.stride, self.padding, self.dilation, self.groups)
                * scale.detach()
            )
            return fun_out, dir_out

    @torch.no_grad()
    def normalize_weight(self) -> None:
        self.weight.copy_(_normalize_san_weight(self.weight))


def _san_output(head: nn.Module, x: torch.Tensor, san_training: bool, flatten: bool = True):
    out = head.post(x, san_training=san_training)
    if flatten:
        if san_training:
            return (torch.flatten(out[0], 1, -1), torch.flatten(out[1], 1, -1))
        return torch.flatten(out, 1, -1)
    return out


class SANPeriodDisc(nn.Module):
    """Multi-Period Discriminator with SAN projection head and FP32 waveform input."""

    def __init__(self, period: int, max_channels: int = 256):
        super().__init__()
        self.period = int(period)
        chs = [1, 32, min(128, max_channels), min(512, max_channels), max_channels, max_channels]
        strides = [3, 3, 3, 3, 1]
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), (strides[i], 1), padding=(2, 0)))
                for i in range(len(strides))
            ]
        )
        self.post = SANConv2d(chs[-1], 1, (3, 1), padding=(1, 0))

    def forward(self, x: torch.Tensor, san_training: bool = False):
        B, C, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - (T % self.period)), mode="reflect")
        x = x.view(B, C, -1, self.period)
        fmap = []
        for idx, conv in enumerate(self.convs):
            if idx == 0:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    x = F.leaky_relu(conv(x.float()), 0.1)
            else:
                x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        return _san_output(self, x, san_training, flatten=True), fmap


class SANCompressedSTFTDisc(nn.Module):
    """Power-compressed STFT magnitude or HF phase-relation discriminator with SAN head.

    When ``phase=False``, applies ``(mag / (0.5 * win) + floor) ** compression`` (default 0.3)
    so quiet breath air and high harmonics receive strong gradients.
    When ``phase=True``, evaluates normalized magnitude + temporal phase-advance + frequency
    bin-step phasors above ``min_bin`` so HF harmonic/breath phase alignment is judged directly.
    """

    KERNEL_SIZES = ((7, 5), (5, 3), (5, 3), (3, 3), (3, 3), (3, 3))
    STRIDES = ((2, 2), (2, 1), (2, 2), (2, 1), (2, 2), (1, 1))
    PHASE_FLOOR = 1e-3

    def __init__(
        self,
        n_fft: int,
        hop: int,
        win: int,
        channels: int = 32,
        first_channels: int = 16,
        compression: float = 0.3,
        floor: float = 1e-3,
        phase: bool = False,
        min_bin: int = 0,
    ):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.win = int(win)
        self.compression = float(compression)
        self.floor = float(floor)
        self.phase = bool(phase)
        self.min_bin = int(min_bin)
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        in_ch = 5 if self.phase else 1
        self.input_conv = weight_norm(nn.Conv2d(in_ch, first_channels, 1))
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        first_channels if idx == 0 else channels,
                        channels,
                        k,
                        stride=s,
                        padding=(k[0] // 2, k[1] // 2),
                    )
                )
                for idx, (k, s) in enumerate(zip(self.KERNEL_SIZES, self.STRIDES))
            ]
        )
        self.post = SANConv2d(channels, 1, 1)

    def _phase_relations(self, spec: torch.Tensor) -> torch.Tensor:
        spec_sq = spec.real.square() + spec.imag.square()
        rms = (spec_sq.mean(dim=(1, 2), keepdim=True) + 1e-12).sqrt()
        spec = spec / (rms + 1e-8)
        spec_mag = (spec.real.square() + spec.imag.square() + 1e-12).sqrt()
        mag = (spec_mag + self.PHASE_FLOOR) ** self.compression - self.PHASE_FLOOR ** self.compression
        bins = torch.arange(self.min_bin, self.min_bin + spec.shape[1], device=spec.device, dtype=torch.float32)
        adv_ang = -2.0 * math.pi * bins * float(self.hop) / float(self.n_fft)
        own = torch.polar(torch.ones_like(adv_ang), adv_ang)
        advance = spec[..., 1:] * spec[..., :-1].conj() * own.view(1, -1, 1)
        step = spec[:, 1:] * spec[:, :-1].conj()
        floor_sq = self.PHASE_FLOOR ** 2
        adv_mag = (advance.real.square() + advance.imag.square() + 1e-12).sqrt()
        step_mag = (step.real.square() + step.imag.square() + 1e-12).sqrt()
        advance = advance / (adv_mag + floor_sq) * mag[..., 1:]
        step = step / (step_mag + floor_sq) * mag[:, 1:]
        return torch.cat(
            (
                mag.unsqueeze(1),
                F.pad(torch.view_as_real(advance).permute(0, 3, 1, 2), (1, 0)),
                F.pad(torch.view_as_real(step).permute(0, 3, 1, 2), (0, 0, 1, 0)),
            ),
            dim=1,
        )

    def forward(self, x: torch.Tensor, san_training: bool = False):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec = torch.stft(
                x.squeeze(1).float(),
                self.n_fft,
                self.hop,
                self.win,
                self.window,
                center=True,
                return_complex=True,
            )[:, self.min_bin :]
            if self.phase:
                h = self._phase_relations(spec)
            else:
                mag = (spec.real.square() + spec.imag.square() + 1e-12).sqrt().unsqueeze(1) / (0.5 * float(self.win))
                h = (mag + self.floor) ** self.compression
            h = F.leaky_relu(self.input_conv(h.float()), 0.1)
        fmap = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        return _san_output(self, h, san_training, flatten=True), fmap


class SANEnvelopeDisc(nn.Module):
    """High-band Hilbert analytic-envelope discriminator with SAN projection head.

    Judges within-glottal-cycle and inter-cycle high-frequency amplitude dynamics (3-24 kHz)
    so breath air, rasp, and crisp transient modulation match natural human recordings.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        band_edges_hz: Tuple[float, ...] = (3000.0, 6000.0, 12000.0, 24000.0),
        downsample: int = 4,
        ramp_hz: float = 500.0,
    ):
        super().__init__()
        self.sample_rate = float(sample_rate)
        nyq = self.sample_rate / 2.0
        edges = sorted({min(float(hz), nyq) for hz in band_edges_hz if float(hz) < nyq} | {nyq})
        if len(edges) < 2:
            edges = [nyq * 0.25, nyq]
        self.band_edges = edges
        self.downsample = int(downsample)
        self.ramp_hz = float(ramp_hz)

        in_ch = len(self.band_edges) - 1
        channels = (32, 64, 128, 128, 128)
        strides = (2, 2, 2, 2, 1)
        self.convs = nn.ModuleList()
        for out_ch, st in zip(channels, strides):
            self.convs.append(weight_norm(nn.Conv2d(in_ch, out_ch, (9, 1), (st, 1), (4, 0))))
            in_ch = out_ch
        self.post = SANConv2d(in_ch, 1, (3, 1), padding=(1, 0))

    def _masks(self, freqs: torch.Tensor) -> torch.Tensor:
        nyq = self.sample_rate / 2.0
        masks = []
        for lo, hi in zip(self.band_edges[:-1], self.band_edges[1:]):
            m = ((freqs - lo) / self.ramp_hz + 0.5).clamp(0.0, 1.0)
            if hi < nyq:
                m = m * ((hi - freqs) / self.ramp_hz + 0.5).clamp(0.0, 1.0)
            masks.append(m)
        return torch.stack(masks)

    def forward(self, x: torch.Tensor, san_training: bool = False):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.squeeze(1).float()
            samples = x_f.shape[-1]
            freqs = torch.fft.rfftfreq(samples, 1.0 / self.sample_rate, device=x_f.device)
            spec = torch.fft.rfft(x_f).unsqueeze(1) * (2.0 * self._masks(freqs))
            analytic = torch.fft.ifft(spec, n=samples)
            env = (analytic.real.square() + analytic.imag.square() + 1e-12).sqrt()
            env = F.avg_pool1d(env, self.downsample)
            log_env = torch.log(env + 1e-3 * env.mean(dim=-1, keepdim=True) + 1e-8)
            h = F.leaky_relu(self.convs[0]((log_env - log_env.mean(dim=-1, keepdim=True)).unsqueeze(-1)), 0.1)
        fmap = [h]
        for conv in self.convs[1:]:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        return _san_output(self, h, san_training, flatten=True), fmap


class MultiDomainSANDiscriminator(nn.Module):
    """HSVC-v4 Multi-Domain SAN discriminator: MPD + Compressed MRD + Phase + Hilbert Envelope.

    Combines 12 SAN-headed branches (5 MPD + 3 Compressed MRD + 3 Phase + 1 Subband Envelope)
    so waveform periodicity, quiet breath air, formant/upper-harmonic phase coherence, and
    glottal-cycle envelope modulation are supervised end-to-end.
    """

    supports_san: bool = True

    def __init__(self, sample_rate: int = 48000):
        super().__init__()
        sr = int(sample_rate)
        scale = float(sr) / 48000.0

        def _even(n: float) -> int:
            return max(64, int(round(n / 2.0)) * 2)

        mrd_sizes = [
            (_even(576 * scale), _even(144 * scale), _even(576 * scale)),
            (_even(1152 * scale), _even(288 * scale), _even(1152 * scale)),
            (_even(2304 * scale), _even(576 * scale), _even(2304 * scale)),
        ]
        phase_sizes = [
            (_even(256 * scale), _even(64 * scale), _even(256 * scale)),
            (_even(512 * scale), _even(128 * scale), _even(512 * scale)),
            (_even(1024 * scale), _even(256 * scale), _even(1024 * scale)),
        ]
        # Supervise formant and upper-harmonic phase relations from 500 Hz to Nyquist
        phase_min_hz = min(500.0, sr * 0.15)

        discs = [SANPeriodDisc(p, max_channels=256) for p in (2, 3, 5, 7, 11)]
        discs += [
            SANCompressedSTFTDisc(n_fft, hop, win, channels=32, first_channels=16, compression=0.3, floor=1e-3, phase=False)
            for n_fft, hop, win in mrd_sizes
        ]
        discs += [
            SANCompressedSTFTDisc(
                n_fft,
                hop,
                win,
                channels=32,
                first_channels=16,
                compression=0.3,
                floor=1e-3,
                phase=True,
                min_bin=max(1, int(math.ceil(phase_min_hz * n_fft / float(sr)))),
            )
            for n_fft, hop, win in phase_sizes
        ]
        discs.append(
            SANEnvelopeDisc(sample_rate=sr, band_edges_hz=(3000.0, 6000.0, 12000.0, 24000.0), downsample=4)
        )
        self.discs = nn.ModuleList(discs)

    @torch.no_grad()
    def normalize_san_weights(self) -> None:
        """Re-project all SANConv2d direction kernels onto the unit sphere after each D step."""
        for m in self.modules():
            if isinstance(m, SANConv2d):
                m.normalize_weight()

    def forward_single(
        self, x: torch.Tensor, san_training: bool = False, return_fmaps: bool = True
    ):
        """Run all 12 SAN heads on a single batch (avoids autograd graph on real audio during G steps)."""
        outs, fmaps_all = [], []
        for d in self.discs:
            out, fmaps = d(x, san_training=san_training)
            outs.append(out)
            if return_fmaps:
                fmaps_all.append(fmaps)
        return outs, fmaps_all

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor, san_training: bool = False):
        """Discriminate real ``y`` against generated ``y_hat`` in a single batched pass per head.

        Returns ``(y_rs, y_gs, f_rs, f_gs)`` matching ``DualDomainDiscriminator``'s contract.
        When ``san_training=True``, each element of ``y_rs``/``y_gs`` is a ``(fun, dir)`` tuple.
        """
        B = y.shape[0]
        joint = torch.cat((y, y_hat), dim=0)
        y_rs, y_gs, f_rs, f_gs = [], [], [], []
        for d in self.discs:
            out, fmaps = d(joint, san_training=san_training)
            if san_training:
                y_rs.append((out[0][:B], out[1][:B]))
                y_gs.append((out[0][B:], out[1][B:]))
            else:
                y_rs.append(out[:B])
                y_gs.append(out[B:])
            f_rs.append([f[:B] for f in fmaps])
            f_gs.append([f[B:] for f in fmaps])
        return y_rs, y_gs, f_rs, f_gs
