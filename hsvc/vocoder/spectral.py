"""Spectral basis, bounded-lookahead ConvNeXt-FiLM, FreqCoord 2D blocks, and Neural Timbre Bank for HSVC."""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvc.audio import mel_frequencies


def stabilize_harmonic_log_envelope(
    h_log_erb: torch.Tensor,
    f0_100hz: torch.Tensor,
    erb_hz: torch.Tensor,
    med_k: int = 7,
    margin: float = 0.85,
) -> torch.Tensor:
    """Suppress isolated high-frequency harmonic filter spikes at voicing boundaries and mid-vowel.

    Neural harmonic filter heads are unsupervised on unvoiced frames and can emit isolated
    1..3 frame (+20..50 dB) high-frequency log-gain spikes that leak through the 20 ms STFT
    window as sharp clicks. This routine caps non-interior boundary/unvoiced frames to the
    nearby interior voiced ceiling, soft-limits isolated >1.6 kHz upward outliers relative
    to a short temporal median, and damps residual gain on pure unvoiced frames.
    """
    B, C, E, T_stft = h_log_erb.shape
    if T_stft < med_k:
        return h_log_erb

    voiced_100 = (f0_100hz > 1.0).float()
    v_pad = F.pad(voiced_100.unsqueeze(1), (2, 2), mode="replicate")
    interior_100 = (F.avg_pool1d(v_pad, kernel_size=5, stride=1) > (1.0 - 1e-4)).squeeze(1)
    interior_stft = F.interpolate(interior_100.float().unsqueeze(1), size=T_stft, mode="nearest") > 0.5

    # Local interior voiced ceiling over +/-30 ms (radius=6 at 200 Hz, streaming-safe).
    r = 6
    masked = torch.where(interior_stft.unsqueeze(1), h_log_erb, torch.full_like(h_log_erb, -12.0))
    flat = masked.reshape(B * C * E, 1, T_stft)
    local_ceil = F.max_pool1d(F.pad(flat, (r, r), mode="replicate"), kernel_size=2 * r + 1, stride=1).view(
        B, C, E, T_stft
    )
    has_int = (
        F.max_pool1d(F.pad(interior_stft.float(), (r, r), mode="replicate"), kernel_size=2 * r + 1, stride=1) > 0.5
    )

    hf_w = ((erb_hz.to(device=h_log_erb.device, dtype=h_log_erb.dtype) - 1600.0) / 1400.0).clamp(0.0, 1.0)
    hf_w = hf_w.view(1, 1, E, 1)
    # Strictly cap >1.6 kHz boundary frames (+0.25 above nearby interior voiced ceiling) while
    # keeping low-frequency onset/offset vocal energy intact (+1.5 margin below 1.6 kHz).
    fallback_cap = torch.where(hf_w > 0.5, torch.full_like(h_log_erb, -2.5), h_log_erb)
    boundary_cap = torch.where(has_int.unsqueeze(1), local_ceil + 0.25 + 1.5 * (1.0 - hf_w), fallback_cap)
    h_stab = torch.where(interior_stft.unsqueeze(1), h_log_erb, torch.minimum(h_log_erb, boundary_cap))

    # Soft-cap isolated 1..3 frame upward >1.6 kHz spikes above a 35 ms (7-frame) temporal median.
    half = med_k // 2
    pad_t = F.pad(h_stab, (half, half, 0, 0), mode="replicate")
    med = pad_t.unfold(-1, med_k, 1).median(dim=-1).values
    excess = (h_stab - (med + margin)).clamp_min(0.0)
    capped_excess = 0.3 * torch.tanh(excess / 0.3)
    h_stab = h_stab - hf_w * (excess - capped_excess)

    # Gently damp residual high-frequency harmonic filter gain on pure unvoiced frames so
    # 20 ms STFT overlap stays click-free without notching low-band syllable onsets/offsets.
    v_stft = F.interpolate(voiced_100.unsqueeze(1), size=T_stft, mode="linear", align_corners=False)
    unv_damp = (v_stft / 0.25).clamp(0.15, 1.0).log().unsqueeze(1)
    return h_stab + hf_w * unv_damp


def synthesis_artifact_gains(
    f0: torch.Tensor,
    confidence: torch.Tensor,
    frequency: torch.Tensor,
    frames: int,
    nyquist: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return separate harmonic-transition and aperiodic gains on the synthesis grid."""
    def on_grid(curve):
        return F.interpolate(
            curve.unsqueeze(1).float(), size=frames, mode="linear", align_corners=False
        )

    # Weak voicing boundaries can create a high-frequency impulse. Taper around
    # onsets and offsets while leaving the low harmonics intact.
    voiced = f0 > 1
    previous = F.pad(voiced[:, :-1], (1, 0), value=True)
    following = F.pad(voiced[:, 1:], (0, 1), value=True)
    weak_boundary = voiced & ~(previous & following) & (confidence < 0.2)
    boundary = F.max_pool1d(weak_boundary.unsqueeze(1).float(), 5, stride=1, padding=2)
    boundary = F.interpolate(boundary, size=frames, mode="linear", align_corners=False)
    harmonic_gain = 1 - 0.95 * boundary * ((frequency - 5000) / 4000).clamp(0, 1)

    # The noise branch can synthesize subharmonic buzz below F0 across both high
    # and mid/low vocal registers. Preserve its midband gain on unvoiced frames.
    pitch = on_grid(f0)
    vuv = on_grid(confidence).clamp(0, 1)
    below_pitch = ((0.95 - frequency / pitch.clamp_min(1)) / 0.23).clamp(0, 1)
    high_pitch = ((pitch - 250) / 80).clamp(0, 1)
    below_pitch_low = ((0.80 - frequency / pitch.clamp_min(1)) / 0.18).clamp(0, 1)
    mid_pitch = ((pitch - 90) / 50).clamp(0, 1)
    sub_f0_att = torch.maximum(below_pitch * high_pitch * vuv, 0.85 * below_pitch_low * mid_pitch * vuv)
    voiced_mix = ((pitch - 200) / 140).clamp(0, 1) * (vuv / 0.65).clamp(0, 1)
    # Taper the voiced attenuation from 1.8 to 4.4 kHz.
    voiced_band = ((4400 - frequency) / 2600).clamp(0, 1)
    rumble_taper = ((frequency - 55) / 45).clamp(0, 1)
    unvoiced = (1 - vuv / 0.45).clamp(0, 1)
    unvoiced_low_band = ((340 - frequency) / 180).clamp(0, 1)
    nyquist_taper = ((0.99 - frequency / nyquist) / 0.065).clamp(0, 1)
    noise_gain = (
        rumble_taper * nyquist_taper
        * (1 - 0.9 * voiced_mix * voiced_band)
        * (1 - sub_f0_att)
        * (1 - 0.8 * unvoiced * unvoiced_low_band)
    )
    return harmonic_gain, noise_gain


def taper_excess_upper_noise(
    noise: torch.Tensor, confidence: torch.Tensor, frequency: torch.Tensor
) -> torch.Tensor:
    """Limit extreme upper-band (>12 kHz) aperiodic overshoot while preserving natural 6-12 kHz sibilance."""
    upper = ((frequency - 12000) / 1800).clamp(0, 1)
    mid = ((frequency - 4500) / 1000).clamp(0, 1) * (1 - upper)
    power = noise.abs().square()

    def band_power(weight):
        frame_power = (power * weight).sum(dim=1, keepdim=True)
        return F.avg_pool1d(F.pad(frame_power, (1, 1), mode="replicate"), 3, stride=1)

    budget = 0.90 * band_power(mid)
    excess_db = 10 * torch.log10((band_power(upper) + 1e-8) / (budget + 1e-8))
    # Preserve natural studio sibilants (where 10-16 kHz often equals 4.5-10 kHz)
    # and gently tame only genuine ultrasonic (>12 kHz) hiss spikes.
    excess = (excess_db - 0.75).clamp_min(0)
    knee = excess.clamp_max(2.0)
    reduction_db = knee.square() / 4.0 + (excess - knee)
    amplitude = torch.exp(-math.log(10.0) / 20.0 * reduction_db).clamp_min(math.sqrt(0.10))
    vuv = F.interpolate(
        confidence.unsqueeze(1).float(), size=noise.shape[-1], mode="linear", align_corners=False
    )
    unvoiced = (1 - vuv / 0.65).clamp(0, 1)
    return noise * (1 - (1 - amplitude) * upper * unvoiced)


def build_erb_interpolation_matrix(
    n_bands: int = 256, n_fft: int = 2048, win_length: int = 960, sr: int = 48000
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build a Mel/ERB-warped vocal-tract filter interpolation matrix and its minimum-phase basis.

    Maps compact perceptual band predictions (``n_bands``) smoothly onto linear FFT bins
    (``n_fft // 2 + 1``) while deriving the exact minimum-phase Hilbert cepstral response
    for every band so harmonic filtering preserves crisp glottal impulse alignment.

    Args:
        n_bands (int): Number of perceptual frequency bands (default: 256).
        n_fft (int): Synthesis STFT FFT size (default: 2048).
        win_length (int): Synthesis STFT Hann window length in samples (default: 960).
        sr (int): Sampling rate in Hz (default: 48000).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - W_erb: Partition-of-unity interpolation basis, shape [n_bands, n_fft // 2 + 1].
            - W_minphase: Minimum-phase imaginary cepstral basis, shape [n_bands, n_fft // 2 + 1].
    """
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    centers = mel_frequencies(n_mels=n_bands, fmin=0.0, fmax=sr / 2.0).astype(np.float64)
    centers[0] = 0.0
    centers[-1] = sr / 2.0

    # Triangular partition-of-unity basis across Mel-spaced band centers
    W = np.zeros((n_bands, n_bins), dtype=np.float64)
    for b in range(n_bands):
        c = centers[b]
        left = centers[b - 1] if b > 0 else -1.0
        right = centers[b + 1] if b < n_bands - 1 else sr / 2.0 + 1.0
        if b > 0:
            m_l = (freqs >= left) & (freqs <= c)
            W[b, m_l] = (freqs[m_l] - left) / max(c - left, 1e-8)
        if b < n_bands - 1:
            m_r = (freqs >= c) & (freqs <= right)
            W[b, m_r] = (right - freqs[m_r]) / max(right - c, 1e-8)
    W = W / np.maximum(W.sum(axis=0, keepdims=True), 1e-8)

    # Liftered real-cepstrum Hilbert transform for minimum-phase spectral response
    W_t = torch.from_numpy(W.astype(np.float32))
    cep = torch.fft.irfft(W_t, n=n_fft, dim=-1)
    fold = torch.zeros(n_fft, dtype=torch.float32)
    fold[0] = 1.0
    fold[1 : n_fft // 2] = 2.0
    fold[n_fft // 2] = 1.0
    quef = torch.arange(n_fft, dtype=torch.float32)
    lifter = torch.where(
        quef < win_length // 2,
        0.5 * (1.0 + torch.cos(math.pi * quef / (win_length // 2))),
        torch.zeros_like(quef),
    )
    lifter[0] = 1.0
    min_spec = torch.fft.rfft(cep * fold * lifter, n=n_fft, dim=-1)
    return W_t, min_spec.imag.contiguous()


def soft_headroom_limit(x: torch.Tensor, knee: float = 0.85, ceiling: float = 0.995) -> torch.Tensor:
    """Exact identity for ``|x| <= knee`` with C1-smooth tanh soft-clipping in ``(knee, ceiling)``.

    Replaces global ``torch.tanh(x)`` in HSVC-v4 so normal vocal transients in ``[-0.85, 0.85]``
    suffer zero crest-factor compression while preventing digital clipping above ``+-0.995``.
    """
    headroom = max(ceiling - knee, 1e-4)
    ax = x.abs()
    excess = (ax - knee).clamp_min(0.0)
    limited = knee + headroom * torch.tanh(excess / headroom)
    return torch.where(ax <= knee, x, torch.sign(x) * limited)


class StreamingConvNeXtFiLMBlock(nn.Module):
    """
    1D ConvNeXt-GLU residual block with Speaker AdaLN/FiLM and bounded right lookahead.

    All excess padding is placed on the left (causal past) so real-time streaming latency
    remains strictly bounded by ``lookahead`` frames.

    Args:
        dim (int): Feature channel dimension.
        spk_dim (int): Speaker conditioning embedding dimension.
        kernel_size (int): Depthwise temporal convolution kernel size.
        dilation (int): Depthwise convolution dilation factor.
        lookahead (int): Maximum future frames visible to this block (0 = strictly causal).
        expansion (int): Pointwise GLU hidden channel expansion factor.
    """

    def __init__(
        self,
        dim: int,
        spk_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        lookahead: int = 0,
        expansion: int = 2,
    ):
        super().__init__()
        total_pad = (kernel_size - 1) * dilation
        self.pad_right = min(lookahead, total_pad)
        self.pad_left = total_pad - self.pad_right
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.film = nn.Linear(spk_dim, dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.pw1 = nn.Linear(dim, dim * expansion * 2)
        self.pw2 = nn.Linear(dim * expansion, dim)
        self.gamma = nn.Parameter(torch.full((1, dim, 1), 0.1))

    def forward(self, x: torch.Tensor, spk: torch.Tensor) -> torch.Tensor:
        """
        Apply bounded-lookahead ConvNeXt-FiLM transformation.

        Args:
            x (torch.Tensor): Input sequence, shape [B, C, T].
            spk (torch.Tensor): Global speaker embedding, shape [B, spk_dim].

        Returns:
            torch.Tensor: Residual output sequence, shape [B, C, T].
        """
        x_pad = F.pad(x, (self.pad_left, self.pad_right))
        h = self.dwconv(x_pad).transpose(1, 2)
        h = self.norm(h)
        scale, shift = self.film(spk).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + scale) + shift
        a, b = self.pw1(h).chunk(2, dim=-1)
        h = self.pw2(F.silu(a) * b).transpose(1, 2)
        return x + self.gamma * h


class CausalFreqGroupNorm(nn.Module):
    """Per-frame GroupNorm over ``(C // num_groups, F)`` with zero cross-time statistics.

    Matches the parameter count and state-dict keys (``weight``, ``bias``) of
    ``nn.GroupNorm(num_groups, num_channels)`` while eliminating full-window future
    leakage in 2D spectral blocks so offline and low-latency streaming share identical
    normalization statistics.
    """

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, F_bins, T = x.shape
        y = x.permute(0, 3, 1, 2).reshape(B * T, C, F_bins)
        y = F.group_norm(y, self.num_groups, self.weight, self.bias, self.eps)
        return y.view(B, T, C, F_bins).permute(0, 2, 3, 1)


class FreqCoordSpectralBlock(nn.Module):
    """
    2D Frequency-Time ConvNeXt-GLU block with Speaker FiLM conditioning.

    Uses symmetric padding along the frequency axis (full formant context) and bounded
    right-side lookahead along the time axis for streaming compatibility.

    Args:
        channels (int): Number of 2D feature map channels.
        spk_dim (int): Speaker conditioning embedding dimension.
        k_freq (int): Convolution kernel size along frequency axis.
        k_time (int): Convolution kernel size along time axis.
        lookahead (int): Future frame lookahead along time axis (0 = strictly causal).
        causal_norm (bool): If True, use per-frame ``CausalFreqGroupNorm`` instead of
            full-window ``nn.GroupNorm`` to eliminate cross-time future leakage.
    """

    def __init__(
        self,
        channels: int,
        spk_dim: int,
        k_freq: int = 7,
        k_time: int = 3,
        lookahead: int = 0,
        causal_norm: bool = False,
    ):
        super().__init__()
        self.pad_f = k_freq // 2
        self.pad_t_right = min(lookahead, k_time - 1)
        self.pad_t_left = (k_time - 1) - self.pad_t_right
        self.dw = nn.Conv2d(channels, channels, (k_freq, k_time), groups=channels)
        self.norm = CausalFreqGroupNorm(8, channels) if causal_norm else nn.GroupNorm(8, channels)
        self.film = nn.Linear(spk_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor, spk: torch.Tensor) -> torch.Tensor:
        """
        Refine a 2D time-frequency spectral feature map conditioned on speaker identity.

        Args:
            x (torch.Tensor): Spectral feature map, shape [B, C, F, T].
            spk (torch.Tensor): Global speaker embedding, shape [B, spk_dim].

        Returns:
            torch.Tensor: Refined spectral feature map, shape [B, C, F, T].
        """
        h = F.pad(x, (self.pad_t_left, self.pad_t_right, self.pad_f, self.pad_f))
        h = self.norm(self.dw(h))
        scale, shift = self.film(spk).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = h * (1.0 + scale) + shift
        a, b = self.pw1(h).chunk(2, dim=1)
        h = self.pw2(F.silu(a) * b)
        return x + self.gamma * h


class NeuralTimbreBank(nn.Module):
    """
    Differentiable per-speaker memory bank of phoneme- and register-aware timbre prototypes.

    Instead of relying on a single static speaker vector, each speaker stores ``num_protos``
    learnable timbre values queried frame-by-frame via multi-head attention from the fused
    content + pitch/dynamics representation. This allows different vowels, consonants, and
    vocal registers (chest/head/falsetto) to retrieve distinct speaker timbre nuances.

    Args:
        num_speakers (int): Capacity of the speaker embedding table.
        query_dim (int): Dimension of the frame-level query feature.
        spk_dim (int): Global speaker and prototype embedding dimension.
        num_protos (int): Number of timbre prototypes stored per speaker.
        n_heads (int): Number of cross-attention heads over prototypes.
    """

    def __init__(
        self,
        num_speakers: int,
        query_dim: int,
        spk_dim: int = 256,
        num_protos: int = 16,
        n_heads: int = 4,
    ):
        super().__init__()
        self.num_protos = num_protos
        self.spk_dim = spk_dim
        self.n_heads = n_heads
        self.head_dim = spk_dim // n_heads

        self.global_emb = nn.Embedding(num_speakers, spk_dim)
        nn.init.normal_(self.global_emb.weight, std=0.05)

        self.proto_keys = nn.Parameter(torch.randn(num_protos, spk_dim) * 0.05)
        self.proto_values = nn.Embedding(num_speakers, num_protos * spk_dim)
        nn.init.normal_(self.proto_values.weight, std=0.03)

        self.q_proj = nn.Linear(query_dim, spk_dim)
        self.out_proj = nn.Linear(spk_dim, query_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        query_feat: torch.Tensor,
        sid: torch.Tensor,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve global speaker embedding and frame-aligned local timbre features.

        Args:
            query_feat (torch.Tensor): Content + prosody query sequence, shape [B, T, query_dim].
            sid (torch.Tensor): Target speaker IDs, shape [B].
            ref_timbre (Optional[Tuple[torch.Tensor, torch.Tensor]]): Optional one-shot override
                ``(global_emb [B, spk_dim], proto_values [B, num_protos, spk_dim])`` from
                ``HSVCReferenceEncoder``. When None, looks up ``sid`` in the learned tables.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - g_spk: Global speaker embedding [B, spk_dim].
                - local_timbre: Frame-level prototype timbre residual [B, T, query_dim].
        """
        B, T, _ = query_feat.shape
        if ref_timbre is not None:
            g_spk, p_vals = ref_timbre
            g_spk = g_spk.to(dtype=query_feat.dtype, device=query_feat.device)
            p_vals = p_vals.to(dtype=query_feat.dtype, device=query_feat.device)
            if g_spk.shape[0] == 1 and B > 1:
                g_spk = g_spk.expand(B, -1)
            if p_vals.shape[0] == 1 and B > 1:
                p_vals = p_vals.expand(B, -1, -1)
            v = p_vals.reshape(B, self.num_protos, self.n_heads, self.head_dim).transpose(1, 2)
        else:
            g_spk = self.global_emb(sid)
            v = self.proto_values(sid).view(B, self.num_protos, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_proj(query_feat).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.proto_keys.view(1, self.num_protos, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.spk_dim)
        return g_spk, self.out_proj(out)
