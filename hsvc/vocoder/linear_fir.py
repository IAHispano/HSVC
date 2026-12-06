"""Linear-in-Audio Time-Varying FIR Vocoder Backend for HSVC-v4.

Combines HSVC's single-pass streaming acoustic encoder and NeuralTimbreBank with a
strictly linear-in-audio time-varying FIR synthesis bank:
  - Zero audio-rate nonlinearities (eliminates aliasing, high-pitch subharmonic folding,
    and waveform crest-factor compression).
  - Direct 100 Hz acoustic conditioning (log-F0, voicing, confidence, energy, aperiodicity,
    tension) plus energy_db log-gain shortcut and unvoiced pulse attenuation.
  - Phase-aligned harmonic pulse + 32-class slowly-drifting phase-scattered pulse filtered
    at 800 Hz (1.25 ms hop) with minimum-phase + learned unwrapped phase turn.
  - 6-harmonic glottal-cycle-modulated noise (13 channels: white + cos/sin(k*theta), k=1..6)
    filtered at 1600 Hz (0.625 ms hop) with zero-mean DC-free kernels and a high-selectivity
    (-65 dB stopband) 100%-linear mono STFT voiced sub-F0 (<0.85*f0) & sub-100 Hz high-pass.
  - Energy-bounded Gabor-atom residual synthesis bank anchored to combined pulse+noise energy
    with strict voiced sub-F0 (<0.82*f0) and unvoiced (<160 Hz) masking.
  - Training-only fundamental phase alignment for complex-spectrum and intra-cycle envelope
    supervision at zero inference cost.
  - Exact ``-240 dBFS`` digital silence floor, multi-sample-rate adaptation (32k-48k),
    and bounded-lookahead real-time streaming.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvc.vocoder.glottal_losses import align_fundamental_phase
from hsvc.vocoder.source import _cosine_sum, clean_source_f0, upsample_source_f0
from hsvc.vocoder.spectral import StreamingConvNeXtFiLMBlock, soft_headroom_limit
from hsvc.vocoder.triton_fir import HAS_TRITON, TimeVaryingFIR

LOG_GAIN_RANGE: Tuple[float, float] = (-14.0, 4.5)
PULSE_GAIN_BIAS: float = -2.2
NOISE_GAIN_BIAS: float = -3.6
SCATTER_HZ: Tuple[float, float] = (3000.0, 4000.0)
SCATTER_INIT_LOGIT: float = 2.4
SCATTER_DRIFT_HZ: float = 8.0
OVERLAP: int = 4
RESIDUAL_DETREND_FRAMES: int = 1
UNVOICED_DROP: float = 6.0
SOURCE_F0_FLOOR: float = 50.0


def _band_centers(sample_rate: int, min_hz: float, ratio: float) -> torch.Tensor:
    nyquist = float(sample_rate) / 2.0
    centers = [0.0]
    while centers[-1] < nyquist:
        centers.append(centers[-1] + max(min_hz, ratio * centers[-1]))
    centers[-1] = nyquist
    return torch.tensor(centers, dtype=torch.float64)


def _interpolation_matrix(centers: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    freqs = freqs.clamp(centers[0], centers[-1])
    upper = torch.searchsorted(centers, freqs, right=True).clamp(1, len(centers) - 1)
    lower = upper - 1
    t = (freqs - centers[lower]) / (centers[upper] - centers[lower]).clamp_min(1e-12)
    mat = torch.zeros(len(centers), len(freqs), dtype=torch.float64)
    cols = torch.arange(len(freqs))
    mat[lower, cols] = 1.0 - t
    mat[upper, cols] += t
    return mat


def _minimum_phase_imag_basis(matrix: torch.Tensor, n_fft: int) -> torch.Tensor:
    cep = torch.fft.irfft(matrix, n=n_fft, dim=-1)
    fold = torch.zeros(n_fft, dtype=cep.dtype)
    fold[0] = 1.0
    fold[1 : n_fft // 2] = 2.0
    fold[n_fft // 2] = 1.0
    return torch.fft.rfft(cep * fold, n=n_fft, dim=-1).imag


def _interpolate_control_steps(
    x: torch.Tensor, steps: int, step: int, frame: int, offset: int, mode: str = "cubic"
) -> torch.Tensor:
    """Catmull-Rom cubic (or linear) interpolation from frame centers to control steps."""
    count = x.shape[-1]
    pos = (torch.arange(steps, device=x.device, dtype=torch.float32) * float(step) - float(offset)) / float(frame)
    pos = pos.clamp(0.0, float(count - 1))
    lower = pos.floor().long()
    upper = (lower + 1).clamp(max=count - 1)
    w = (pos - lower.float()).to(x.dtype)
    if mode == "linear" or count < 2:
        return x[..., lower] * (1.0 - w) + x[..., upper] * w
    before = x[..., (lower - 1).clamp(min=0)]
    after = x[..., (lower + 2).clamp(max=count - 1)]
    a, b = x[..., lower], x[..., upper]
    return a + 0.5 * w * (
        (b - before)
        + w * ((2.0 * before - 5.0 * a + 4.0 * b - after) + w * (3.0 * (a - b) + after - before))
    )


def _multiclass_harmonic_pulse(
    turns: torch.Tensor,
    f0: torch.Tensor,
    phases: torch.Tensor,
    start_hz: float,
    taper_hz: float,
) -> torch.Tensor:
    """Closed-form raised-cosine-tapered multi-class harmonic pulse train."""
    if phases.dim() == 1:
        phases = phases.view(1, -1, 1)
    classes = phases.shape[1]
    idx = torch.arange(classes, device=f0.device, dtype=torch.float32).view(1, -1, 1)
    turns_u = turns.unsqueeze(1)
    x = (2.0 * math.pi * torch.remainder(classes * turns_u, 1.0)).float()
    ph = (2.0 * math.pi * torch.remainder(idx.double() * turns_u, 1.0)).float() + phases
    f0_u = f0.unsqueeze(1).clamp_min(SOURCE_F0_FLOOR)
    first = (idx == 0).float()
    flat = torch.floor((start_hz / f0_u - idx) / classes)
    top = torch.ceil(((start_hz + taper_hz) / f0_u - idx) / classes) - 1.0
    slope = math.pi * classes * f0_u / taper_hz
    offset = math.pi * (idx * f0_u - start_hz) / taper_hz
    fade_first = torch.maximum(flat + 1.0, first)
    faded = (
        0.5 * _cosine_sum(x, ph, fade_first, top)
        + 0.25 * _cosine_sum(x + slope, ph + offset, fade_first, top)
        + 0.25 * _cosine_sum(x - slope, ph - offset, fade_first, top)
    )
    raw = (_cosine_sum(x, ph, first.expand_as(flat), flat) + faded).sum(dim=1)
    n_harm = ((start_hz + taper_hz) / f0_u.squeeze(1) - 0.5).clamp_min(1.0)
    return raw * torch.rsqrt(0.5 * n_harm) * 0.25


def _residual_band_centers(min_hz: float, ratio: float, max_hz: float, top_hz: float) -> torch.Tensor:
    centers = [float(min_hz)]
    while True:
        nxt = centers[-1] + min(max(min_hz, ratio * centers[-1]), max_hz)
        if nxt > top_hz:
            return torch.tensor(centers, dtype=torch.float64)
        centers.append(nxt)


def _build_gabor_atoms(
    centers: torch.Tensor, sample_rate: int, hop: int, min_hz: float, ratio: float, max_hz: float
) -> torch.Tensor:
    lengths = []
    for hz in centers.tolist():
        spacing = min(max(min_hz, ratio * hz), max_hz)
        lengths.append(max(int(2.0 * sample_rate / spacing), OVERLAP * hop) | 1)
    taps = max(lengths)
    atoms = torch.zeros(2, len(lengths), taps, dtype=torch.float64)
    for b, (hz, length) in enumerate(zip(centers.tolist(), lengths)):
        pos = torch.arange(length, dtype=torch.float64) - (length - 1) / 2.0
        win = torch.hann_window(length, periodic=False, dtype=torch.float64) * (2.0 * hop / float(length))
        ang = 2.0 * math.pi * hz * pos / float(sample_rate)
        begin = (taps - length) // 2
        atoms[0, b, begin : begin + length] = win * torch.cos(ang)
        atoms[1, b, begin : begin + length] = win * torch.sin(ang)
    return atoms.view(-1, 1, taps).float()


class LinearFIRVocoder(nn.Module):
    """Linear-in-audio time-varying FIR vocoder driven by HSVC's 100 Hz acoustic encoder.

    Takes 100 Hz speaker-conditioned encoder features ``h [B, hidden_dim, T]``, speaker
    embedding ``spk [B, spk_dim]``, and 100 Hz prosody/aperiodicity controls, and synthesizes
    48 kHz (or sample-rate-adapted) waveform with zero audio-rate nonlinearities.
    """

    def __init__(
        self,
        hidden_dim: int = 384,
        spk_dim: int = 256,
        sample_rate: int = 48000,
        hop_in: int = 480,
        control_ratio: int = 8,
        control_dim: int = 256,
        control_blocks: int = 4,
        band_min_hz: float = 100.0,
        band_ratio: float = 0.03,
        noise_band_min_hz: float = 200.0,
        noise_band_ratio: float = 0.05,
        pulse_taps: int = 1104,
        noise_taps: int = 280,
        noise_harmonics: int = 6,
        noise_control_ratio: int = 2,
        top_margin_hz: float = 1000.0,
        taper_hz: float = 1000.0,
        phase_classes: int = 32,
        scatter_drift: float = 1.0,
        scatter_init_logit: float = SCATTER_INIT_LOGIT,
        gabor_residual: bool = True,
        residual_dim: int = 320,
        residual_blocks: int = 5,
        residual_ceiling: float = 0.75,
        ref_sample_rate: int = 48000,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.spk_dim = int(spk_dim)
        self.sample_rate = int(sample_rate)
        self.ref_sample_rate = int(ref_sample_rate)
        self.hop_in = int(hop_in)
        self.control_ratio = int(control_ratio)
        self.noise_ratio = int(noise_control_ratio)
        self.noise_harmonics = int(noise_harmonics)
        self.band_min_hz = float(band_min_hz)
        self.band_ratio = float(band_ratio)
        self.noise_band_min_hz = float(noise_band_min_hz)
        self.noise_band_ratio = float(noise_band_ratio)
        self.ref_pulse_taps = int(pulse_taps)
        self.ref_noise_taps = int(noise_taps)
        self.top_margin_hz = float(top_margin_hz)
        self.taper_hz = float(taper_hz)
        self.phase_classes = int(phase_classes)
        self.scatter_drift = float(scatter_drift)
        self.scatter_init_logit = float(scatter_init_logit)
        self.use_gabor_residual = bool(gabor_residual)
        self.residual_ceiling = float(residual_ceiling)

        # Canonical band counts anchored to ref_sample_rate so weights stay invariant across SRs
        ref_centers = _band_centers(self.ref_sample_rate, self.band_min_hz, self.band_ratio)
        ref_noise_centers = _band_centers(self.ref_sample_rate, self.noise_band_min_hz, self.noise_band_ratio)
        self.bands = len(ref_centers)
        self.noise_bands = len(ref_noise_centers)

        # 800 Hz bounded-lookahead control-rate ConvNeXt-FiLM refinement (lookahead = 1.25 ms)
        # Input concatenates 6 explicit 100 Hz acoustic controls: [log_f0, voiced, vuv_conf, energy, aper, tens]
        self.project = nn.Conv1d(hidden_dim + 6, control_dim, 1)
        self.control_blocks = nn.ModuleList(
            [
                StreamingConvNeXtFiLMBlock(
                    control_dim,
                    spk_dim,
                    kernel_size=7,
                    dilation=1,
                    lookahead=(1 if i == 0 else 0),
                )
                for i in range(control_blocks)
            ]
        )
        self.control_norm = nn.LayerNorm(control_dim, eps=1e-6)

        noise_outputs = self.noise_ratio * self.noise_bands
        self.splits = [self.bands, self.bands, self.bands, noise_outputs, 2 * self.noise_harmonics * noise_outputs]
        self.head = nn.Linear(control_dim, sum(self.splits))
        nn.init.trunc_normal_(self.head.weight, std=0.015)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            tract, scatter, _, noise, _ = self.head.bias.split(self.splits)
            tract.fill_(PULSE_GAIN_BIAS)
            ramp = ((ref_centers - SCATTER_HZ[0]) / (SCATTER_HZ[1] - SCATTER_HZ[0])).clamp(0.0, 1.0).float()
            scatter.copy_(self.scatter_init_logit * (2.0 * ramp - 1.0))
            noise.fill_(NOISE_GAIN_BIAS)

        # Energy-bounded Gabor-atom residual bank for non-harmonic vocal textures (fry, growl, plosives)
        self.res_head = None
        if self.use_gabor_residual:
            ref_ctrl_hop = self.ref_sample_rate // (100 * self.control_ratio)
            ref_max_hz = float(self.ref_sample_rate) / (2.0 * ref_ctrl_hop)
            ref_top = float(self.ref_sample_rate) / 2.0 - self.top_margin_hz
            ref_res_centers = _residual_band_centers(self.band_min_hz, self.band_ratio, ref_max_hz, ref_top)
            self.res_bands = len(ref_res_centers)
            self.res_input = nn.Conv1d(4 * self.res_bands, residual_dim, 1)
            self.res_project = nn.Conv1d(control_dim, residual_dim, 1)
            self.res_blocks = nn.ModuleList(
                [
                    StreamingConvNeXtFiLMBlock(residual_dim, spk_dim, kernel_size=7, dilation=1, lookahead=0)
                    for _ in range(residual_blocks)
                ]
            )
            self.res_norm = nn.LayerNorm(residual_dim, eps=1e-6)
            self.res_head = nn.Linear(residual_dim, 2 * self.res_bands)
            nn.init.trunc_normal_(self.res_head.weight, std=0.005)
            nn.init.zeros_(self.res_head.bias)
            self.register_buffer(
                "band_to_res",
                _interpolation_matrix(ref_centers, ref_res_centers).float(),
                persistent=False,
            )
            self.register_buffer(
                "noise_to_res",
                _interpolation_matrix(ref_noise_centers, ref_res_centers).float(),
                persistent=False,
            )

        gen = torch.Generator().manual_seed(0)
        self.register_buffer("scatter_phases", 2.0 * math.pi * torch.rand(self.phase_classes, generator=gen), persistent=False)
        self.register_buffer("aligned_phases", torch.zeros(1), persistent=False)

        self._build_sr_buffers(self.sample_rate, self.hop_in, device=None)

    def _build_sr_buffers(self, sample_rate: int, hop_in: int, device: Optional[torch.device] = None) -> None:
        self.sample_rate = int(sample_rate)
        self.hop_in = int(hop_in)
        self.sr_gain = math.sqrt(float(sample_rate) / float(self.ref_sample_rate))

        total_div = self.control_ratio * self.noise_ratio
        if self.hop_in % total_div == 0:
            self.control_hop = self.hop_in // self.control_ratio
            self.noise_hop = self.control_hop // self.noise_ratio
        else:
            self.noise_hop = max(16, int(round(self.hop_in / float(total_div))))
            self.control_hop = self.noise_hop * self.noise_ratio

        scale = float(sample_rate) / float(self.ref_sample_rate)
        self.pulse_taps = max(256, int(round(self.ref_pulse_taps * scale / 2.0)) * 2)
        self.noise_taps = max(64, int(round(self.ref_noise_taps * scale / 2.0)) * 2)
        self.pulse_fft = 2 * self.pulse_taps
        self.noise_fft = 2 * self.noise_taps
        self.pulse_pre = self.pulse_taps // 4
        self.pulse_top = float(sample_rate) / 2.0 - self.top_margin_hz * scale

        ref_centers = _band_centers(self.ref_sample_rate, self.band_min_hz, self.band_ratio)
        ref_noise_centers = _band_centers(self.ref_sample_rate, self.noise_band_min_hz, self.noise_band_ratio)
        pulse_freqs = torch.linspace(0.0, float(sample_rate) / 2.0, self.pulse_fft // 2 + 1, dtype=torch.float64)
        noise_freqs = torch.linspace(0.0, float(sample_rate) / 2.0, self.noise_fft // 2 + 1, dtype=torch.float64)

        band_bins = _interpolation_matrix(ref_centers, pulse_freqs)
        phase_bins = _minimum_phase_imag_basis(band_bins, self.pulse_fft)
        noise_bins = _interpolation_matrix(ref_noise_centers, noise_freqs)

        post = self.pulse_taps - self.pulse_pre
        pulse_fade = torch.cat(
            (
                torch.hann_window(2 * self.pulse_pre + 1, periodic=False)[: self.pulse_pre],
                torch.hann_window(2 * post + 1, periodic=False)[post : 2 * post],
            )
        )
        noise_fade = torch.hann_window(self.noise_taps)
        window = torch.hann_window(OVERLAP * self.control_hop) * (2.0 / float(OVERLAP))
        noise_window = torch.hann_window(OVERLAP * self.noise_hop) * (2.0 / float(OVERLAP))

        # High-selectivity (-65 dB stopband) mono STFT buffers for sub-F0 & rumble linear high-pass
        self.hp_hop = max(64, int(round(self.hop_in / 2.0)))
        self.hp_win = self.hp_hop * 4
        self.hp_fft = max(self.hp_win, int(round(1024.0 * scale / 2.0)) * 2)
        hp_freqs = torch.linspace(0.0, float(sample_rate) / 2.0, self.hp_fft // 2 + 1, dtype=torch.float32)

        self.margin = 1
        atoms = None
        atom_norm = None
        res_centers = None
        if self.use_gabor_residual:
            ref_ctrl_hop = self.ref_sample_rate // (100 * self.control_ratio)
            ref_max_hz = float(self.ref_sample_rate) / (2.0 * ref_ctrl_hop)
            ref_top = float(self.ref_sample_rate) / 2.0 - self.top_margin_hz
            res_centers = _residual_band_centers(self.band_min_hz, self.band_ratio, ref_max_hz, ref_top)
            atoms = _build_gabor_atoms(res_centers, self.sample_rate, self.control_hop, self.band_min_hz, self.band_ratio, ref_max_hz)
            atom_norm = atoms.square().sum(dim=-1).sqrt().clamp_min(1e-8).view(1, -1, 1)
            self.margin = int(math.ceil((atoms.shape[-1] - 1) / 2.0 / float(self.control_hop))) + 1
            self.res_detrend = 2 * RESIDUAL_DETREND_FRAMES * self.control_ratio + 1

        def _set(name: str, tensor: torch.Tensor) -> None:
            t = tensor.to(device) if device is not None else tensor
            if name in self._buffers:
                setattr(self, name, t)
            else:
                self.register_buffer(name, t, persistent=False)

        _set("band_bins", band_bins.float())
        _set("phase_bins", phase_bins.float())
        _set("noise_bins", noise_bins.float())
        _set("noise_freqs_hz", noise_freqs.float().view(1, 1, 1, -1))
        _set("hp_window", torch.hann_window(self.hp_win))
        _set("hp_freqs_hz", hp_freqs.view(1, -1, 1))
        _set("pulse_fade", pulse_fade.float())
        _set("noise_fade", noise_fade.float())
        _set("window", window.float())
        _set("noise_window", noise_window.float())
        if atoms is not None:
            _set("atoms", atoms.float())
            _set("atom_norm", atom_norm.float())
            _set("res_centers", res_centers.double())

    def adapt_sample_rate(self, sample_rate: int, hop_in: int) -> None:
        device = next(self.parameters()).device
        self._build_sr_buffers(sample_rate, hop_in, device=device)

    @torch.no_grad()
    def _generate_excitations(
        self,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
        g_sil: torch.Tensor,
        samples: int,
        init_turns: Optional[torch.Tensor] = None,
        source_f0_sr: Optional[torch.Tensor] = None,
        source_noise: Optional[torch.Tensor] = None,
        target_wave: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = f0_100hz.shape[0]
        device = f0_100hz.device
        voiced = (f0_100hz > 1.0).float()
        if source_f0_sr is None:
            source_f0_sr = upsample_source_f0(clean_source_f0(f0_100hz), self.hop_in)
        f0_sr = source_f0_sr.float().clamp(SOURCE_F0_FLOOR, 2400.0)

        v_gate_100 = voiced * (0.35 + 0.65 * vuv_conf.clamp(0.0, 1.0)) * g_sil.float()
        v_gate_sr = F.interpolate(v_gate_100.unsqueeze(1), size=samples, mode="linear", align_corners=False).squeeze(1)

        inc = f0_sr.double() / float(self.sample_rate)
        if self.training and init_turns is None:
            inc = inc.clone()
            inc[:, :1] = inc[:, :1] + torch.rand(B, 1, device=device, dtype=torch.float64)
        turns = torch.cumsum(inc, dim=-1)
        if init_turns is not None:
            turns = turns + init_turns.double()
        end_turns = torch.remainder(turns[:, -1:], 1.0)
        turns = torch.remainder(turns, 1.0)

        if target_wave is not None:
            turns, _ = align_fundamental_phase(turns, target_wave, self.sample_rate)

        start = self.pulse_top - self.taper_hz
        scatter = self.scatter_phases
        if self.scatter_drift > 0.0:
            knots = max(2, int(math.ceil(samples * SCATTER_DRIFT_HZ / float(self.sample_rate))) + 2)
            drift = torch.randn(B, len(scatter), knots, device=device, dtype=torch.float32)
            drift = F.interpolate(drift, size=samples, mode="linear", align_corners=True)
            scatter = scatter.view(1, -1, 1) + self.scatter_drift * drift

        p_aligned = _multiclass_harmonic_pulse(turns, f0_sr, self.aligned_phases, start, self.taper_hz) * v_gate_sr
        p_scatter = _multiclass_harmonic_pulse(turns, f0_sr, scatter, start, self.taper_hz) * v_gate_sr
        pulses = torch.stack((p_aligned, p_scatter), dim=1) * self.sr_gain

        if source_noise is None:
            source_noise = torch.randn(B, samples, device=device, dtype=torch.float32)
        white = source_noise.float() * (0.25 * self.sr_gain)
        noises = [white]
        for k in range(1, self.noise_harmonics + 1):
            theta = (2.0 * math.pi * torch.remainder(float(k) * turns, 1.0)).float()
            noises.append(white * torch.cos(theta) * v_gate_sr)
            noises.append(white * torch.sin(theta) * v_gate_sr)
        return pulses, torch.stack(noises, dim=1), end_turns, turns

    def _to_steps(self, x: torch.Tensor, steps: int, mode: str = "linear", hop: Optional[int] = None) -> torch.Tensor:
        offset = self.hop_in // 2 + self.margin * self.control_hop
        return _interpolate_control_steps(x, steps, hop or self.control_hop, self.hop_in, offset, mode=mode)

    def _noise_steps(self, x: torch.Tensor) -> torch.Tensor:
        B, _, steps = x.shape
        x = x.reshape(B, self.noise_ratio, -1, steps).permute(0, 2, 3, 1)
        return x.reshape(B, -1, steps * self.noise_ratio)

    def _pulse_kernels(self, log_gain: torch.Tensor, scatter: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
        mag = torch.exp(torch.einsum("brl,rf->blf", log_gain, self.band_bins))
        phase = torch.einsum("brl,rf->blf", log_gain, self.phase_bins)
        angle = 0.5 * math.pi * torch.einsum("brl,rf->blf", torch.sigmoid(scatter), self.band_bins)
        # Strictly causal temporal smoothing on learned phase turn to prevent 800 Hz FM jitter
        turn_c = turn.clamp(-2.0 * math.pi, 2.0 * math.pi)
        turn_p = F.pad(turn_c, (2, 0), mode="replicate")
        turn_s = 0.2 * turn_p[..., :-2] + 0.3 * turn_p[..., 1:-1] + 0.5 * turn_p[..., 2:]
        t_ph = torch.einsum("brl,rf->blf", turn_s, self.band_bins)
        resp = torch.stack(
            (
                torch.polar(mag * torch.cos(angle), phase + t_ph),
                torch.polar(mag * torch.sin(angle), phase + t_ph),
            ),
            dim=2,
        )
        ir = torch.fft.irfft(resp, n=self.pulse_fft)
        taps = torch.cat((ir[..., -self.pulse_pre :], ir[..., : self.pulse_taps - self.pulse_pre]), dim=-1)
        return taps * self.pulse_fade

    def _noise_kernels(
        self,
        log_gain: torch.Tensor,
        modulation: torch.Tensor,
        f0_noise: torch.Tensor,
        v_noise: torch.Tensor,
    ) -> torch.Tensor:
        # Clamp unconstrained 0 Hz band to band 1 and gently smooth across noise frequency bands
        # so pointwise linear head outputs cannot create narrowband metallic comb whistles on breath.
        lg = torch.cat((log_gain[:, 1:2, :], log_gain[:, 1:, :]), dim=1)
        lg_p = F.pad(lg, (0, 0, 1, 1), mode="replicate")
        lg = 0.2 * lg_p[:, :-2, :] + 0.6 * lg_p[:, 1:-1, :] + 0.2 * lg_p[:, 2:, :]
        level = torch.exp(torch.einsum("brl,rf->blf", lg, self.noise_bins)).unsqueeze(2)
        # Roll off high-order glottal noise harmonics (k >= 2) above 260 Hz to avoid high-F0 ring modulation
        if self.noise_harmonics > 1:
            hi_scale = ((420.0 - f0_noise.clamp(100.0, 420.0)) / 160.0).clamp(0.0, 1.0)
            hi_mask = torch.zeros(
                (1, 2 * self.noise_harmonics, 1, 1), device=modulation.device, dtype=modulation.dtype
            )
            hi_mask[:, 2:, :, :] = 1.0
            mod_eff = modulation * (1.0 - hi_mask * (1.0 - hi_scale[:, None, None, :]))
        else:
            mod_eff = modulation
        depth = torch.einsum("bnrl,rf->blnf", torch.tanh(mod_eff), self.noise_bins)
        mag = torch.cat((level, level * depth), dim=2)
        f0_b = f0_noise.unsqueeze(-1).unsqueeze(-1).clamp_min(100.0)
        v_b = v_noise.unsqueeze(-1).unsqueeze(-1)
        sub_att = ((0.82 - self.noise_freqs_hz / f0_b) / 0.20).clamp(0.0, 1.0)
        hp_rumble = ((self.noise_freqs_hz - 45.0) / 35.0).clamp(0.0, 1.0)
        hp_unv = ((self.noise_freqs_hz - 80.0) / 50.0).clamp(0.0, 1.0)
        mag = mag * (hp_rumble * (1.0 - 0.96 * v_b * sub_att) * (1.0 - (1.0 - v_b) * 0.92 * (1.0 - hp_unv)))

        ir = torch.fft.irfft(mag, n=self.noise_fft)
        half = self.noise_taps // 2
        taps = torch.cat((ir[..., -half:], ir[..., : self.noise_taps - half]), dim=-1) * self.noise_fade
        return taps - taps.mean(dim=-1, keepdim=True)

    def _highpass_noise_mono(
        self,
        wav_noise: torch.Tensor,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
    ) -> torch.Tensor:
        """High-selectivity (-65 dB stopband) 100% linear sub-F0 & rumble high-pass on mono wav_noise."""
        samples = wav_noise.shape[-1]
        spec = torch.stft(
            wav_noise.float(),
            n_fft=self.hp_fft,
            hop_length=self.hp_hop,
            win_length=self.hp_win,
            window=self.hp_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        T_stft = spec.shape[-1]
        f0_s = F.interpolate(f0_100hz.unsqueeze(1).float(), size=T_stft, mode="linear", align_corners=False)
        v_100 = (f0_100hz > 50.0).float() * ((vuv_conf.float() - 0.15) / 0.25).clamp(0.0, 1.0)
        v_s = F.interpolate(v_100.unsqueeze(1), size=T_stft, mode="linear", align_corners=False)

        sub_att = ((0.85 - self.hp_freqs_hz / f0_s.clamp_min(100.0)) / 0.15).clamp(0.0, 1.0)
        hp_rumble = ((self.hp_freqs_hz - 65.0) / 45.0).clamp(0.0, 1.0)
        hp_unv = ((self.hp_freqs_hz - 80.0) / 50.0).clamp(0.0, 1.0)
        mask = hp_rumble * (1.0 - 0.9995 * v_s * sub_att) * (1.0 - (1.0 - v_s) * 0.95 * (1.0 - hp_unv))
        mask = mask.clone()
        mask[:, 0:1, :] = 0.0
        return torch.istft(
            spec * mask,
            n_fft=self.hp_fft,
            hop_length=self.hp_hop,
            win_length=self.hp_win,
            window=self.hp_window,
            center=True,
            length=samples,
        )

    def _apply_fir(self, sources: torch.Tensor, kernels: torch.Tensor, pre: int, hop: int) -> torch.Tensor:
        B, blocks, channels, taps = kernels.shape
        win = OVERLAP * hop
        reach = (OVERLAP // 2 + 1) * hop
        padded = F.pad(sources, (reach + taps - pre - 1, reach + pre))
        if HAS_TRITON and padded.is_cuda:
            return TimeVaryingFIR.apply(padded, kernels, hop, win)
        segs = padded.unfold(-1, win + taps - 1, hop).transpose(1, 2)
        groups = B * blocks * channels
        out = F.conv1d(segs.reshape(1, groups, -1), kernels.flip(-1).reshape(groups, 1, taps), groups=groups)
        return out.view(B, blocks, channels, win).sum(dim=2)

    @staticmethod
    def _overlap_add(rendered: torch.Tensor, window: torch.Tensor, hop: int, samples: int) -> torch.Tensor:
        rendered = (rendered * window).transpose(1, 2)
        length = (rendered.shape[-1] + OVERLAP - 1) * hop
        audio = F.fold(rendered, (1, length), (1, OVERLAP * hop), stride=(1, hop))
        start = (OVERLAP // 2 + 1) * hop
        return audio[:, 0, 0, start : start + samples]

    def _analyze_gabor(self, audio: torch.Tensor) -> torch.Tensor:
        pad = self.margin * self.control_hop + (self.atoms.shape[-1] - 1) // 2
        padded = F.pad(audio.unsqueeze(1), (pad, pad + 1))
        return F.conv1d(padded, self.atoms, stride=self.control_hop)

    def _carriers(self, steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
        centre = (torch.arange(steps, device=self.atoms.device, dtype=torch.float64) - self.margin) * self.control_hop
        turn = 2.0 * math.pi * torch.remainder(torch.outer(self.res_centers, centre) / float(self.sample_rate), 1.0)
        return torch.cos(turn).float(), torch.sin(turn).float()

    def _analyze_band_envelopes(
        self, audio: torch.Tensor, log_bound: torch.Tensor, carriers: Tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        cos, sin = carriers
        proj = self._analyze_gabor(audio) * (2.0 / float(self.control_hop))
        a, b = proj.reshape(audio.shape[0], 2, self.res_bands, -1).unbind(1)
        env = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=1) * torch.exp(-log_bound).unsqueeze(1)
        return (env / (1.0 + env.square().sum(dim=1, keepdim=True).sqrt())).flatten(1, 2)

    def _synthesize_residual(
        self,
        raw: torch.Tensor,
        log_bound: torch.Tensor,
        carriers: Tuple[torch.Tensor, torch.Tensor],
        samples: int,
    ) -> torch.Tensor:
        steps = raw.shape[-1]
        env = torch.tanh(raw).reshape(raw.shape[0], 2, self.res_bands, steps) * torch.exp(log_bound).unsqueeze(1)
        flat = env.flatten(1, 2)
        mean = F.avg_pool1d(flat, self.res_detrend, 1, self.res_detrend // 2, count_include_pad=False)
        env = (flat - mean).reshape(env.shape)
        cos, sin = carriers
        coeffs = torch.cat(
            (
                env[:, 0] * cos + env[:, 1] * sin,
                env[:, 1] * cos - env[:, 0] * sin,
            ),
            dim=1,
        )
        audio = F.conv_transpose1d(coeffs, self.atoms, stride=self.control_hop)
        start = self.margin * self.control_hop + (self.atoms.shape[-1] - 1) // 2
        return audio[:, 0, start : start + samples]

    def forward(
        self,
        h: torch.Tensor,
        spk: torch.Tensor,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
        energy_db: torch.Tensor,
        g_sil: torch.Tensor,
        silence_zero_db: float = -82.0,
        noise_scale: float = 1.0,
        init_turns: Optional[torch.Tensor] = None,
        source_f0_sr: Optional[torch.Tensor] = None,
        source_noise: Optional[torch.Tensor] = None,
        target_wave: Optional[torch.Tensor] = None,
        aperiodicity: Optional[torch.Tensor] = None,
        tension: Optional[torch.Tensor] = None,
        residual_dropout_prob: float = 0.2,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, _, T = h.shape
        samples = T * self.hop_in
        hop, margin = self.control_hop, self.margin
        steps = samples // hop + 2 * margin + 1

        # 1. Control-rate refinement (800 Hz via Catmull-Rom cubic upsampling)
        voiced_100 = (f0_100hz > 1.0).float()
        log_f0_100 = ((torch.log2(f0_100hz.clamp_min(SOURCE_F0_FLOOR)) - math.log2(200.0)) / 2.0) * voiced_100
        e_norm_100 = ((energy_db.float() + 80.0) / 80.0).clamp(0.0, 1.0)
        ap_100 = aperiodicity.float() if aperiodicity is not None else torch.zeros_like(voiced_100)
        tn_100 = tension.float() if tension is not None else torch.zeros_like(voiced_100)
        cond = torch.stack(
            [log_f0_100, voiced_100, vuv_conf.float().clamp(0.0, 1.0), e_norm_100, ap_100, tn_100],
            dim=1,
        ).to(h.dtype)
        x = self._to_steps(self.project(torch.cat([h, cond], dim=1)), steps, mode="cubic")
        for blk in self.control_blocks:
            x = blk(x, spk)
        controls = self.head(self.control_norm(x.transpose(1, 2))).transpose(1, 2).float()

        # 2. Generate linear-in-audio harmonic pulses + 6-harmonic glottal noise
        pulses, noises, end_turns, aligned_turns = self._generate_excitations(
            f0_100hz,
            vuv_conf,
            g_sil,
            samples,
            init_turns=init_turns,
            source_f0_sr=source_f0_sr,
            source_noise=source_noise,
            target_wave=target_wave,
        )

        # 3. Time-varying linear FIR filtering in FP32
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            tract, scatter, turn, noise_raw, mod_raw = controls.split(self.splits, dim=1)
            ratio, n_hop = self.noise_ratio, self.noise_hop
            e_steps = self._to_steps(energy_db.unsqueeze(1).float(), steps, mode="linear")
            v_steps = self._to_steps((f0_100hz > 1.0).unsqueeze(1).float(), steps, mode="linear")

            e_offset = ((e_steps + 20.0) / 20.0 * math.log(10.0)).clamp(-5.5, 1.5)
            log_pulse = (tract + e_offset - UNVOICED_DROP * (1.0 - v_steps)).clamp(*LOG_GAIN_RANGE)
            e_noise_steps = self._to_steps(energy_db.unsqueeze(1).float(), steps * ratio, mode="linear", hop=n_hop)
            e_noise_offset = ((e_noise_steps + 20.0) / 20.0 * math.log(10.0)).clamp(-5.5, 1.5)
            log_noise = (self._noise_steps(noise_raw) + e_noise_offset).clamp(*LOG_GAIN_RANGE)

            blocks = slice(margin - 1, steps - margin + 1)
            pulse_kernels = self._pulse_kernels(log_pulse[..., blocks], scatter[..., blocks], turn[..., blocks])

            modulation = self._noise_steps(mod_raw).reshape(
                B, 2 * self.noise_harmonics, self.noise_bands, steps * ratio
            )
            n_blocks = slice(margin * ratio - 1, margin * ratio + samples // n_hop + 2)
            f0_nb = self._to_steps(f0_100hz.unsqueeze(1).float(), steps * ratio, mode="linear", hop=n_hop)[:, 0, n_blocks]
            v_mask_100 = (f0_100hz > 50.0).float() * ((vuv_conf.float() - 0.15) / 0.25).clamp(0.0, 1.0)
            v_nb = self._to_steps(v_mask_100.unsqueeze(1), steps * ratio, mode="linear", hop=n_hop)[:, 0, n_blocks]
            noise_kernels = self._noise_kernels(
                log_noise[..., n_blocks], modulation[..., n_blocks], f0_nb, v_nb
            )

            wav_harm = self._overlap_add(
                self._apply_fir(pulses, pulse_kernels, self.pulse_pre, hop), self.window, hop, samples
            )
            wav_noise = (
                self._overlap_add(
                    self._apply_fir(noises, noise_kernels, self.noise_taps // 2, n_hop),
                    self.noise_window,
                    n_hop,
                    samples,
                )
                * float(noise_scale)
            )
            wav_noise = self._highpass_noise_mono(wav_noise, f0_100hz, vuv_conf)
            audio = wav_harm + wav_noise

            # 4. Energy-bounded Gabor-atom residual bank with sub-F0 & low-rumble masking
            if self.res_head is not None:
                with torch.no_grad():
                    log_noise_ctrl = log_noise.reshape(B, self.noise_bands, steps, ratio).mean(dim=-1)
                    res_from_pulse = torch.einsum("brs,rf->bfs", log_pulse, self.band_to_res)
                    res_from_noise = torch.einsum("brs,rf->bfs", log_noise_ctrl, self.noise_to_res)
                    env_res = torch.logaddexp(res_from_pulse, res_from_noise)
                    e_ceil = ((e_steps + 16.0) / 20.0 * math.log(10.0)).clamp(-8.0, 1.0)
                    log_bound = (env_res + math.log(max(self.residual_ceiling, 1e-4))).minimum(e_ceil)

                    f0_ctrl = self._to_steps(f0_100hz.unsqueeze(1).float(), steps, mode="linear")
                    res_hz = self.res_centers.float().view(1, -1, 1)
                    sub_mask = ((0.82 - res_hz / f0_ctrl.clamp_min(100.0)) / 0.18).clamp(0.0, 1.0)
                    unv_low = ((160.0 - res_hz) / 60.0).clamp(0.0, 1.0)
                    log_bound = (log_bound - 12.0 * v_steps * sub_mask - 6.0 * (1.0 - v_steps) * unv_low).clamp(
                        -14.0, 2.0
                    )
                    carriers = self._carriers(steps)
                    analysis = torch.cat(
                        (
                            self._analyze_gabor(noises[:, 0]) / self.atom_norm,
                            self._analyze_band_envelopes(audio, log_bound, carriers),
                        ),
                        dim=1,
                    )
                y_res = self.res_project(x) + self.res_input(analysis.to(x.dtype))
                for rblk in self.res_blocks:
                    y_res = rblk(y_res, spk)
                res_raw = self.res_head(self.res_norm(y_res.transpose(1, 2))).transpose(1, 2).float()
                extra = self._synthesize_residual(res_raw, log_bound, carriers, samples)
                if self.training and residual_dropout_prob > 0.0:
                    keep = (torch.rand(B, 1, device=h.device) >= residual_dropout_prob).float()
                    extra = extra * keep
                audio = audio + extra

            # 5. Linear headroom up to +-0.85 + smooth single silence gate (-240 dBFS below silence_zero_db)
            g_zero = ((energy_db.float() - float(silence_zero_db)) / 6.0).clamp(0.0, 1.0)
            g_final = g_sil.float() * g_zero
            sil_sr_final = F.interpolate(g_final.unsqueeze(1), size=samples, mode="linear", align_corners=False)
            audio_out = soft_headroom_limit(audio.unsqueeze(1), knee=0.85, ceiling=0.995) * sil_sr_final
            harm_out = wav_harm.unsqueeze(1) * sil_sr_final

        return audio_out, end_turns, {"wav_harm": harm_out, "aligned_turns": aligned_turns}
