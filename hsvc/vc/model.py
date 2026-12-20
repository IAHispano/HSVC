"""Core HSVC (Harmonic-Spectral Voice Conversion) Generator model and configuration contract."""

import math
from dataclasses import asdict, dataclass
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvc.audio import mel_frequencies
from hsvc.vocoder.linear_fir import LinearFIRVocoder
from hsvc.vocoder.source import BandlimitedSourceGenerator
from hsvc.vocoder.spectral import (
    FreqCoordSpectralBlock,
    NeuralTimbreBank,
    StreamingConvNeXtFiLMBlock,
    build_erb_interpolation_matrix,
    soft_headroom_limit,
    stabilize_harmonic_log_envelope,
    synthesis_artifact_gains,
    taper_excess_upper_noise,
)


def is_hsvc_checkpoint(cpt: Any) -> bool:
    """
    Check whether a loaded PyTorch checkpoint dict belongs to the HSVC architecture.

    Args:
        cpt (Any): Loaded checkpoint object from ``torch.load``.

    Returns:
        bool: True if the checkpoint declares an HSVC (or legacy HarmoniX) architecture.
    """
    return isinstance(cpt, dict) and cpt.get("architecture") in ("hsvc", "harmonix")


@dataclass
class HSVCConfig:
    """
    Configuration schema for the 48 kHz HSVCGenerator.

    Attributes:
        sample_rate (int): Target audio sample rate in Hz (48000).
        hop_in (int): Frontend frame hop in samples (480 = 10 ms at 48 kHz).
        hop_dec (int): Synthesis STFT hop in samples (240 = 5 ms at 48 kHz).
        win_dec (int): Synthesis STFT Hann window length in samples (960 = 20 ms).
        n_fft_dec (int): Synthesis STFT FFT size (2048 -> 1025 frequency bins).
        n_erb_bands (int): Number of perceptual ERB/Mel output filter bands.
        erb_2d_bins (int): Frequency resolution of the 2D spectral refinement backbone.
        num_speakers (int): Speaker embedding table capacity.
        content_dim (int): Input self-supervised content feature dimension (768 for ContentVec).
        bottleneck_dim (int): Speaker-invariant content bottleneck width.
        hidden_dim (int): 1D ConvNeXt-FiLM backbone channel width.
        spk_dim (int): Global speaker embedding and timbre prototype dimension.
        num_protos (int): Number of timbre prototypes per speaker in NeuralTimbreBank.
        n_enc_layers (int): Number of 100 Hz ConvNeXt-FiLM encoder blocks.
        n_dec_1d_layers (int): Number of 200 Hz sub-frame 1D refinement blocks.
        n_spec_2d_layers (int): Number of 2D frequency-coordinate spectral blocks.
        spec_2d_channels (int): Channel width of the 2D spectral backbone.
        silence_thresh_db (float): Midpoint of the smooth energy silence gate in dBFS.
        silence_slope_db (float): Softness slope of the silence gate sigmoid in dB.
        nyquist_ratio (float): Harmonic upper frequency ratio relative to Nyquist.
        use_spec_res (bool): Optional additive STFT residual (kept False to guarantee zero 200 Hz comb lines).
    """

    sample_rate: int = 48000
    ref_sample_rate: int = 48000
    hop_in: int = 480
    hop_dec: int = 240
    win_dec: int = 960
    n_fft_dec: int = 2048
    n_erb_bands: int = 256
    erb_2d_bins: int = 128
    num_speakers: int = 256
    content_dim: int = 768
    bottleneck_dim: int = 256
    hidden_dim: int = 384
    spk_dim: int = 256
    num_protos: int = 16
    n_enc_layers: int = 8
    n_dec_1d_layers: int = 4
    n_spec_2d_layers: int = 4
    spec_2d_channels: int = 64
    silence_thresh_db: float = -64.0
    silence_slope_db: float = 3.0
    nyquist_ratio: float = 0.99
    use_spec_res: bool = False
    use_soft_limiter: bool = False
    spec_2d_causal_norm: bool = False
    embedder_model: str = "contentvec"
    # HSVC-v4 Linear Block-FIR Vocoder extensions (disabled by default for v1-v3 compatibility)
    use_v4_vocoder: bool = False
    v4_silence_zero_db: float = -82.0
    v4_control_dim: int = 256
    v4_control_blocks: int = 4
    v4_noise_band_min_hz: float = 200.0
    v4_noise_taps: int = 280
    v4_scatter_init_logit: float = 2.4
    v4_residual_dim: int = 320
    v4_residual_blocks: int = 5
    v4_residual_ceiling: float = 0.75

    @staticmethod
    def stft_params_for_sr(target_sr: int, ref_sr: int = 48000) -> dict:
        """
        Compute constant-Hz-spacing STFT parameters for any target sample rate <= ``ref_sr``.

        Keeps FFT bin spacing (``ref_sr / 2048 = 23.4375 Hz``) and temporal window duration
        (20 ms Hann, 5 ms hop, 10 ms frontend) invariant so a single 48 kHz pretrained model
        adapts zero-shot or fine-tunes natively at 24k, 32k, 40k, 44.1k, or 48k.
        """
        target_sr = int(target_sr)
        if target_sr < 16000 or target_sr > ref_sr:
            raise ValueError(f"HSVC target_sr must be in [16000, {ref_sr}] Hz (got {target_sr} Hz).")
        hop_in = int(round(target_sr / 100.0))
        hop_dec = int(round(target_sr / 200.0))
        win_dec = hop_dec * 4
        n_fft_dec = int(round(2048.0 * target_sr / float(ref_sr) / 2.0)) * 2
        return {
            "sample_rate": target_sr,
            "hop_in": hop_in,
            "hop_dec": hop_dec,
            "win_dec": win_dec,
            "n_fft_dec": n_fft_dec,
        }

    def to_dict(self) -> dict:
        """Serialize configuration fields to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "HSVCConfig":
        """Instantiate an HSVCConfig from a dict, ignoring unknown keys for forward compatibility."""
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class HSVCGenerator(nn.Module):
    """
    Harmonic-spectral voice conversion generator with windowed spectral refinement.

    Predicts harmonic filters with a cepstral phase prior and complex aperiodic noise filters over 256
    ERB/Mel bands, applies them in the 2048-point STFT domain to tapered harmonic and noise
    excitation waveforms, and reconstructs 48 kHz audio via silence-gated iSTFT.

    Args:
        config (Optional[HSVCConfig]): Model architecture configuration (defaults to HSVCConfig()).
    """

    def __init__(self, config: Optional[HSVCConfig] = None):
        super().__init__()
        self.config = config or HSVCConfig()
        c = self.config
        self.n_bins_dec = c.n_fft_dec // 2 + 1

        # 1. Speaker-invariant content bottleneck (frozen during single-speaker fine-tuning)
        self.content_norm = nn.LayerNorm(c.content_dim)
        self.content_down = nn.Sequential(
            nn.Linear(c.content_dim, c.bottleneck_dim),
            nn.LayerNorm(c.bottleneck_dim),
        )
        self.content_up = nn.Linear(c.bottleneck_dim, c.hidden_dim)

        # 2. Continuous prosody frontend (19 dims: log-F0, deltas, Fourier F0, energy, HF cues)
        self.prosody_proj = nn.Sequential(
            nn.Linear(19, c.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(c.hidden_dim // 2, c.hidden_dim),
        )
        self.in_norm = nn.LayerNorm(c.hidden_dim)

        # 3. Differentiable Neural Timbre Memory Bank
        self.timbre_bank = NeuralTimbreBank(
            c.num_speakers, c.hidden_dim, spk_dim=c.spk_dim, num_protos=c.num_protos
        )

        # 4. 100 Hz bounded-lookahead backbone (total lookahead = 2 frames = 20 ms)
        if c.n_enc_layers <= 6:
            enc_cfg = [(1, 1), (2, 1), (4, 0), (1, 0), (2, 0), (4, 0)][: c.n_enc_layers]
        else:
            base_cfg = [(1, 1), (2, 1), (4, 0), (8, 0), (1, 0), (2, 0), (4, 0), (8, 0)]
            enc_cfg = (base_cfg * ((c.n_enc_layers + 7) // 8))[: c.n_enc_layers]
        self.enc_blocks = nn.ModuleList(
            [
                StreamingConvNeXtFiLMBlock(c.hidden_dim, c.spk_dim, kernel_size=7, dilation=d, lookahead=la)
                for d, la in enc_cfg
            ]
        )

        if c.use_v4_vocoder:
            self.v4_prosody_proj = nn.Linear(2, c.hidden_dim)
            nn.init.zeros_(self.v4_prosody_proj.weight)
            nn.init.zeros_(self.v4_prosody_proj.bias)
            self.fir_vocoder = LinearFIRVocoder(
                hidden_dim=c.hidden_dim,
                spk_dim=c.spk_dim,
                sample_rate=c.sample_rate,
                hop_in=c.hop_in,
                control_dim=c.v4_control_dim,
                control_blocks=c.v4_control_blocks,
                noise_band_min_hz=c.v4_noise_band_min_hz,
                noise_taps=c.v4_noise_taps,
                scatter_init_logit=c.v4_scatter_init_logit,
                residual_dim=c.v4_residual_dim,
                residual_blocks=c.v4_residual_blocks,
                residual_ceiling=c.v4_residual_ceiling,
                ref_sample_rate=c.ref_sample_rate,
            )
            return

        # 5. 200 Hz sub-frame refinement (5 ms hop, 1-frame = 5 ms lookahead) — legacy v1-v3 path
        dec_cfg = [(1, 1), (2, 0), (1, 0), (2, 0)][: c.n_dec_1d_layers]
        self.dec_1d_blocks = nn.ModuleList(
            [
                StreamingConvNeXtFiLMBlock(c.hidden_dim, c.spk_dim, kernel_size=5, dilation=d, lookahead=la)
                for d, la in dec_cfg
            ]
        )

        # 6. Tapered harmonic source and a reference-grid STFT/iSTFT basis
        self.source_gen = BandlimitedSourceGenerator(
            c.sample_rate,
            c.hop_in,
            nyquist_ratio=c.nyquist_ratio,
            ref_sample_rate=c.ref_sample_rate,
        )
        self.register_buffer("stft_window", torch.hann_window(c.win_dec), persistent=False)

        ref_win = int(round(c.ref_sample_rate / 200.0)) * 4
        W_erb_ref, W_phase_ref = build_erb_interpolation_matrix(
            c.n_erb_bands, 2048, ref_win, c.ref_sample_rate
        )
        self.register_buffer("W_erb", W_erb_ref[:, : self.n_bins_dec].contiguous(), persistent=False)
        self.register_buffer("W_minphase", W_phase_ref[:, : self.n_bins_dec].contiguous(), persistent=False)
        erb_out_hz = torch.from_numpy(
            mel_frequencies(n_mels=c.n_erb_bands, fmin=0.0, fmax=c.ref_sample_rate / 2.0).astype(np.float32)
        )
        self.register_buffer("erb_out_hz", erb_out_hz, persistent=False)

        # 7. Frequency-coordinate-aware 2D spectral refinement backbone (calibrated to ref_sample_rate)
        erb_hz = mel_frequencies(n_mels=c.erb_2d_bins, fmin=0.0, fmax=c.ref_sample_rate / 2.0).astype(
            np.float32
        )
        f_lin = (erb_hz / (c.ref_sample_rate / 2.0)) * 2.0 - 1.0
        f_log = (np.log1p(erb_hz / 200.0) / np.log1p((c.ref_sample_rate / 2.0) / 200.0)) * 2.0 - 1.0
        freq_coords = torch.from_numpy(np.stack([f_lin, f_log], axis=0)).view(1, 2, c.erb_2d_bins, 1)
        self.register_buffer("freq_coords", freq_coords, persistent=False)

        self.latent_to_2d = nn.Conv1d(c.hidden_dim, c.spec_2d_channels * c.erb_2d_bins, 1)
        self.src_to_2d = nn.Conv2d(5, c.spec_2d_channels, kernel_size=3, padding=1)
        self.spec_2d_blocks = nn.ModuleList(
            [
                FreqCoordSpectralBlock(
                    c.spec_2d_channels,
                    c.spk_dim,
                    k_freq=7,
                    k_time=3,
                    lookahead=(1 if i == 0 else 0),
                    causal_norm=c.spec_2d_causal_norm,
                )
                for i in range(c.n_spec_2d_layers)
            ]
        )

        # 8. Dual 1D + 2D spectral filter parameter heads (15 channels: 4 harmonic, 9 noise, 2 optional res)
        self.n_out_ch = 15
        self.head_1d = nn.Conv1d(c.hidden_dim, self.n_out_ch * c.n_erb_bands, 1)
        self.head_2d = nn.Conv2d(c.spec_2d_channels, self.n_out_ch, 1)
        nn.init.zeros_(self.head_2d.weight)
        nn.init.zeros_(self.head_2d.bias)
        with torch.no_grad():
            self.head_1d.weight.mul_(0.1)
            b = self.head_1d.bias.view(self.n_out_ch, c.n_erb_bands)
            b.zero_()
            b[0, :] = -1.5   # Aligned harmonic log-gain init
            b[1, :] = -2.2   # Phase-scattered harmonic log-gain init
            b[4, :] = -3.2   # Broadband noise log-gain init
            b[7, :] = -4.2   # Cosine-modulated glottal noise init
            b[10, :] = -4.2  # Sine-modulated glottal noise init

    def compute_silence_gate(self, energy_db: torch.Tensor) -> torch.Tensor:
        """Compute smooth [0, 1] energy silence gate from 10 ms RMS loudness in dBFS."""
        return torch.sigmoid((energy_db - self.config.silence_thresh_db) / self.config.silence_slope_db)

    def build_prosody_features(
        self,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
        energy_db: torch.Tensor,
        hf_energy_db: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Construct the 19-dimensional continuous prosody feature vector and silence gate.

        Args:
            f0_100hz (torch.Tensor): 100 Hz pitch contour in Hz, shape [B, T].
            vuv_conf (torch.Tensor): 100 Hz voiced/unvoiced confidence, shape [B, T].
            energy_db (torch.Tensor): 100 Hz fullband log-RMS energy in dBFS, shape [B, T].
            hf_energy_db (torch.Tensor): 100 Hz >3 kHz log-RMS energy in dBFS, shape [B, T].

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (prosody_feats [B, T, 19], g_sil [B, T]).
        """
        voiced = (f0_100hz > 1.0).float()
        f0_for_prosody = f0_100hz
        jitter_prob = float(getattr(self, "_ft_f0_jitter_prob", 0.0))
        if self.training and jitter_prob > 0.0:
            max_st = float(getattr(self, "_ft_f0_jitter_semitones", 12.0))
            do_shift = torch.rand(f0_100hz.shape[0], 1, device=f0_100hz.device) < jitter_prob
            semitones = (torch.rand(f0_100hz.shape[0], 1, device=f0_100hz.device) * 2.0 - 1.0) * max_st
            ratio = torch.where(do_shift, torch.pow(2.0, semitones / 12.0), torch.ones_like(semitones))
            f0_for_prosody = torch.where(f0_100hz > 1.0, (f0_100hz * ratio).clamp(50.0, 1200.0), f0_100hz)
        log_f0 = ((torch.log2(f0_for_prosody.clamp_min(30.0)) - math.log2(200.0)) / 2.0) * voiced
        d_log_f0 = F.pad(log_f0[:, 1:] - log_f0[:, :-1], (1, 0)) * voiced

        fourier = []
        for k in range(6):
            ang = (2.0**k * math.pi) * log_f0
            fourier.append(torch.sin(ang) * voiced)
            fourier.append(torch.cos(ang) * voiced)

        energy_norm = ((energy_db + 80.0) / 80.0).clamp(0.0, 1.0)
        d_energy = F.pad(energy_norm[:, 1:] - energy_norm[:, :-1], (1, 0))
        g_sil = self.compute_silence_gate(energy_db)
        hf_for_cue = hf_energy_db
        hf_drop_p = float(getattr(self, "_ft_hf_drop_prob", 0.0))
        if self.training and hf_drop_p > 0.0:
            do_drop = torch.rand(hf_energy_db.shape[0], 1, device=hf_energy_db.device) < hf_drop_p
            drop_db = 12.0 + 28.0 * torch.rand(hf_energy_db.shape[0], 1, device=hf_energy_db.device)
            hf_for_cue = torch.where(do_drop, (hf_energy_db - drop_db).clamp_min(-100.0), hf_energy_db)
        unv_hf_cue = (1.0 - voiced) * ((hf_for_cue - energy_db + 30.0) / 30.0).clamp(0.0, 1.0) * g_sil

        feats = torch.stack(
            [log_f0, d_log_f0, voiced, vuv_conf.clamp(0.0, 1.0), *fourier, energy_norm, d_energy, unv_hf_cue],
            dim=-1,
        )
        return feats, g_sil

    def _stft(self, wav_flat: torch.Tensor) -> torch.Tensor:
        """Compute complex 2048-point STFT (5 ms hop, 20 ms Hann window) in float32."""
        c = self.config
        return torch.stft(
            wav_flat.float(),
            n_fft=c.n_fft_dec,
            hop_length=c.hop_dec,
            win_length=c.win_dec,
            window=self.stft_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )

    def _istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        """Reconstruct 48 kHz time-domain waveform from complex STFT bins."""
        c = self.config
        return torch.istft(
            spec,
            n_fft=c.n_fft_dec,
            hop_length=c.hop_dec,
            win_length=c.win_dec,
            window=self.stft_window,
            center=True,
            length=length,
        )

    def _shifted_harmonic_synthesis(
        self, excitation: torch.Tensor, response: torch.Tensor
    ) -> torch.Tensor:
        """Filter the excitation on a second grid offset by half a decoder hop using polar interpolation."""
        batch, channels, samples = excitation.shape
        hop = self.config.hop_dec
        offset = hop // 2
        fraction = offset / hop
        padded = F.pad(excitation, (offset, 0), mode="reflect")
        shifted = self._stft(padded.reshape(batch * channels, -1))
        shifted = shifted.reshape(batch, channels, self.n_bins_dec, -1)

        # Polar magnitude + shortest-arc unwrapped phase interpolation avoids
        # Cartesian phasor cancellation when filter phase varies rapidly.
        mag = response.abs()
        ph = response.angle()
        mag_between = mag[..., 1:].lerp(mag[..., :-1], fraction)
        dph = torch.remainder(ph[..., :-1] - ph[..., 1:] + math.pi, 2.0 * math.pi) - math.pi
        ph_between = ph[..., 1:] + fraction * dph
        between = torch.polar(mag_between, ph_between)

        shifted_response = torch.cat((response[..., :1], between), dim=-1)
        if shifted.shape[-1] > response.shape[-1]:
            shifted_response = torch.cat((shifted_response, response[..., -1:]), dim=-1)
        shifted_wave = self._istft(
            (shifted * shifted_response).sum(dim=1), length=samples + offset
        )
        return shifted_wave[..., offset:]

    def encode_content(self, content_100hz: torch.Tensor) -> torch.Tensor:
        """Project 768-d ContentVec frames into the speaker-invariant 256-d content bottleneck."""
        c_in = self.content_norm(content_100hz)
        if self.training:
            B = c_in.shape[0]
            ch_scale = 1.0 + 0.04 * torch.randn(B, 1, c_in.shape[-1], device=c_in.device, dtype=c_in.dtype)
            c_in = F.dropout(c_in * ch_scale, p=0.04, training=True)
        return self.content_down(c_in)

    def decode_from_content(
        self,
        z_content: torch.Tensor,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
        energy_db: torch.Tensor,
        hf_energy_db: torch.Tensor,
        sid: torch.Tensor,
        init_turns: Optional[torch.Tensor] = None,
        noise_scale: float = 1.0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        source_f0_sr: Optional[torch.Tensor] = None,
        source_noise: Optional[torch.Tensor] = None,
        aperiodicity: Optional[torch.Tensor] = None,
        tension: Optional[torch.Tensor] = None,
        target_wave: Optional[torch.Tensor] = None,
        return_v4_aux: bool = False,
        *,
        reduce_artifacts: Optional[bool] = None,
    ):
        """
        Synthesize 48 kHz waveform from bottleneck content, prosody controls, and speaker ID.
        """
        c = self.config
        B, T, _ = z_content.shape
        samples = T * c.hop_in

        # Fuse content, prosody, optional v4 aperiodicity/tension, and speaker timbre prototypes
        prosody, g_sil = self.build_prosody_features(f0_100hz, vuv_conf, energy_db, hf_energy_db)
        proj_in = self.content_up(z_content) + self.prosody_proj(prosody)
        if c.use_v4_vocoder:
            if aperiodicity is None:
                aper_t = torch.zeros_like(f0_100hz)
            else:
                aper_t = aperiodicity.to(device=z_content.device, dtype=z_content.dtype)
            if tension is None:
                tens_t = torch.zeros_like(f0_100hz)
            else:
                tens_t = tension.to(device=z_content.device, dtype=z_content.dtype)
            v4_cue = torch.stack([aper_t, tens_t], dim=-1).to(dtype=proj_in.dtype)
            proj_in = proj_in + self.v4_prosody_proj(v4_cue)
        base_feat = self.in_norm(proj_in)
        spk, local_timbre = self.timbre_bank(base_feat, sid, ref_timbre=ref_timbre)
        if self.training:
            local_timbre = F.dropout(local_timbre, p=0.10, training=True)
        h = (base_feat + local_timbre).transpose(1, 2)

        # 100 Hz temporal encoding
        for blk in self.enc_blocks:
            h = blk(h, spk)

        if c.use_v4_vocoder:
            audio, end_turns, v4_aux = self.fir_vocoder(
                h=h,
                spk=spk,
                f0_100hz=f0_100hz,
                vuv_conf=vuv_conf,
                energy_db=energy_db,
                g_sil=g_sil,
                silence_zero_db=c.v4_silence_zero_db,
                noise_scale=noise_scale,
                init_turns=init_turns,
                source_f0_sr=source_f0_sr,
                source_noise=source_noise,
                target_wave=target_wave,
                aperiodicity=aper_t,
                tension=tens_t,
            )
            if return_v4_aux:
                return audio, end_turns, v4_aux
            return audio, end_turns

        T_stft = samples // c.hop_dec + 1
        h2 = F.interpolate(h, size=T_stft, mode="linear", align_corners=False)
        for blk in self.dec_1d_blocks:
            h2 = blk(h2, spk)

        if reduce_artifacts is None:
            reduce_artifacts = True
        apply_artifact_controls = bool(reduce_artifacts) and (not self.training)

        # Generate source excitations and analyze them in the synthesis STFT domain (v1-v3 path)
        harm_wav, noise_wav, end_turns = self.source_gen(
            f0_100hz, vuv_conf, g_sil,
            init_turns=init_turns, source_f0_sr=source_f0_sr, source_noise=source_noise,
        )

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            harm_stft = self._stft(harm_wav.reshape(B * 2, samples)).view(B, 2, self.n_bins_dec, T_stft)
            noise_stft = self._stft(noise_wav.reshape(B * 3, samples)).view(B, 3, self.n_bins_dec, T_stft)
            src_mag = torch.cat(
                [
                    torch.log(harm_stft.abs().clamp_min(1e-5)),
                    torch.log(noise_stft[:, :1].abs().clamp_min(1e-5)),
                ],
                dim=1,
            )
            src_mag_ds = F.interpolate(src_mag, size=(c.erb_2d_bins, T_stft), mode="bilinear", align_corners=False)

        # 2D frequency-coordinate spectral refinement
        coords = self.freq_coords.expand(B, -1, -1, T_stft).to(h2.dtype)
        f2d = self.latent_to_2d(h2).view(B, -1, c.erb_2d_bins, T_stft)
        src_in = src_mag_ds
        src_drop_p = float(getattr(self, "_ft_src_mag_drop_prob", 0.0))
        if self.training and src_drop_p > 0.0:
            # During single-speaker fine-tuning, mask or frequency-blur harmonic stripes in src_mag_ds
            # on a subset of batch items so Spec2D cannot infer source gender from input F0 spacing.
            drop_mask = (torch.rand(B, 1, 1, 1, device=src_in.device) < src_drop_p)
            harm_ch = src_in[:, :2]
            harm_mean = harm_ch.mean(dim=2, keepdim=True).expand_as(harm_ch)
            harm_clean = torch.where(drop_mask, harm_mean, harm_ch)
            src_in = torch.cat([harm_clean, src_in[:, 2:]], dim=1)
        f2d = f2d + self.src_to_2d(torch.cat([src_in.to(h2.dtype), coords], dim=1))
        for blk2d in self.spec_2d_blocks:
            f2d = blk2d(f2d, spk)

        # Combine 1D global envelope + 2D local formant/harmonic detail in 256 ERB bands
        out_1d = self.head_1d(h2).view(B, self.n_out_ch, c.n_erb_bands, T_stft)
        out_2d = F.interpolate(self.head_2d(f2d), size=(c.n_erb_bands, T_stft), mode="bilinear", align_corners=False)
        params_erb = (out_1d + out_2d).float()

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            g_sil_stft = F.interpolate(g_sil.unsqueeze(1).float(), size=T_stft, mode="linear", align_corners=False)

            h_log_erb = params_erb[:, 0:2].clamp(-12.0, 4.5)
            if apply_artifact_controls:
                h_log_erb = stabilize_harmonic_log_envelope(h_log_erb, f0_100hz, self.erb_out_hz)
            h_dph_erb = torch.tanh(params_erb[:, 2:4]) * math.pi
            h_log_lin = torch.einsum("bcet,ef->bcft", h_log_erb, self.W_erb)
            h_ph_lin = (
                torch.einsum("bcet,ef->bcft", h_log_erb, self.W_minphase)
                + torch.einsum("bcet,ef->bcft", h_dph_erb, self.W_erb)
            )
            h_filt = torch.polar(torch.exp(h_log_lin), h_ph_lin)
            spec_harm = (harm_stft * h_filt).sum(dim=1)

            n_params = params_erb[:, 4:13].view(B, 3, 3, c.n_erb_bands, T_stft)
            n_log_lin = torch.einsum("bcet,ef->bcft", n_params[:, :, 0].clamp(-12.0, 4.5), self.W_erb)
            n_re = torch.einsum("bcet,ef->bcft", n_params[:, :, 1], self.W_erb)
            n_im = torch.einsum("bcet,ef->bcft", n_params[:, :, 2], self.W_erb)
            n_norm = torch.sqrt(n_re * n_re + n_im * n_im + 1e-6)
            n_mag = torch.exp(n_log_lin)
            n_filt = torch.complex(n_mag * (n_re / n_norm), n_mag * (n_im / n_norm))
            spec_noise = (noise_stft * n_filt).sum(dim=1) * float(noise_scale)

            if apply_artifact_controls:
                frequency = torch.arange(self.n_bins_dec, device=h.device, dtype=torch.float32)
                frequency = frequency.view(1, -1, 1) * (c.sample_rate / c.n_fft_dec)
                harmonic_gain, noise_gain = synthesis_artifact_gains(
                    f0_100hz, vuv_conf, frequency, T_stft, c.sample_rate / 2
                )
                spec_harm = spec_harm * harmonic_gain
                spec_noise = taper_excess_upper_noise(
                    spec_noise * noise_gain, vuv_conf, frequency
                )
                shifted_harmonic = self._shifted_harmonic_synthesis(
                    harm_wav, h_filt * (harmonic_gain * g_sil_stft).unsqueeze(1)
                )
                spec_harm = 0.5 * spec_harm

            if c.use_spec_res:
                res_re = torch.einsum("bet,ef->bft", torch.tanh(params_erb[:, 13]) * 0.4, self.W_erb)
                res_im = torch.einsum("bet,ef->bft", torch.tanh(params_erb[:, 14]) * 0.4, self.W_erb)
                spec_res = torch.complex(res_re, res_im)
                spec_total = (spec_harm + spec_noise + spec_res) * g_sil_stft
            else:
                spec_total = (spec_harm + spec_noise) * g_sil_stft

            audio = self._istft(spec_total, length=samples)
            if apply_artifact_controls:
                audio = audio + 0.5 * shifted_harmonic
            sil_sr = F.interpolate(g_sil.unsqueeze(1).float(), size=samples, mode="linear", align_corners=False).squeeze(1)
            limited = soft_headroom_limit(audio, knee=0.85, ceiling=0.995) if c.use_soft_limiter else torch.tanh(audio)
            audio = (limited * sil_sr).unsqueeze(1)

        return audio, end_turns

    def forward(
        self,
        content_100hz: torch.Tensor,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
        energy_db: torch.Tensor,
        hf_energy_db: torch.Tensor,
        sid: torch.Tensor,
        init_turns: Optional[torch.Tensor] = None,
        return_bottleneck: bool = False,
        noise_scale: float = 1.0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        source_f0_sr: Optional[torch.Tensor] = None,
        source_noise: Optional[torch.Tensor] = None,
        aperiodicity: Optional[torch.Tensor] = None,
        tension: Optional[torch.Tensor] = None,
        target_wave: Optional[torch.Tensor] = None,
        return_v4_aux: bool = False,
        *,
        reduce_artifacts: Optional[bool] = None,
    ):
        """
        Full forward pass from 100 Hz ContentVec and prosody controls to 48 kHz audio.
        """
        z_content = self.encode_content(content_100hz)
        dec_out = self.decode_from_content(
            z_content,
            f0_100hz,
            vuv_conf,
            energy_db,
            hf_energy_db,
            sid,
            init_turns=init_turns,
            source_f0_sr=source_f0_sr,
            source_noise=source_noise,
            aperiodicity=aperiodicity,
            tension=tension,
            target_wave=target_wave,
            return_v4_aux=return_v4_aux,
            noise_scale=noise_scale,
            reduce_artifacts=reduce_artifacts,
            ref_timbre=ref_timbre,
        )
        if return_v4_aux and self.config.use_v4_vocoder:
            audio, end_turns, v4_aux = dec_out
            if return_bottleneck:
                return audio, z_content, end_turns, v4_aux
            return audio, v4_aux
        audio, end_turns = dec_out
        if return_bottleneck:
            return audio, z_content, end_turns
        return audio

    @torch.no_grad()
    def inject_reference_timbre(
        self, global_emb: torch.Tensor, proto_values: torch.Tensor, sid: int = 0
    ) -> "HSVCGenerator":
        """
        Write a one-shot ``(global_emb, proto_values)`` pair into speaker slot ``sid``.

        Enables zero-overhead real-time streaming (no encoder needed at runtime) and
        instant warm-starting for rapid single-speaker fine-tuning.
        """
        g = global_emb.detach().reshape(-1).to(
            device=self.timbre_bank.global_emb.weight.device,
            dtype=self.timbre_bank.global_emb.weight.dtype,
        )
        p = proto_values.detach().reshape(-1).to(
            device=self.timbre_bank.proto_values.weight.device,
            dtype=self.timbre_bank.proto_values.weight.dtype,
        )
        self.timbre_bank.global_emb.weight[sid].copy_(g)
        self.timbre_bank.proto_values.weight[sid].copy_(p)
        return self

    def adapt_sample_rate(self, target_sr: int) -> "HSVCGenerator":
        """
        Adapt this HSVCGenerator in-place to a new output sampling rate (e.g. 24k, 32k, 40k, 44.1k, 48k).

        All learned weights remain 100% intact; only the non-learnable DSP synthesis buffers
        (source generator, Hann window, and prefix-sliced physical-Hz ERB / minimum-phase bases)
        are updated to match ``target_sr`` with exact constant-Hz bin spacing.

        Args:
            target_sr (int): Desired sampling rate in Hz (16000 <= target_sr <= ref_sample_rate).

        Returns:
            HSVCGenerator: ``self``, adapted in-place on its current device.
        """
        target_sr = int(target_sr)
        if target_sr == self.config.sample_rate:
            return self
        device = next(self.parameters()).device
        params = HSVCConfig.stft_params_for_sr(target_sr, ref_sr=self.config.ref_sample_rate)
        self.config.sample_rate = params["sample_rate"]
        self.config.hop_in = params["hop_in"]
        self.config.hop_dec = params["hop_dec"]
        self.config.win_dec = params["win_dec"]
        self.config.n_fft_dec = params["n_fft_dec"]
        self.n_bins_dec = params["n_fft_dec"] // 2 + 1

        if self.config.use_v4_vocoder:
            self.fir_vocoder.adapt_sample_rate(self.config.sample_rate, self.config.hop_in)
            return self

        self.source_gen = BandlimitedSourceGenerator(
            self.config.sample_rate,
            self.config.hop_in,
            nyquist_ratio=self.config.nyquist_ratio,
            ref_sample_rate=self.config.ref_sample_rate,
        ).to(device)
        self.stft_window = torch.hann_window(self.config.win_dec, device=device)

        ref_win = int(round(self.config.ref_sample_rate / 200.0)) * 4
        W_erb_ref, W_phase_ref = build_erb_interpolation_matrix(
            self.config.n_erb_bands, 2048, ref_win, self.config.ref_sample_rate
        )
        self.W_erb = W_erb_ref[:, : self.n_bins_dec].contiguous().to(device)
        self.W_minphase = W_phase_ref[:, : self.n_bins_dec].contiguous().to(device)
        return self

    def export_package(
        self,
        path: str,
        speaker_map: Optional[dict] = None,
        fp16: bool = False,
        metadata: Optional[dict] = None,
    ):
        """
        Export a self-contained inference/fine-tuning HSVC checkpoint package (.pth).

        Args:
            path (str): Output file path for the ``.pth`` package.
            speaker_map (Optional[dict]): Mapping from speaker names to integer IDs.
            fp16 (bool): If True, store floating-point weights in float16 (~39 MB vs ~78 MB FP32).
            metadata (Optional[dict]): Optional Applio metadata fields (epoch, step, model_name, etc.).
        """
        weights = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu()
            if fp16 and t.is_floating_point():
                t = t.half()
            weights[k] = t
        sr_label = "44.1k" if self.config.sample_rate == 44100 else f"{self.config.sample_rate // 1000}k"
        pkg = {
            "architecture": "hsvc",
            "version": "v1",
            "f0": 1,
            "sr": sr_label,
            "vocoder": "HSVC",
            "embedder_model": self.config.embedder_model,
            "speakers_id": len(speaker_map) if speaker_map else self.config.num_speakers,
            "config": self.config.to_dict(),
            "speaker_map": speaker_map or {},
            "weight": weights,
        }
        if metadata:
            for mk, mv in metadata.items():
                if mk not in ("weight", "config", "architecture", "vocoder") and mv is not None:
                    pkg[mk] = mv
        torch.save(pkg, path)

    @classmethod
    def from_checkpoint_dict(
        cls, pkg: dict, device: str = "cpu", target_sr: Optional[int] = None
    ) -> Tuple["HSVCGenerator", dict]:
        """
        Instantiate an eval-mode HSVCGenerator directly from an in-memory checkpoint dict.

        Args:
            pkg (dict): Checkpoint dictionary containing ``config`` and ``weight``.
            device (str): Target PyTorch device (e.g. ``"cpu"`` or ``"cuda"``).
            target_sr (Optional[int]): Optional target sampling rate to adapt the model to on load.

        Returns:
            Tuple[HSVCGenerator, dict]: Loaded model in eval mode and its ``speaker_map``.
        """
        cfg = HSVCConfig.from_dict(pkg["config"])
        if "embedder_model" not in pkg["config"] and pkg.get("embedder_model"):
            cfg.embedder_model = str(pkg["embedder_model"])
        model = cls(cfg)
        state = {k: v.float() if v.is_floating_point() else v for k, v in pkg["weight"].items()}
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        if target_sr is not None and int(target_sr) != model.config.sample_rate:
            model.adapt_sample_rate(int(target_sr))
        return model, pkg.get("speaker_map", {})

    @classmethod
    def from_package(
        cls, path: str, device: str = "cpu", target_sr: Optional[int] = None
    ) -> Tuple["HSVCGenerator", dict]:
        """
        Load an HSVCGenerator from a saved ``.pth`` package file on disk.

        Args:
            path (str): Path to the HSVC ``.pth`` file.
            device (str): Target PyTorch device.
            target_sr (Optional[int]): Optional target sampling rate to adapt the model to on load.

        Returns:
            Tuple[HSVCGenerator, dict]: Loaded model in eval mode and its ``speaker_map``.
        """
        pkg = torch.load(path, map_location="cpu", weights_only=True)
        return cls.from_checkpoint_dict(pkg, device=device, target_sr=target_sr)

    @classmethod
    def upgrade_from_package(
        cls,
        path: str,
        v4_overrides: Optional[dict] = None,
        device: str = "cpu",
        target_sr: Optional[int] = None,
    ) -> Tuple["HSVCGenerator", dict, list]:
        """Warm-start an HSVC-v4 Linear Block-FIR generator from a pretrained HSVC v2/v3 package.

        All shared content bottleneck, prosody frontend, NeuralTimbreBank, and 100 Hz acoustic
        encoder weights load identically; the HSVC-v4 Block-FIR decoder and aperiodicity/tension
        projection initialize cleanly.

        Returns:
            Tuple of ``(model, speaker_map, new_param_names)``.
        """
        pkg = torch.load(path, map_location="cpu", weights_only=True)
        cfg_dict = dict(pkg["config"])
        cfg_dict["use_v4_vocoder"] = True
        cfg_dict.setdefault("silence_thresh_db", -72.0)
        cfg_dict.setdefault("silence_slope_db", 4.5)
        if v4_overrides:
            for k, v in v4_overrides.items():
                if k in HSVCConfig.__dataclass_fields__ and (
                    k.startswith("v4_")
                    or k in ("use_v4_vocoder", "silence_thresh_db", "silence_slope_db")
                ):
                    cfg_dict[k] = v
        cfg = HSVCConfig.from_dict(cfg_dict)
        model = cls(cfg)
        state = {k: v.float() if v.is_floating_point() else v for k, v in pkg["weight"].items()}
        incompatible = model.load_state_dict(state, strict=False)
        allowed_legacy_prefixes = (
            "source_gen.",
            "dec_1d_blocks.",
            "latent_to_2d.",
            "src_to_2d.",
            "spec_2d_blocks.",
            "head_1d.",
            "head_2d.",
        )
        unexpected = [
            k for k in incompatible.unexpected_keys if not k.startswith(allowed_legacy_prefixes)
        ]
        if unexpected:
            raise RuntimeError(f"Unexpected keys when upgrading to HSVC-v4 ({cfg.vocoder_backend}): {unexpected}")
        new_keys = list(incompatible.missing_keys)
        model = model.to(device).eval()
        if target_sr is not None and int(target_sr) != model.config.sample_rate:
            model.adapt_sample_rate(int(target_sr))
        return model, pkg.get("speaker_map", {}), new_keys
