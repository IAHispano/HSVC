"""Real-time low-latency phase-continuous streaming engines for HSVC.

Provides two streaming engines:
  - ``HSVCStreamer``: Bounded-context overlap-add sliding-window streamer (works on all HSVC models).
  - ``StatefulHSVCStreamer``: True per-layer ring-buffer causal/exact-lookahead Conv1d/Conv2d +
    OLA STFT/iSTFT streamer for V5 (``spec_2d_causal_norm=True``). Preserves the full 1.78 s
    causal dilated receptive field, achieves ~3.5x faster CPU streaming (true real-time 48 kHz
    on 4 CPU threads) and -28% VRAM on GPU, supports chunks down to 10-20 ms, and stays within
    <= 47.5 ms architectural lookahead.
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvc.vc.model import HSVCGenerator
from hsvc.vocoder.source import bandlimited_pulse, clean_source_f0, upsample_source_f0
from hsvc.vocoder.spectral import soft_headroom_limit, synthesis_artifact_gains, taper_excess_upper_noise


class HSVCStreamer:
    """
    Bounded-context, phase-continuous overlap-add streaming wrapper for HSVCGenerator.

    Keeps harmonic phase and white-noise excitation aligned in overlapping windows.
    Applies a short raised-cosine crossfade to blend the remaining differences from
    bounded context.

    Args:
        model (HSVCGenerator): Loaded HSVC generator in eval mode.
        context_frames (int): Past context window in 10 ms frames (default: 60 = 600 ms).
        lookahead_frames (int): Future lookahead in 10 ms frames (default: 2 = 20 ms).
        crossfade_samples (int): Raised-cosine boundary crossfade length in samples (default: 240 = 5 ms).
        device (Optional[str]): Compute device (defaults to the model's current device).
    """

    def __init__(
        self,
        model: HSVCGenerator,
        context_frames: int = 60,
        lookahead_frames: int = 2,
        crossfade_samples: int = 240,
        device: Optional[str] = None,
    ):
        self.model = model.eval()
        self.device = device or str(next(model.parameters()).device)
        self.hop_in = model.config.hop_in
        self.sample_rate = model.config.sample_rate
        self.context_frames = context_frames
        self.lookahead_frames = lookahead_frames
        self.crossfade_samples = crossfade_samples

        fade = np.linspace(0.0, 1.0, crossfade_samples, dtype=np.float32)
        self.fade_in = 0.5 * (1.0 - np.cos(np.pi * fade))
        self.fade_out = 1.0 - self.fade_in

        self.reset()

    def reset(self):
        """Reset streaming phase, incremental context history, and overlap-add tail buffers."""
        self._running_turns = 0.0
        self._prev_tail = None
        self._rt_prev_last_sample = None
        self._rt_init_turns = torch.zeros((1, 1), dtype=torch.float64, device=self.device)
        self._rt_noise = torch.empty((1, 0), dtype=torch.float32, device=self.device)
        self._rt_ctx = None  # tuple of (c, f0, vc, e, hf) tensors [1, T_ctx, ...]
        self._rt_total_emitted = 0

    @torch.inference_mode()
    def stream_chunk(
        self,
        content_chunk: np.ndarray,
        f0_chunk: np.ndarray,
        vuv_chunk: np.ndarray,
        energy_chunk: np.ndarray,
        hf_energy_chunk: np.ndarray,
        sid: int = 0,
        noise_scale: float = 1.0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        reduce_artifacts: Optional[bool] = None,
    ) -> np.ndarray:
        """Incrementally synthesize one live 100 Hz feature chunk (supports fixed-speaker & one-shot)."""
        T_new = int(len(f0_chunk))
        if T_new == 0:
            return np.zeros(0, dtype=np.float32)

        c_new = torch.from_numpy(content_chunk.astype(np.float32)).unsqueeze(0).to(self.device)
        f0_new = torch.from_numpy(f0_chunk.astype(np.float32)).unsqueeze(0).to(self.device)
        vc_new = torch.from_numpy(vuv_chunk.astype(np.float32)).unsqueeze(0).to(self.device)
        e_new = torch.from_numpy(energy_chunk.astype(np.float32)).unsqueeze(0).to(self.device)
        hf_new = torch.from_numpy(hf_energy_chunk.astype(np.float32)).unsqueeze(0).to(self.device)

        if self._rt_ctx is None:
            c_win, f0_win, vc_win, e_win, hf_win = c_new, f0_new, vc_new, e_new, hf_new
            past_len = 0
        else:
            pc, pf0, pvc, pe, phf = self._rt_ctx
            past_len = int(pf0.shape[1])
            c_win = torch.cat((pc, c_new), dim=1)
            f0_win = torch.cat((pf0, f0_new), dim=1)
            vc_win = torch.cat((pvc, vc_new), dim=1)
            e_win = torch.cat((pe, e_new), dim=1)
            hf_win = torch.cat((phf, hf_new), dim=1)

        T_win = int(f0_win.shape[1])
        # Guard reflect-padding inside torch.stft when the very first chunk is <= 20 ms
        # (win_samples <= n_fft_dec // 2) by left-padding silent frames and cropping them out.
        n_fft_half = int(getattr(self.model.config, "n_fft_dec", 2048)) // 2
        pad_lead_frames = 0
        if T_win * self.hop_in <= n_fft_half:
            min_frames = (n_fft_half // self.hop_in) + 1
            pad_lead_frames = max(0, min_frames - T_win)
            if pad_lead_frames > 0:
                c_win = torch.cat((c_win[:, :1].expand(-1, pad_lead_frames, -1), c_win), dim=1)
                f0_win = torch.cat((torch.zeros((1, pad_lead_frames), device=self.device, dtype=f0_win.dtype), f0_win), dim=1)
                vc_win = torch.cat((torch.zeros((1, pad_lead_frames), device=self.device, dtype=vc_win.dtype), vc_win), dim=1)
                e_win = torch.cat((torch.full((1, pad_lead_frames), -100.0, device=self.device, dtype=e_win.dtype), e_win), dim=1)
                hf_win = torch.cat((torch.full((1, pad_lead_frames), -100.0, device=self.device, dtype=hf_win.dtype), hf_win), dim=1)
                T_win = int(f0_win.shape[1])
        win_samples = T_win * self.hop_in
        clean_f0 = clean_source_f0(f0_win)
        source_f0_sr = upsample_source_f0(clean_f0, self.hop_in)

        new_noise_n = win_samples - int(self._rt_noise.shape[-1])
        if new_noise_n > 0:
            extra = torch.randn(1, new_noise_n, dtype=torch.float32, device=self.device)
            self._rt_noise = torch.cat((self._rt_noise, extra), dim=-1)

        sid_t = torch.tensor([int(sid)], dtype=torch.long, device=self.device)
        extra_kwargs = {"reduce_artifacts": reduce_artifacts} if reduce_artifacts is not None else {}
        wav_win = self.model(
            c_win,
            f0_win,
            vc_win,
            e_win,
            hf_win,
            sid_t,
            init_turns=self._rt_init_turns,
            source_f0_sr=source_f0_sr,
            source_noise=self._rt_noise[:, :win_samples],
            noise_scale=noise_scale,
            ref_timbre=ref_timbre,
            **extra_kwargs,
        )[0, 0].cpu().float().numpy()

        local_start = (past_len + pad_lead_frames) * self.hop_in
        local_end = (past_len + pad_lead_frames + T_new) * self.hop_in
        seg = wav_win[local_start:local_end].copy()

        # Phase-aligned boundary error decay: avoids comb-filtering / phase-shift notches
        # while cancelling any tiny finite-receptive-field step at the chunk boundary.
        if self._rt_prev_last_sample is not None and local_start > 0 and len(seg) > 0:
            err = float(self._rt_prev_last_sample - wav_win[local_start - 1])
            n_fade = min(self.crossfade_samples, len(seg))
            if n_fade == self.crossfade_samples:
                seg[:n_fade] = seg[:n_fade] + err * self.fade_out
            else:
                t = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
                seg[:n_fade] = seg[:n_fade] + err * (0.5 * (1.0 + np.cos(np.pi * t)))
        if len(seg) > 0:
            self._rt_prev_last_sample = float(seg[-1])

        # Drop any temporary lead-pad frames before storing real context history
        if pad_lead_frames > 0:
            c_win = c_win[:, pad_lead_frames:]
            f0_win = f0_win[:, pad_lead_frames:]
            vc_win = vc_win[:, pad_lead_frames:]
            e_win = e_win[:, pad_lead_frames:]
            hf_win = hf_win[:, pad_lead_frames:]
            source_f0_sr = source_f0_sr[:, pad_lead_frames * self.hop_in :]
            self._rt_noise = self._rt_noise[:, pad_lead_frames * self.hop_in :]
            T_win = int(f0_win.shape[1])

        # Trim ring buffer to context_frames and advance phase + noise timeline accordingly
        keep = min(T_win, self.context_frames)
        drop_frames = T_win - keep
        if drop_frames > 0:
            drop_samples = drop_frames * self.hop_in
            cycles = source_f0_sr[:, :drop_samples].sum(dim=1, keepdim=True, dtype=torch.float64)
            self._rt_init_turns = (self._rt_init_turns + cycles / float(self.sample_rate)).remainder(1.0)
            self._rt_noise = self._rt_noise[:, drop_samples:]
        self._rt_ctx = (
            c_win[:, drop_frames:].detach(),
            f0_win[:, drop_frames:].detach(),
            vc_win[:, drop_frames:].detach(),
            e_win[:, drop_frames:].detach(),
            hf_win[:, drop_frames:].detach(),
        )
        self._rt_total_emitted += T_new
        return np.clip(seg, -1.0, 1.0)

    @torch.inference_mode()
    def stream_full_features(
        self,
        content_100hz: np.ndarray,
        f0_100hz: np.ndarray,
        vuv_conf: np.ndarray,
        energy_db: np.ndarray,
        hf_energy_db: np.ndarray,
        sid: int,
        chunk_frames: int = 8,
        noise_scale: float = 1.0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        reduce_artifacts: Optional[bool] = None,
    ) -> np.ndarray:
        """Process a full 100 Hz feature sequence chunk-by-chunk with phase-continuous OLA."""
        T = len(f0_100hz)
        sid_t = torch.tensor([sid], dtype=torch.long, device=self.device)

        c_all = torch.from_numpy(content_100hz.astype(np.float32)).unsqueeze(0).to(self.device)
        f0_all = torch.from_numpy(f0_100hz.astype(np.float32)).unsqueeze(0).to(self.device)
        vc_all = torch.from_numpy(vuv_conf.astype(np.float32)).unsqueeze(0).to(self.device)
        e_all = torch.from_numpy(energy_db.astype(np.float32)).unsqueeze(0).to(self.device)
        hf_all = torch.from_numpy(hf_energy_db.astype(np.float32)).unsqueeze(0).to(self.device)

        clean_f0 = clean_source_f0(f0_all)
        init_turns = f0_all.new_zeros((1, 1), dtype=torch.float64)
        source_noise = f0_all.new_empty((1, 0))
        noise_start = 0

        artifact_options = {"reduce_artifacts": reduce_artifacts} if reduce_artifacts is not None else {}
        out_chunks = []
        prev_tail = None
        extra_tail_frames = 1

        for pos in range(0, T, chunk_frames):
            chunk_end = min(T, pos + chunk_frames)
            win_start = max(0, pos - self.context_frames)
            win_end = min(T, chunk_end + self.lookahead_frames + extra_tail_frames)

            # Include adjacent frame centers so interpolation agrees in overlapping windows.
            halo_start = max(0, win_start - 1)
            halo_end = min(T, win_end + 1)
            pitch = upsample_source_f0(clean_f0[:, halo_start:halo_end], self.hop_in)
            offset = (win_start - halo_start) * self.hop_in
            window_samples = (win_end - win_start) * self.hop_in
            source_f0_sr = pitch[:, offset : offset + window_samples]

            # Keep one noise timeline for overlapping windows. Draw only the
            # samples that enter the window, including its future context.
            source_noise = source_noise[:, (win_start - noise_start) * self.hop_in :]
            new_samples = window_samples - source_noise.shape[-1]
            if new_samples:
                new_noise = torch.randn(1, new_samples, dtype=torch.float32, device=self.device)
                source_noise = torch.cat((source_noise, new_noise), dim=-1)
            noise_start = win_start

            wav_win = self.model(
                c_all[:, win_start:win_end],
                f0_all[:, win_start:win_end],
                vc_all[:, win_start:win_end],
                e_all[:, win_start:win_end],
                hf_all[:, win_start:win_end],
                sid_t,
                init_turns=init_turns,
                source_f0_sr=source_f0_sr,
                source_noise=source_noise,
                noise_scale=noise_scale,
                ref_timbre=ref_timbre,
                **artifact_options,
            )[0, 0].cpu().float().numpy()

            next_start = max(0, chunk_end - self.context_frames)
            advance = (next_start - win_start) * self.hop_in
            if advance:
                cycles = source_f0_sr[:, :advance].sum(dim=1, keepdim=True, dtype=torch.float64)
                init_turns = (init_turns + cycles / self.sample_rate).remainder(1.0)

            local_start = (pos - win_start) * self.hop_in
            local_end = (chunk_end - win_start) * self.hop_in
            seg = wav_win[local_start:local_end].copy()
            next_tail = wav_win[local_end : local_end + self.crossfade_samples].copy()

            if prev_tail is not None and len(prev_tail) == self.crossfade_samples and len(seg) >= self.crossfade_samples:
                seg[: self.crossfade_samples] = (
                    prev_tail * self.fade_out + seg[: self.crossfade_samples] * self.fade_in
                )
            out_chunks.append(seg)
            prev_tail = next_tail if len(next_tail) == self.crossfade_samples else None

        return np.clip(np.concatenate(out_chunks), -1.0, 1.0)


class _ExactConv1dCache:
    """Per-layer ring-buffer ConvNeXt-FiLM cache preserving full causal RF & exact 1-frame lookahead."""

    def __init__(self, blk: nn.Module, device: str, dtype: torch.dtype, exact_lookahead: bool = True):
        self.blk = blk
        self.pad_left = int(blk.pad_left)
        self.pad_right = int(blk.pad_right)
        self.exact_la = bool(exact_lookahead and self.pad_right > 0)
        self.hist_len = self.pad_left + (self.pad_right if self.exact_la else 0)
        self.dim = int(blk.dwconv.in_channels)
        self.buf = torch.zeros((1, self.dim, self.hist_len), device=device, dtype=dtype)

    def reset(self) -> None:
        self.buf = torch.zeros_like(self.buf)

    def step(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        T = x.shape[-1]
        cat = torch.cat((self.buf, x), dim=-1)
        self.buf = cat[:, :, -self.hist_len :].detach()
        if self.exact_la:
            h = self.blk.dwconv(cat).transpose(1, 2)
            x_skip = cat[:, :, self.pad_left : self.pad_left + T]
        else:
            if self.pad_right > 0:
                cat = F.pad(cat, (0, self.pad_right))
            h = self.blk.dwconv(cat).transpose(1, 2)
            x_skip = x

        h = self.blk.norm(h)
        h = h * (1.0 + scale) + shift
        a, b = self.blk.pw1(h).chunk(2, dim=-1)
        h = self.blk.pw2(F.silu(a) * b).transpose(1, 2)
        return x_skip + self.blk.gamma * h


class _ExactSpec2dCache:
    """Per-layer ring-buffer FreqCoordSpectralBlock cache supporting exact 1-frame lookahead."""

    def __init__(self, blk: nn.Module, n_freq: int, device: str, dtype: torch.dtype, exact_lookahead: bool = True):
        self.blk = blk
        self.pad_f = int(blk.pad_f)
        self.pad_t_left = int(blk.pad_t_left)
        self.pad_t_right = int(blk.pad_t_right)
        self.exact_la = bool(exact_lookahead and self.pad_t_right > 0)
        self.hist_len = self.pad_t_left + (self.pad_t_right if self.exact_la else 0)
        self.ch = int(blk.dw.in_channels)
        self.buf = torch.zeros((1, self.ch, n_freq, self.hist_len), device=device, dtype=dtype)

    def reset(self) -> None:
        self.buf = torch.zeros_like(self.buf)

    def step(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        T = x.shape[-1]
        cat = torch.cat((self.buf, x), dim=-1)
        self.buf = cat[:, :, :, -self.hist_len :].detach()
        if self.exact_la:
            h_in = F.pad(cat, (0, 0, self.pad_f, self.pad_f))
            x_skip = cat[:, :, :, self.pad_t_left : self.pad_t_left + T]
        else:
            h_in = F.pad(cat, (0, self.pad_t_right, self.pad_f, self.pad_f))
            x_skip = x

        h = self.blk.norm(self.blk.dw(h_in))
        h = h * (1.0 + scale) + shift
        a, b = self.blk.pw1(h).chunk(2, dim=1)
        h = self.blk.pw2(F.silu(a) * b)
        return x_skip + self.blk.gamma * h


class _DelayFIFO:
    """Fixed-length causal delay buffer along the last dimension."""

    def __init__(self, delay: int):
        self.delay = max(0, int(delay))
        self.buf: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.buf = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if self.delay <= 0:
            return x
        if self.buf is None:
            shape = list(x.shape)
            shape[-1] = self.delay
            self.buf = torch.zeros(shape, device=x.device, dtype=x.dtype)
        cat = torch.cat((self.buf, x), dim=-1)
        self.buf = cat[..., -self.delay :].detach()
        return cat[..., : x.shape[-1]]


class StatefulHSVCStreamer:
    """True Ring-Buffer Stateful HSVC Streamer (O(chunk_len) compute, <= 47.5 ms exact lookahead).

    Replaces sliding-window recomputation with per-layer causal/exact-lookahead Conv1d/Conv2d
    ring buffers, halo-buffered harmonic source generation, cached per-speaker FiLM vectors,
    and exact overlap-add STFT/iSTFT + sample-aligned half-hop polar synthesis.

    Requires a V5 causal-norm generator (``model.config.spec_2d_causal_norm == True``).
    Works at any HSVC sample rate (16–48 kHz) and any chunk size down to 10–20 ms.
    """

    def __init__(
        self,
        model: HSVCGenerator,
        sid: int = 0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        device: Optional[str] = None,
    ):
        if not getattr(model.config, "spec_2d_causal_norm", False):
            raise ValueError(
                "StatefulHSVCStreamer requires a causal-norm HSVC model (spec_2d_causal_norm=True). "
                "Use HSVCStreamer for legacy global-GroupNorm checkpoints."
            )
        self.model = model.eval()
        self.c = model.config
        self.device = device or str(next(model.parameters()).device)
        self.dtype = next(model.parameters()).dtype

        self.sample_rate = int(self.c.sample_rate)
        self.hop_in = int(self.c.hop_in)
        self.hop_dec = int(self.c.hop_dec)
        self.win_dec = int(self.c.win_dec)
        self.n_fft = int(self.c.n_fft_dec)
        self.n_bins = self.n_fft // 2 + 1
        self.pad_stft = (self.n_fft - self.win_dec) // 2
        self.pad_stft_r = self.n_fft - self.win_dec - self.pad_stft

        win = torch.hann_window(self.win_dec, device=self.device, dtype=torch.float32)
        self.win_dec_t = win
        n_hops = max(1, self.win_dec // self.hop_dec)
        ola_norm = torch.zeros(self.hop_dec, device=self.device, dtype=torch.float32)
        for k in range(n_hops):
            ola_norm = ola_norm + win[k * self.hop_dec : (k + 1) * self.hop_dec].square()
        self.ola_norm = ola_norm.clamp_min(1e-6)
        self._n_ola_hops = n_hops

        self.enc_caches = [_ExactConv1dCache(b, self.device, self.dtype, exact_lookahead=True) for b in model.enc_blocks]
        self.dec_caches = [_ExactConv1dCache(b, self.device, self.dtype, exact_lookahead=True) for b in model.dec_1d_blocks]
        self.spec_caches = [_ExactSpec2dCache(b, self.c.erb_2d_bins, self.device, self.dtype, exact_lookahead=True) for b in model.spec_2d_blocks]

        self.enc_delay_200 = sum(c.pad_right for c in self.enc_caches if c.exact_la) * 2
        self.interp_delay_200 = 1
        self.dec_delay_200 = sum(c.pad_right for c in self.dec_caches if c.exact_la)
        self.h2_delay_200 = self.enc_delay_200 + self.interp_delay_200 + self.dec_delay_200
        self.spec_delay_200 = sum(c.pad_t_right for c in self.spec_caches if c.exact_la)
        self.total_neural_delay_200 = self.h2_delay_200 + self.spec_delay_200
        self.src_halo_delay_200 = 2
        self.stft_analysis_delay_200 = 1
        self.src_stft_delay_200 = self.src_halo_delay_200 + self.stft_analysis_delay_200

        self.half_offset = self.hop_dec // 2
        self.stft_hist_len = self.win_dec - self.hop_dec
        self.base_delay_samples = (self.total_neural_delay_200 - self.stft_analysis_delay_200) * self.hop_dec + self.stft_hist_len
        self.ra_delay_samples = self.base_delay_samples + self.half_offset

        self.freq_vec = torch.arange(self.n_bins, device=self.device, dtype=torch.float32).view(1, -1, 1) * (
            float(self.sample_rate) / float(self.n_fft)
        )
        self.set_speaker(sid, ref_timbre=ref_timbre)
        self.reset()

    def latency_samples(self, reduce_artifacts: bool = True) -> int:
        """Return exact algorithmic lookahead delay in output samples."""
        return self.ra_delay_samples if reduce_artifacts else self.base_delay_samples

    @torch.inference_mode()
    def set_speaker(self, sid: int = 0, ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> None:
        """Cache global speaker FiLM projections once across all ConvNeXt and Spec2D blocks."""
        self.sid = int(sid)
        self.sid_t = torch.tensor([self.sid], dtype=torch.long, device=self.device)
        self.ref_timbre = ref_timbre
        spk = (
            ref_timbre[0].to(device=self.device, dtype=self.dtype)
            if ref_timbre is not None
            else self.model.timbre_bank.global_emb(self.sid_t).to(dtype=self.dtype)
        )
        if spk.dim() == 1:
            spk = spk.unsqueeze(0)
        self.spk = spk
        self.enc_films = [b.film(spk).unsqueeze(1).chunk(2, dim=-1) for b in self.model.enc_blocks]
        self.dec_films = [b.film(spk).unsqueeze(1).chunk(2, dim=-1) for b in self.model.dec_1d_blocks]
        self.spec_films = [b.film(spk).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1) for b in self.model.spec_2d_blocks]

    def reset(self) -> None:
        """Clear all Conv1d/Conv2d ring buffers, alignment FIFOs, phase accumulators, and OLA tails."""
        for c in self.enc_caches:
            c.reset()
        for c in self.dec_caches:
            c.reset()
        for c in self.spec_caches:
            c.reset()
        self.src2d_buf = torch.zeros(
            (1, self.model.src_to_2d.in_channels, self.c.erb_2d_bins, 2),
            device=self.device,
            dtype=self.dtype,
        )
        self.init_turns = torch.zeros((1, 1), dtype=torch.float64, device=self.device)
        self.prev_f0_norm: Optional[torch.Tensor] = None
        self.prev_e_norm: Optional[torch.Tensor] = None
        self.prev_h100: Optional[torch.Tensor] = None
        self.prev_g_sil: Optional[torch.Tensor] = None
        self.prev_vuv_raw: Optional[torch.Tensor] = None
        self._last_content: Optional[np.ndarray] = None

        self.src_f0_hist = torch.zeros((1, 2), device=self.device, dtype=torch.float32)
        self.src_vuv_hist = torch.zeros((1, 2), device=self.device, dtype=torch.float32)
        self.src_gsil_hist = torch.zeros((1, 2), device=self.device, dtype=torch.float32)
        self.src_noise_fifo = _DelayFIFO(self.hop_in)

        self.fifo_src_mag = _DelayFIFO(self.h2_delay_200 - 1 - self.src_stft_delay_200)
        self.fifo_out_1d = _DelayFIFO(self.spec_delay_200)
        self.fifo_harm_stft = _DelayFIFO(self.total_neural_delay_200 - self.src_stft_delay_200)
        self.fifo_noise_stft = _DelayFIFO(self.total_neural_delay_200 - self.src_stft_delay_200)
        self.fifo_g_sil_stft = _DelayFIFO(self.total_neural_delay_200 - 1)
        self.fifo_vuv_200 = _DelayFIFO(self.total_neural_delay_200 - 1)
        self.fifo_f0_200 = _DelayFIFO(self.total_neural_delay_200)
        self.fifo_bb_200 = _DelayFIFO(self.total_neural_delay_200)

        self.fifo_harm_wav_late = _DelayFIFO(
            (self.total_neural_delay_200 - self.src_stft_delay_200) * self.hop_dec + self.half_offset
        )
        self.fifo_audio_main = _DelayFIFO(self.half_offset)
        self.fifo_sil_sr_base = _DelayFIFO(self.base_delay_samples - self.hop_in)
        self.fifo_sil_sr_ra = _DelayFIFO(self.ra_delay_samples - self.hop_in)

        self.harm_hist = torch.zeros((1, 2, self.stft_hist_len), device=self.device, dtype=torch.float32)
        self.noise_hist = torch.zeros((1, 3, self.stft_hist_len), device=self.device, dtype=torch.float32)
        self.harm_shift_hist = torch.zeros((1, 2, self.stft_hist_len), device=self.device, dtype=torch.float32)
        self.ola_buf = torch.zeros((1, self.win_dec), device=self.device, dtype=torch.float32)
        self.ola_shift_buf = torch.zeros((1, self.win_dec), device=self.device, dtype=torch.float32)
        self.prev_h_filt: Optional[torch.Tensor] = None
        self.h_env_hist: Optional[torch.Tensor] = None

    def _streaming_stft(self, wav_cat: torch.Tensor) -> torch.Tensor:
        frames = wav_cat.unfold(-1, self.win_dec, self.hop_dec)
        windowed = frames * self.win_dec_t
        padded = F.pad(windowed, (self.pad_stft, self.pad_stft_r))
        return torch.fft.rfft(padded, n=self.n_fft, dim=-1).transpose(1, 2)

    def _streaming_istft_ola(self, spec: torch.Tensor, ola_buf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        T_f = spec.shape[-1]
        td = torch.fft.irfft(spec.transpose(1, 2), n=self.n_fft, dim=-1)
        frames = td[:, :, self.pad_stft : self.pad_stft + self.win_dec] * self.win_dec_t
        out_len = T_f * self.hop_dec
        total = out_len + self.stft_hist_len
        acc = torch.zeros((1, total), device=self.device, dtype=torch.float32)
        acc[:, : self.stft_hist_len] = ola_buf[:, : self.stft_hist_len]
        f_blocks = frames.view(1, T_f, self._n_ola_hops, self.hop_dec)
        for q in range(self._n_ola_hops):
            s0 = q * self.hop_dec
            acc[:, s0 : s0 + out_len] = acc[:, s0 : s0 + out_len] + f_blocks[:, :, q, :].reshape(1, out_len)
        emitted = acc[:, :out_len] / self.ola_norm.repeat(T_f).unsqueeze(0)
        new_ola = torch.zeros_like(ola_buf)
        new_ola[:, : self.stft_hist_len] = acc[:, out_len : out_len + self.stft_hist_len]
        return emitted, new_ola

    @staticmethod
    def _upsample_2x_exact(x: torch.Tensor, prev: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        p = x[..., :1] if prev is None else prev
        cat = torch.cat((p, x), dim=-1)
        left, right = cat[..., :-1], cat[..., 1:]
        even = 0.75 * left + 0.25 * right
        odd = 0.25 * left + 0.75 * right
        out = torch.stack((even, odd), dim=-1).reshape(x.shape[0], x.shape[1], x.shape[2] * 2)
        return out, x[..., -1:].detach()

    def _source_gen_with_halo(
        self, f0_t: torch.Tensor, vuv_t: torch.Tensor, g_sil: torch.Tensor, source_noise: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T_new = f0_t.shape[1]
        samples = T_new * self.hop_in
        sg = self.model.source_gen

        f0_ext = torch.cat((self.src_f0_hist, f0_t), dim=1)
        vuv_ext = torch.cat((self.src_vuv_hist, vuv_t), dim=1)
        gs_ext = torch.cat((self.src_gsil_hist, g_sil), dim=1)
        self.src_f0_hist = f0_ext[:, -2:].detach()
        self.src_vuv_hist = vuv_ext[:, -2:].detach()
        self.src_gsil_hist = gs_ext[:, -2:].detach()

        cf0_ext = clean_source_f0(f0_ext)
        f0_sr = upsample_source_f0(cf0_ext, self.hop_in)[:, self.hop_in : self.hop_in + samples]

        voiced_ext = (f0_ext > 1.0).float()
        v_gate_100 = voiced_ext * (0.35 + 0.65 * vuv_ext.clamp(0.0, 1.0)) * gs_ext
        v_gate_sr = F.interpolate(
            v_gate_100.unsqueeze(1), scale_factor=self.hop_in, mode="linear", align_corners=False
        ).squeeze(1)[:, self.hop_in : self.hop_in + samples]
        sil_sr = F.interpolate(
            gs_ext.unsqueeze(1), scale_factor=self.hop_in, mode="linear", align_corners=False
        ).squeeze(1)[:, self.hop_in : self.hop_in + samples]

        inc = f0_sr.double() / float(sg.sample_rate)
        turns = torch.cumsum(inc, dim=-1) + self.init_turns.double()
        self.init_turns = torch.remainder(turns[:, -1:], 1.0).detach()
        turns = torch.remainder(turns, 1.0)

        p_aligned = bandlimited_pulse(turns, f0_sr, sg.aligned_phases, sg.top_hz) * v_gate_sr
        p_scatter = bandlimited_pulse(turns, f0_sr, sg.scatter_phases, sg.top_hz) * v_gate_sr
        harm_wav = torch.stack([p_aligned, p_scatter], dim=1) * sg.sr_gain

        if source_noise is None:
            noise_use = torch.randn(1, samples, device=self.device, dtype=torch.float32)
        else:
            noise_use = self.src_noise_fifo.step(source_noise)
        white = noise_use * (0.25 * sg.sr_gain) * sil_sr
        theta = (2.0 * math.pi * turns).float()
        n_cos = white * torch.cos(theta) * v_gate_sr
        n_sin = white * torch.sin(theta) * v_gate_sr
        noise_wav = torch.stack([white, n_cos, n_sin], dim=1)
        return harm_wav, noise_wav, sil_sr

    @torch.inference_mode()
    def stream_chunk(
        self,
        content_chunk: np.ndarray,
        f0_chunk: np.ndarray,
        vuv_chunk: np.ndarray,
        energy_chunk: np.ndarray,
        hf_energy_chunk: np.ndarray,
        sid: Optional[int] = None,
        noise_scale: float = 1.0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        reduce_artifacts: Optional[bool] = None,
        broadband_noise_prob: Optional[np.ndarray] = None,
        source_noise: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Incrementally synthesize one live 100 Hz feature chunk in O(chunk_len) time."""
        T_new = int(len(f0_chunk))
        if T_new == 0:
            return np.zeros(0, dtype=np.float32)
        if sid is not None and (int(sid) != self.sid or ref_timbre is not None):
            self.set_speaker(int(sid), ref_timbre=ref_timbre)
        elif ref_timbre is not None:
            self.set_speaker(self.sid, ref_timbre=ref_timbre)

        apply_ra = True if reduce_artifacts is None else bool(reduce_artifacts)
        T_stft = T_new * 2
        self._last_content = np.asarray(content_chunk[-1:], dtype=np.float32)

        c_t = torch.from_numpy(np.asarray(content_chunk, dtype=np.float32)).unsqueeze(0).to(self.device)
        f0_t = torch.from_numpy(np.asarray(f0_chunk, dtype=np.float32)).unsqueeze(0).to(self.device)
        vuv_t = torch.from_numpy(np.asarray(vuv_chunk, dtype=np.float32)).unsqueeze(0).to(self.device)
        e_t = torch.from_numpy(np.asarray(energy_chunk, dtype=np.float32)).unsqueeze(0).to(self.device)
        hf_t = torch.from_numpy(np.asarray(hf_energy_chunk, dtype=np.float32)).unsqueeze(0).to(self.device)

        m = self.model
        voiced = (f0_t > 1.0).float()
        f0_norm = 0.5 * (torch.log2(f0_t.clamp_min(30.0)) - math.log2(200.0)) * voiced
        prev_f0 = f0_norm[:, :1] if self.prev_f0_norm is None else self.prev_f0_norm
        df0 = (f0_norm - torch.cat((prev_f0, f0_norm[:, :-1]), dim=1)) * voiced
        self.prev_f0_norm = f0_norm[:, -1:].detach()

        e_norm = ((e_t + 80.0) / 80.0).clamp(0.0, 1.0)
        prev_e = e_norm[:, :1] if self.prev_e_norm is None else self.prev_e_norm
        de = e_norm - torch.cat((prev_e, e_norm[:, :-1]), dim=1)
        self.prev_e_norm = e_norm[:, -1:].detach()

        g_sil = m.compute_silence_gate(e_t)
        unv_hf_cue = (1.0 - voiced) * ((hf_t - e_t + 30.0) / 30.0).clamp(0.0, 1.0) * g_sil
        fourier = []
        for k in range(6):
            ang = (2.0**k * math.pi) * f0_norm
            fourier.append(torch.sin(ang) * voiced)
            fourier.append(torch.cos(ang) * voiced)
        prosody = torch.stack([f0_norm, df0, voiced, vuv_t.clamp(0.0, 1.0), *fourier, e_norm, de, unv_hf_cue], dim=-1)

        z_c = m.encode_content(c_t)
        base_feat = m.in_norm(m.content_up(z_c) + m.prosody_proj(prosody))
        _, local_timbre = m.timbre_bank(base_feat, self.sid_t, ref_timbre=self.ref_timbre)
        h = (base_feat + local_timbre).transpose(1, 2)

        for cache, (sc, sh) in zip(self.enc_caches, self.enc_films):
            h = cache.step(h, sc, sh)

        h2, self.prev_h100 = self._upsample_2x_exact(h, self.prev_h100)
        for cache, (sc, sh) in zip(self.dec_caches, self.dec_films):
            h2 = cache.step(h2, sc, sh)

        harm_wav, noise_wav, sil_sr_now = self._source_gen_with_halo(f0_t, vuv_t, g_sil, source_noise)

        harm_cat = torch.cat((self.harm_hist, harm_wav), dim=-1)
        self.harm_hist = harm_cat[:, :, -self.stft_hist_len :].detach()
        noise_cat = torch.cat((self.noise_hist, noise_wav), dim=-1)
        self.noise_hist = noise_cat[:, :, -self.stft_hist_len :].detach()

        harm_stft_now = self._streaming_stft(harm_cat.reshape(2, -1)).view(1, 2, self.n_bins, T_stft)
        noise_stft_now = self._streaming_stft(noise_cat.reshape(3, -1)).view(1, 3, self.n_bins, T_stft)
        src_mag_now = torch.cat(
            [torch.log(harm_stft_now.abs().clamp_min(1e-5)), torch.log(noise_stft_now[:, :1].abs().clamp_min(1e-5))],
            dim=1,
        )
        src_mag_ds_now = F.interpolate(src_mag_now, size=(self.c.erb_2d_bins, T_stft), mode="bilinear", align_corners=False)

        src_mag_ds_del = self.fifo_src_mag.step(src_mag_ds_now)
        coords = m.freq_coords.expand(1, -1, -1, T_stft).to(self.dtype)
        src_in = torch.cat([src_mag_ds_del.to(self.dtype), coords], dim=1)
        src_cat = torch.cat((self.src2d_buf, src_in), dim=-1)
        self.src2d_buf = src_cat[:, :, :, -2:].detach()
        src_feat = F.conv2d(F.pad(src_cat, (0, 0, 1, 1)), m.src_to_2d.weight, m.src_to_2d.bias)

        f2d = m.latent_to_2d(h2).view(1, -1, self.c.erb_2d_bins, T_stft) + src_feat
        for cache, (sc, sh) in zip(self.spec_caches, self.spec_films):
            f2d = cache.step(f2d, sc, sh)

        out_1d = self.fifo_out_1d.step(m.head_1d(h2).view(1, m.n_out_ch, self.c.n_erb_bands, T_stft))
        out_2d = F.interpolate(m.head_2d(f2d), size=(self.c.n_erb_bands, T_stft), mode="bilinear", align_corners=False)
        params_erb = (out_1d + out_2d).float()

        harm_stft = self.fifo_harm_stft.step(harm_stft_now)
        noise_stft = self.fifo_noise_stft.step(noise_stft_now)
        g_sil_200, self.prev_g_sil = self._upsample_2x_exact(g_sil.unsqueeze(1).float(), self.prev_g_sil)
        vuv_200, self.prev_vuv_raw = self._upsample_2x_exact(vuv_t.unsqueeze(1).float(), self.prev_vuv_raw)
        f0_200_near = f0_t.unsqueeze(1).float().repeat_interleave(2, dim=-1)

        g_sil_stft = self.fifo_g_sil_stft.step(g_sil_200)
        vuv_stft = self.fifo_vuv_200.step(vuv_200)
        f0_stft = self.fifo_f0_200.step(f0_200_near)
        harm_wav_late = self.fifo_harm_wav_late.step(harm_wav)

        bb_stft: Optional[torch.Tensor] = None
        if apply_ra and broadband_noise_prob is not None:
            bb_200 = (
                torch.from_numpy(np.asarray(broadband_noise_prob, dtype=np.float32))
                .view(1, 1, T_new)
                .to(self.device)
                .repeat_interleave(2, dim=-1)
            )
            bb_stft = self.fifo_bb_200.step(bb_200).clamp(0.0, 1.0)
        elif self.fifo_bb_200.buf is not None:
            self.fifo_bb_200.step(torch.zeros((1, 1, T_stft), device=self.device, dtype=torch.float32))

        h_log_erb = params_erb[:, 0:2].clamp(-12.0, 4.5)
        if apply_ra:
            if self.h_env_hist is None:
                self.h_env_hist = h_log_erb[:, :, :, :1].repeat(1, 1, 1, 6)
            h_cat_e = torch.cat((self.h_env_hist, h_log_erb), dim=-1)
            self.h_env_hist = h_cat_e[:, :, :, -6:].detach()
            med = h_cat_e.unfold(-1, 7, 1).median(dim=-1).values
            hf_w = ((m.erb_out_hz.to(self.device) - 1600.0) / 1400.0).clamp(0.0, 1.0).view(1, 1, -1, 1)
            excess = (h_log_erb - (med + 0.85)).clamp_min(0.0)
            h_log_erb = h_log_erb - hf_w * (excess - 0.3 * torch.tanh(excess / 0.3))
            v_stft_bin = (f0_stft > 1.0).float()
            h_log_erb = h_log_erb + hf_w * (v_stft_bin / 0.25).clamp(0.15, 1.0).log().unsqueeze(1)

        h_dph_erb = torch.tanh(params_erb[:, 2:4]) * math.pi
        h_log_lin = torch.einsum("bcet,ef->bcft", h_log_erb, m.W_erb)
        h_ph_lin = torch.einsum("bcet,ef->bcft", h_log_erb, m.W_minphase) + torch.einsum("bcet,ef->bcft", h_dph_erb, m.W_erb)
        h_filt = torch.polar(torch.exp(h_log_lin), h_ph_lin)
        spec_harm = (harm_stft * h_filt).sum(dim=1)

        n_params = params_erb[:, 4:13].view(1, 3, 3, self.c.n_erb_bands, T_stft)
        n_log_erb = n_params[:, :, 0].clamp(-12.0, 4.5)
        if bb_stft is not None:
            erb_hz = m.erb_out_hz.to(self.device).view(1, 1, -1, 1)
            pink_shape = -0.5 * torch.log(erb_hz.clamp_min(80.0) / 500.0)
            pink_shape = pink_shape - pink_shape.mean(dim=2, keepdim=True)
            mean_gain = n_log_erb[:, 0:1].mean(dim=2, keepdim=True)
            flat_target = (mean_gain + pink_shape).clamp(-12.0, 4.5)
            bb_4 = bb_stft.unsqueeze(1)
            n_log_erb = torch.cat([n_log_erb[:, 0:1] * (1.0 - bb_4) + flat_target * bb_4, n_log_erb[:, 1:]], dim=1)
        n_log_lin = torch.einsum("bcet,ef->bcft", n_log_erb, m.W_erb)
        n_re = torch.einsum("bcet,ef->bcft", n_params[:, :, 1], m.W_erb)
        n_im = torch.einsum("bcet,ef->bcft", n_params[:, :, 2], m.W_erb)
        if bb_stft is not None:
            bb_4 = bb_stft.unsqueeze(1)
            n_re = torch.cat([n_re[:, 0:1] * (1.0 - bb_4) + bb_4, n_re[:, 1:]], dim=1)
            n_im = torch.cat([n_im[:, 0:1] * (1.0 - bb_4), n_im[:, 1:]], dim=1)
        n_norm = torch.sqrt(n_re * n_re + n_im * n_im + 1e-6)
        n_mag = torch.exp(n_log_lin)
        n_filt = torch.complex(n_mag * (n_re / n_norm), n_mag * (n_im / n_norm))
        spec_noise = (noise_stft * n_filt).sum(dim=1) * float(noise_scale)

        shifted_wav = None
        if apply_ra:
            f0_100_del = f0_stft[:, 0, ::2]
            vuv_100_del = vuv_stft[:, 0, ::2]
            harmonic_gain, noise_gain = synthesis_artifact_gains(
                f0_100_del, vuv_100_del, self.freq_vec, T_stft, float(self.sample_rate) / 2.0
            )
            if bb_stft is not None:
                noise_gain = noise_gain * (1.0 - bb_stft) + bb_stft
                harmonic_gain = harmonic_gain * (1.0 - bb_stft)
            spec_harm = spec_harm * harmonic_gain
            raw_noise = spec_noise * noise_gain
            tapered_noise = taper_excess_upper_noise(raw_noise, vuv_100_del, self.freq_vec)
            spec_noise = tapered_noise * (1.0 - bb_stft) + raw_noise * bb_stft if bb_stft is not None else tapered_noise

            h_eff = h_filt * (harmonic_gain * g_sil_stft).unsqueeze(1)
            prev_hf = h_eff[..., :1] if self.prev_h_filt is None else self.prev_h_filt
            hf_cat = torch.cat((prev_hf, h_eff), dim=-1)
            self.prev_h_filt = h_eff[..., -1:].detach()
            mag = hf_cat.abs()
            ph = hf_cat.angle()
            mag_mid = 0.5 * (mag[..., :-1] + mag[..., 1:])
            dph = torch.remainder(ph[..., 1:] - ph[..., :-1] + math.pi, 2.0 * math.pi) - math.pi
            h_mid = torch.polar(mag_mid, ph[..., :-1] + 0.5 * dph)

            hs_cat = torch.cat((self.harm_shift_hist, harm_wav_late), dim=-1)
            self.harm_shift_hist = hs_cat[:, :, -self.stft_hist_len :].detach()
            hs_stft = self._streaming_stft(hs_cat.reshape(2, -1)).view(1, 2, self.n_bins, T_stft)
            shifted_wav, self.ola_shift_buf = self._streaming_istft_ola((hs_stft * h_mid).sum(dim=1), self.ola_shift_buf)
            spec_harm = 0.5 * spec_harm

        spec_total = (spec_harm + spec_noise) * g_sil_stft
        audio, self.ola_buf = self._streaming_istft_ola(spec_total, self.ola_buf)
        if shifted_wav is not None:
            audio = self.fifo_audio_main.step(audio) + 0.5 * shifted_wav
            sil_sr = self.fifo_sil_sr_ra.step(sil_sr_now)
        else:
            sil_sr = self.fifo_sil_sr_base.step(sil_sr_now)

        limited = soft_headroom_limit(audio, knee=0.85, ceiling=0.995) if self.c.use_soft_limiter else torch.tanh(audio)
        return np.clip((limited * sil_sr)[0].cpu().float().numpy(), -1.0, 1.0)

    @torch.inference_mode()
    def flush(self, *, reduce_artifacts: Optional[bool] = None, noise_scale: float = 1.0) -> np.ndarray:
        """Drain the exact lookahead pipeline at end-of-stream and return the trailing audio samples."""
        apply_ra = True if reduce_artifacts is None else bool(reduce_artifacts)
        delay_samples = self.latency_samples(apply_ra)
        pad_frames = int(math.ceil(delay_samples / float(self.hop_in))) + 1
        c_last = (
            self._last_content
            if self._last_content is not None
            else np.zeros((1, self.c.content_dim), dtype=np.float32)
        )
        tail = self.stream_chunk(
            np.repeat(c_last, pad_frames, axis=0),
            np.zeros(pad_frames, dtype=np.float32),
            np.zeros(pad_frames, dtype=np.float32),
            np.full(pad_frames, -100.0, dtype=np.float32),
            np.full(pad_frames, -100.0, dtype=np.float32),
            noise_scale=noise_scale,
            reduce_artifacts=apply_ra,
        )
        return tail[:delay_samples]

    @torch.inference_mode()
    def stream_full_features(
        self,
        content_100hz: np.ndarray,
        f0_100hz: np.ndarray,
        vuv_conf: np.ndarray,
        energy_db: np.ndarray,
        hf_energy_db: np.ndarray,
        sid: int = 0,
        chunk_frames: int = 8,
        noise_scale: float = 1.0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *,
        reduce_artifacts: Optional[bool] = None,
        broadband_noise_prob: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Stream a full 100 Hz feature sequence chunk-by-chunk and return exact-length aligned audio."""
        T = int(len(f0_100hz))
        if T == 0:
            return np.zeros(0, dtype=np.float32)
        apply_ra = True if reduce_artifacts is None else bool(reduce_artifacts)
        self.set_speaker(sid, ref_timbre=ref_timbre)
        self.reset()

        segs = []
        for pos in range(0, T, max(1, int(chunk_frames))):
            ce = min(T, pos + max(1, int(chunk_frames)))
            bb_c = None if broadband_noise_prob is None else broadband_noise_prob[pos:ce]
            segs.append(
                self.stream_chunk(
                    content_100hz[pos:ce],
                    f0_100hz[pos:ce],
                    vuv_conf[pos:ce],
                    energy_db[pos:ce],
                    hf_energy_db[pos:ce],
                    noise_scale=noise_scale,
                    reduce_artifacts=apply_ra,
                    broadband_noise_prob=bb_c,
                )
            )
        segs.append(self.flush(reduce_artifacts=apply_ra, noise_scale=noise_scale))
        full = np.concatenate(segs)
        d = self.latency_samples(apply_ra)
        return np.clip(full[d : d + T * self.hop_in], -1.0, 1.0)
