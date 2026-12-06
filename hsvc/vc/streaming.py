"""Real-time low-latency phase-continuous streaming engine for HSVC."""

from typing import Optional, Tuple

import numpy as np
import torch

from hsvc.vc.model import HSVCGenerator
from hsvc.vocoder.source import clean_source_f0, upsample_source_f0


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
        aperiodicity_chunk: Optional[np.ndarray] = None,
        tension_chunk: Optional[np.ndarray] = None,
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
        ap_new = (
            torch.from_numpy(aperiodicity_chunk.astype(np.float32)).unsqueeze(0).to(self.device)
            if aperiodicity_chunk is not None
            else torch.zeros_like(f0_new)
        )
        tn_new = (
            torch.from_numpy(tension_chunk.astype(np.float32)).unsqueeze(0).to(self.device)
            if tension_chunk is not None
            else torch.zeros_like(f0_new)
        )

        if self._rt_ctx is None:
            c_win, f0_win, vc_win, e_win, hf_win, ap_win, tn_win = (
                c_new, f0_new, vc_new, e_new, hf_new, ap_new, tn_new
            )
            past_len = 0
        else:
            pc, pf0, pvc, pe, phf, pap, ptn = self._rt_ctx
            past_len = int(pf0.shape[1])
            c_win = torch.cat((pc, c_new), dim=1)
            f0_win = torch.cat((pf0, f0_new), dim=1)
            vc_win = torch.cat((pvc, vc_new), dim=1)
            e_win = torch.cat((pe, e_new), dim=1)
            hf_win = torch.cat((phf, hf_new), dim=1)
            ap_win = torch.cat((pap, ap_new), dim=1)
            tn_win = torch.cat((ptn, tn_new), dim=1)

        T_win = int(f0_win.shape[1])
        win_samples = T_win * self.hop_in
        clean_f0 = clean_source_f0(f0_win)
        source_f0_sr = upsample_source_f0(clean_f0, self.hop_in)

        new_noise_n = win_samples - int(self._rt_noise.shape[-1])
        if new_noise_n > 0:
            extra = torch.randn(1, new_noise_n, dtype=torch.float32, device=self.device)
            self._rt_noise = torch.cat((self._rt_noise, extra), dim=-1)

        sid_t = torch.tensor([int(sid)], dtype=torch.long, device=self.device)
        use_v4 = bool(getattr(self.model.config, "use_v4_vocoder", False))
        extra_kwargs = {}
        if use_v4:
            extra_kwargs["aperiodicity"] = ap_win
            extra_kwargs["tension"] = tn_win
        if reduce_artifacts is not None:
            extra_kwargs["reduce_artifacts"] = reduce_artifacts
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

        local_start = past_len * self.hop_in
        local_end = (past_len + T_new) * self.hop_in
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

        # Trim ring buffer to context_frames and advance phase + noise timeline accordingly
        keep = min(T_win, self.context_frames)
        drop_frames = T_win - keep
        if drop_frames > 0:
            drop_samples = drop_frames * self.hop_in
            cycles = source_f0_sr[:, :drop_samples].sum(dim=1, keepdim=True, dtype=torch.float64)
            phase_mod = 2.0 if use_v4 else 1.0
            self._rt_init_turns = (self._rt_init_turns + cycles / float(self.sample_rate)).remainder(phase_mod)
            self._rt_noise = self._rt_noise[:, drop_samples:]
        self._rt_ctx = (
            c_win[:, drop_frames:].detach(),
            f0_win[:, drop_frames:].detach(),
            vc_win[:, drop_frames:].detach(),
            e_win[:, drop_frames:].detach(),
            hf_win[:, drop_frames:].detach(),
            ap_win[:, drop_frames:].detach(),
            tn_win[:, drop_frames:].detach(),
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
        aperiodicity: Optional[np.ndarray] = None,
        tension: Optional[np.ndarray] = None,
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
        ap_all = (
            torch.from_numpy(aperiodicity.astype(np.float32)).unsqueeze(0).to(self.device)
            if aperiodicity is not None
            else None
        )
        tn_all = (
            torch.from_numpy(tension.astype(np.float32)).unsqueeze(0).to(self.device)
            if tension is not None
            else None
        )

        clean_f0 = clean_source_f0(f0_all)
        init_turns = f0_all.new_zeros((1, 1), dtype=torch.float64)
        source_noise = f0_all.new_empty((1, 0))
        noise_start = 0

        use_v4 = bool(getattr(self.model.config, "use_v4_vocoder", False))
        artifact_options = {"reduce_artifacts": reduce_artifacts} if reduce_artifacts is not None else {}
        phase_mod = 2.0 if use_v4 else 1.0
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

            v4_kwargs = {}
            if use_v4 and ap_all is not None:
                v4_kwargs["aperiodicity"] = ap_all[:, win_start:win_end]
            if use_v4 and tn_all is not None:
                v4_kwargs["tension"] = tn_all[:, win_start:win_end]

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
                **v4_kwargs,
                **artifact_options,
            )[0, 0].cpu().float().numpy()

            next_start = max(0, chunk_end - self.context_frames)
            advance = (next_start - win_start) * self.hop_in
            if advance:
                cycles = source_f0_sr[:, :advance].sum(dim=1, keepdim=True, dtype=torch.float64)
                init_turns = (init_turns + cycles / self.sample_rate).remainder(phase_mod)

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
