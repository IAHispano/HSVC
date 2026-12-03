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
        *,
        reduce_artifacts: bool = True,
    ) -> np.ndarray:
        """Incrementally synthesize one live 100 Hz feature chunk (supports fixed-speaker & one-shot).

        Maintains bounded past context (``context_frames``), exact ``float64`` harmonic phase
        continuity, shared white-noise excitation, and raised-cosine crossfading across calls.
        Call ``reset()`` before starting a new stream.

        Args:
            content_chunk: ``[T_new, 768]`` 100 Hz ContentVec frames for the new chunk.
            f0_chunk: ``[T_new]`` 100 Hz pitch contour in Hz.
            vuv_chunk: ``[T_new]`` 100 Hz voicing confidence.
            energy_chunk: ``[T_new]`` 100 Hz RMS loudness in dBFS.
            hf_energy_chunk: ``[T_new]`` 100 Hz >3 kHz loudness in dBFS.
            sid: Target speaker ID (or 0 when ``ref_timbre`` is supplied or injected).
            noise_scale: Aperiodic noise scaling factor.
            ref_timbre: Optional one-shot ``(global_emb, proto_values)`` from ``HSVCReferenceEncoder``.
            reduce_artifacts: Enable inference artifact controls.

        Returns:
            Clipped mono waveform ``np.ndarray`` of shape ``[T_new * hop_in]``.
        """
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
        win_samples = T_win * self.hop_in
        clean_f0 = clean_source_f0(f0_win)
        source_f0_sr = upsample_source_f0(clean_f0, self.hop_in)

        new_noise_n = win_samples - int(self._rt_noise.shape[-1])
        if new_noise_n > 0:
            extra = torch.randn(1, new_noise_n, dtype=torch.float32, device=self.device)
            self._rt_noise = torch.cat((self._rt_noise, extra), dim=-1)

        sid_t = torch.tensor([int(sid)], dtype=torch.long, device=self.device)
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
            reduce_artifacts=reduce_artifacts,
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
        reduce_artifacts: bool = True,
    ) -> np.ndarray:
        """
        Process a full 100 Hz feature sequence chunk-by-chunk with phase-continuous OLA.

        Args:
            content_100hz (np.ndarray): ContentVec sequence, shape [T, 768].
            f0_100hz (np.ndarray): Pitch contour in Hz, shape [T].
            vuv_conf (np.ndarray): Voiced/unvoiced confidence, shape [T].
            energy_db (np.ndarray): 10 ms RMS loudness in dBFS, shape [T].
            hf_energy_db (np.ndarray): 10 ms >3 kHz loudness in dBFS, shape [T].
            sid (int): Target speaker ID.
            chunk_frames (int): Output chunk size in 10 ms frames (e.g., 8 = 80 ms).
            noise_scale (float): Aperiodic noise scaling factor (default: 1.0).
            reduce_artifacts: Control synthesis artifacts in each window (enabled by default).

        Returns:
            np.ndarray: Clipped 48 kHz mono waveform, shape [T * hop_in].
        """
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

        artifact_options = {} if reduce_artifacts else {"reduce_artifacts": False}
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
