"""Lightweight ONNX SwiftF0 pitch & continuous voicing confidence predictor for HSVC."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
HOP = 256
FRAME_PERIOD = HOP / SAMPLE_RATE  # 16 ms
FMIN = 46.875
FMAX = 2093.75
LOOKAHEAD_FRAMES = 10
LEFT_FRAMES = 11
WINDOW_FRAMES = 1875
SILENCE_PEAK = 1e-3


class SwiftF0Predictor:
    """Fast ~14k-param ONNX pitch predictor returning aligned 100 Hz ``(f0, vuv_conf)`` up to 2093 Hz."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        threads: int = 2,
    ):
        import onnxruntime as ort

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"SwiftF0 ONNX model not found: '{model_path}'")

        self.model_path = model_path
        self.device = str(device).lower()

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = int(threads)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        providers = ["CPUExecutionProvider"]
        if "cuda" in self.device and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        self.session = ort.InferenceSession(model_path, opts, providers=providers)

    def _run_window(self, audio: np.ndarray, fmin: float, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
        pitch, conf = self.session.run(
            ["pitch", "confidence"],
            {
                "audio": audio[None, :].astype(np.float32, copy=False),
                "fmin": np.asarray(fmin, dtype=np.float32),
                "fmax": np.asarray(fmax, dtype=np.float32),
            },
        )
        pitch = np.asarray(pitch[0], dtype=np.float64)
        conf = np.asarray(conf[0], dtype=np.float64)
        n = len(conf)
        if n > 0 and len(audio) >= n * HOP:
            hops = audio[: n * HOP].reshape(n, HOP)
            conf[np.abs(hops).max(axis=1) < SILENCE_PEAK] = 0.0
        return pitch, conf

    @staticmethod
    def _repair_subharmonics(pitch: np.ndarray, conf: np.ndarray) -> np.ndarray:
        """Repair isolated octave/subharmonic dips bounded by confident upper-register anchors."""
        corrected = pitch.copy()
        n = len(pitch)
        i = 1
        while i < n - 1:
            if not np.isfinite(pitch[i - 1 : i + 1]).all() or np.any(pitch[i - 1 : i + 1] <= 0):
                i += 1
                continue
            if conf[i - 1] < 0.5 or not (0.3 <= conf[i] < 0.95):
                i += 1
                continue
            ratio = pitch[i - 1] / pitch[i]
            factor = min((2.0, 3.0), key=lambda v: abs(np.log2(max(ratio / v, 1e-6))))
            if abs(1200.0 * np.log2(max(ratio / factor, 1e-6))) > 100.0:
                i += 1
                continue
            j = i
            while j < n and (j - i) * FRAME_PERIOD < 1.0:
                if not np.isfinite(pitch[j]) or pitch[j] <= 0 or not (0.3 <= conf[j] < 0.95):
                    break
                prev = pitch[i - 1] if j == i else pitch[j - 1] * factor
                if abs(1200.0 * np.log2(max((pitch[j] * factor) / prev, 1e-6))) > 100.0:
                    break
                j += 1
            if j > i and j < n and np.isfinite(pitch[j]) and pitch[j] > 0 and conf[j] >= 0.5:
                ret_err = abs(1200.0 * np.log2(max(pitch[j] / (pitch[j - 1] * factor), 1e-6)))
                anc_err = abs(1200.0 * np.log2(max(pitch[j] / pitch[i - 1], 1e-6)))
                if ret_err <= 100.0 and anc_err <= 150.0:
                    corrected[i:j] *= factor
                    i = j + 1
                    continue
            i += 1
        return corrected

    def infer_100hz(
        self,
        wav_16k: np.ndarray,
        n_frames: int,
        f0_min: float = 50.0,
        f0_max: float = 2000.0,
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return aligned 100 Hz ``(f0_100hz, vuv_conf)`` for a 16 kHz mono float32 waveform."""
        wav = np.ascontiguousarray(wav_16k, dtype=np.float32)
        if wav.size == 0 or n_frames <= 0:
            return np.zeros(max(0, n_frames), dtype=np.float32), np.zeros(max(0, n_frames), dtype=np.float32)

        fmin = max(FMIN, float(f0_min))
        fmax = min(FMAX, float(f0_max))
        if fmax <= fmin:
            fmin, fmax = FMIN, FMAX

        n = max(1, len(wav) // HOP)
        p_parts = []
        c_parts = []
        for start in range(0, n, WINDOW_FRAMES):
            end = min(start + WINDOW_FRAMES, n)
            left = max(0, start - LEFT_FRAMES)
            window = wav[left * HOP : (end + LOOKAHEAD_FRAMES) * HOP] if end < n else wav[left * HOP :]
            pw, cw = self._run_window(window, fmin, fmax)
            p_parts.append(pw[start - left : end - left])
            c_parts.append(cw[start - left : end - left])

        pitch = np.concatenate(p_parts) if p_parts else np.zeros(1, dtype=np.float64)
        conf = np.concatenate(c_parts) if c_parts else np.zeros(1, dtype=np.float64)
        pitch = self._repair_subharmonics(pitch, conf)

        # Interpolate from SwiftF0's 16 ms hop onto HSVC's exact 10 ms (100 Hz) clock
        src_t = np.arange(len(pitch), dtype=np.float64) * FRAME_PERIOD
        dst_t = np.arange(n_frames, dtype=np.float64) * 0.01

        vuv_100 = np.interp(dst_t, src_t, np.clip(conf, 0.0, 1.0)).astype(np.float32)

        # Interpolate F0 in log2 space across voiced frames only (no pitch sweeps into 0 Hz)
        voiced_src = (conf >= threshold) & (pitch >= fmin) & (pitch <= fmax)
        f0_100 = np.zeros(n_frames, dtype=np.float32)
        if np.any(voiced_src):
            idx_nearest = np.clip(np.round(dst_t / FRAME_PERIOD).astype(int), 0, len(pitch) - 1)
            v_dst = voiced_src[idx_nearest] & (vuv_100 >= threshold)
            if np.any(v_dst):
                log_p = np.log2(np.maximum(pitch[voiced_src], 1.0))
                log_interp = np.interp(dst_t[v_dst], src_t[voiced_src], log_p)
                f0_100[v_dst] = np.power(2.0, log_interp).astype(np.float32)
        return f0_100, vuv_100
