"""Native 100 Hz ONNX HSPE / HSPE-Fast pitch & calibrated confidence predictor for HSVC."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
HOP = 160
FMIN = 32.70319566257483
FMAX = 2134.0
OFFLINE_LEFT_FRAMES = OFFLINE_RIGHT_FRAMES = 60
OFFLINE_WINDOW_FRAMES = 250
FAST_WINDOW_FRAMES = 200
BOUNDED_WINDOW_FRAMES = 3000
LOCAL_OFFLINE_PAD_FRAMES = 400
WINDOW_FADE_FRAMES = 25
FAST_LEFT_FRAMES = 112
FAST_RIGHT_FRAMES = 4
SILENCE_PEAK = 1e-5


class HSPEPredictor:
    """Native 100 Hz ONNX pitch predictor supporting HSPE (offline) and HSPE-Fast (causal 40 ms)."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        threads: int = 2,
    ):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"HSPE ONNX model not found: '{model_path}'")

        self.model_path = model_path
        self.device = str(device).lower()
        self._pkg_detector = None
        self.session = None

        try:
            from hspe import HSPE

            self._pkg_detector = HSPE(
                model_path,
                device="cuda" if "cuda" in self.device else "cpu",
                threads=threads if threads > 0 else None,
            )
            if hasattr(self._pkg_detector, "windowed_offline"):
                self.causal = bool(self._pkg_detector.causal)
                return
            # Earlier optional packages would apply another rolling window to v2.1 files.
            self._pkg_detector = None
        except ImportError:
            pass

        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = int(threads)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        providers = ["CPUExecutionProvider"]
        if "cuda" in self.device and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        self.session = ort.InferenceSession(model_path, opts, providers=providers)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self._windowed_offline = meta.get("windowed_offline", "").lower() == "true"
        self.causal = meta.get("causal", "").strip().lower() in ("1", "true")
        self._fast_left_frames = int(meta.get("stream_left_frames", FAST_LEFT_FRAMES))

        has_state_io = self.causal and any(
            x.name == "history" for x in self.session.get_overridable_initializers()
        )
        self._bounded = meta.get("bounded_horizon", "").lower() == "true"
        self._local_rms = meta.get("local_offline_rms", "").lower() == "true"
        self._stateful = has_state_io and self._bounded

    def _run_window(self, audio, fmin, fmax, history, save_state):
        frames = max(1, len(audio) // HOP)
        if len(audio) < 2 * HOP:
            audio = np.pad(audio, (0, 2 * HOP - len(audio)))
        inputs = {
            "audio": audio[None, :].astype(np.float32, copy=False),
            "fmin": np.asarray(fmin, dtype=np.float32),
            "fmax": np.asarray(fmax, dtype=np.float32),
        }
        if history is not None:
            inputs["history"] = history
        names = ["pitch", "confidence"]
        if self._stateful and save_state:
            names.append("states")
        pitch, conf, *states = self.session.run(names, inputs)
        pitch = np.asarray(pitch[0, :frames], dtype=np.float32)
        conf = np.asarray(conf[0, :frames], dtype=np.float32)
        n = len(conf)
        if n > 0:
            if len(audio) >= n * HOP:
                hops = audio[: n * HOP].reshape(n, HOP)
                peaks = np.abs(hops).max(axis=1)
            else:
                peaks = np.full(n, float(np.abs(audio).max()) if len(audio) else 0.0, dtype=np.float32)
            conf[peaks < SILENCE_PEAK] = 0.0
        return pitch, conf, states[0] if states else None

    def infer_100hz(
        self,
        wav_16k: np.ndarray,
        n_frames: int,
        f0_min: float = 50.0,
        f0_max: float = 2000.0,
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return aligned native 100 Hz ``(f0_100hz, vuv_conf)`` for a 16 kHz mono float32 waveform."""
        wav = np.ascontiguousarray(wav_16k, dtype=np.float32)
        if wav.size == 0 or n_frames <= 0:
            return (
                np.zeros(max(0, n_frames), dtype=np.float32),
                np.zeros(max(0, n_frames), dtype=np.float32),
            )

        fmin = max(FMIN, float(f0_min))
        fmax = min(FMAX, float(f0_max))
        if fmax <= fmin:
            fmin, fmax = FMIN, FMAX

        if self._pkg_detector is not None:
            f0, conf = self._pkg_detector.predict(
                wav,
                sample_rate=SAMPLE_RATE,
                hop_size=HOP,
                fmin=fmin,
                fmax=fmax,
                threshold=float(threshold),
                n_frames=n_frames,
            )
            return np.asarray(f0, dtype=np.float32), np.clip(np.asarray(conf, dtype=np.float32), 0.0, 1.0)

        n = max(1, len(wav) // HOP)
        win_frames = FAST_WINDOW_FRAMES if self.causal else OFFLINE_WINDOW_FRAMES
        if self._bounded:
            win_frames = BOUNDED_WINDOW_FRAMES
        if self._windowed_offline or n <= win_frames:
            pitch, conf, _ = self._run_window(wav, fmin, fmax, None, False)
            pitch = np.asarray(pitch, dtype=np.float64)
            conf = np.asarray(conf, dtype=np.float64)
        elif self._stateful:
            pitch = np.empty(n, dtype=np.float64)
            conf = np.empty(n, dtype=np.float64)
            history = None
            for start in range(0, n, win_frames):
                end = min(start + win_frames, n)
                left = max(0, start - self._fast_left_frames)
                right = (end + FAST_RIGHT_FRAMES) * HOP if end < n else len(wav)
                pw, cw, states = self._run_window(
                    wav[left * HOP : right], fmin, fmax, history, end < n
                )
                pitch[start:end] = pw[start - left : end - left]
                conf[start:end] = cw[start - left : end - left]
                if states is not None:
                    # Do not commit the four lookahead frames.
                    keep = max(0, end - self._fast_left_frames)
                    history = states[:, keep - left : end - left].copy()
        else:
            if self.causal:
                left_pad, right_pad = self._fast_left_frames, FAST_RIGHT_FRAMES
            elif self._local_rms:
                left_pad = right_pad = LOCAL_OFFLINE_PAD_FRAMES
            else:
                left_pad, right_pad = OFFLINE_LEFT_FRAMES, OFFLINE_RIGHT_FRAMES
            fade = min(WINDOW_FADE_FRAMES, win_frames // 2)
            step = win_frames - fade
            pitch = np.zeros(n, dtype=np.float64)
            conf = np.zeros(n, dtype=np.float64)
            w_acc = np.zeros(n, dtype=np.float64)
            pos = 0
            while pos < n:
                end = min(pos + win_frames, n)
                left = max(0, pos - left_pad)
                right = min(len(wav), (end + right_pad) * HOP) if end < n else len(wav)
                pw, cw, _ = self._run_window(wav[left * HOP : right], fmin, fmax, None, False)
                ps = np.asarray(pw[pos - left : end - left], dtype=np.float64)
                cs = np.asarray(cw[pos - left : end - left], dtype=np.float64)
                m = len(ps)
                if m > 0:
                    w = np.ones(m, dtype=np.float64)
                    if pos > 0 and fade > 0:
                        k = min(fade, m)
                        w[:k] = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
                    if end < n and fade > 0:
                        k = min(fade, m)
                        w[m - k :] = np.minimum(w[m - k :], np.linspace(1.0 - 0.5 / k, 0.5 / k, k))
                    sl = slice(pos, pos + m)
                    prev_w = w_acc[sl]
                    has_prev = prev_w > 0
                    tot_w = prev_w + w
                    agree = has_prev & (
                        np.abs(np.log(np.maximum(ps, 1.0) / np.maximum(pitch[sl], 1.0))) < 0.12
                    )
                    p_dom = np.where(~has_prev | (w >= prev_w), ps, pitch[sl])
                    p_blend = np.exp(
                        (
                            prev_w * np.log(np.maximum(pitch[sl], 1.0))
                            + w * np.log(np.maximum(ps, 1.0))
                        )
                        / np.maximum(tot_w, 1e-12)
                    )
                    pitch[sl] = np.where(agree, p_blend, p_dom)
                    conf[sl] = (prev_w * conf[sl] + w * cs) / np.maximum(tot_w, 1e-12)
                    w_acc[sl] = tot_w
                if end == n:
                    break
                pos += step

        pitch = pitch.astype(np.float32)
        conf = np.clip(conf, 0.0, 1.0).astype(np.float32)
        f0 = np.where((conf >= float(threshold)) & (pitch >= fmin) & (pitch <= fmax), pitch, 0.0).astype(np.float32)

        def _fit(arr: np.ndarray) -> np.ndarray:
            if len(arr) >= n_frames:
                return arr[:n_frames]
            return np.pad(arr, (0, n_frames - len(arr)), mode="edge")

        return _fit(f0), _fit(conf)
