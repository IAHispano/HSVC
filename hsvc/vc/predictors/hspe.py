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
OFFLINE_WINDOW_FRAMES = 3000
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
            self.causal = bool(self._pkg_detector.causal)
            return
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
        self.causal = meta.get("causal", "").strip().lower() in ("1", "true")
        self._fast_left_frames = int(meta.get("stream_left_frames", FAST_LEFT_FRAMES))

        self._stateful = self.causal and any(
            x.name == "history" for x in self.session.get_overridable_initializers()
        )

    def _run_window(self, audio, fmin, fmax, history, save_state):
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
        pitch = np.asarray(pitch[0], dtype=np.float32)
        conf = np.asarray(conf[0], dtype=np.float32)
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
        left_pad = self._fast_left_frames if self.causal else OFFLINE_LEFT_FRAMES
        right_pad = FAST_RIGHT_FRAMES if self.causal else OFFLINE_RIGHT_FRAMES
        p_parts = []
        c_parts = []
        history = None
        for start in range(0, n, OFFLINE_WINDOW_FRAMES):
            end = min(start + OFFLINE_WINDOW_FRAMES, n)
            left = max(0, start - left_pad)
            window = wav[left * HOP : (end + right_pad) * HOP] if end < n else wav[left * HOP :]
            pw, cw, states = self._run_window(window, fmin, fmax, history, end < n)
            if states is not None:
                # Carry only committed frames across overlapping windows.
                history = states[:, max(0, end - left_pad) - left : end - left].copy()
            p_parts.append(pw[start - left : end - left])
            c_parts.append(cw[start - left : end - left])

        pitch = np.concatenate(p_parts) if p_parts else np.zeros(1, dtype=np.float32)
        conf = np.clip(np.concatenate(c_parts) if c_parts else np.zeros(1, dtype=np.float32), 0.0, 1.0)
        f0 = np.where((conf >= float(threshold)) & (pitch >= fmin) & (pitch <= fmax), pitch, 0.0).astype(np.float32)

        def _fit(arr: np.ndarray) -> np.ndarray:
            if len(arr) >= n_frames:
                return arr[:n_frames]
            return np.pad(arr, (0, n_frames - len(arr)), mode="edge")

        return _fit(f0), _fit(conf)
