"""Tests for HSPE and HSPE-Fast integration in HSVC."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import torch

from hsvc.hub import download_hspe
from hsvc.vc.predictors.hspe import HSPEPredictor
from hsvc.vc.prepare import F0_METHODS, extract_batch_features


class _DummyCV(torch.nn.Module):
    def forward(self, audio_t, attention_mask=None):
        bsz, n = audio_t.shape
        t50 = max(1, n // 320)
        return {"last_hidden_state": torch.zeros((bsz, t50, 16), dtype=torch.float32)}


class _DummyHSPE:
    def infer_100hz(self, wav_16k, n_frames, f0_min=50.0, f0_max=2000.0, threshold=0.5):
        return np.full(n_frames, 440.0, dtype=np.float32), np.full(n_frames, 0.95, dtype=np.float32)


def test_f0_methods_include_hspe():
    assert "hspe" in F0_METHODS
    assert "hspe_fast" in F0_METHODS


@pytest.mark.parametrize("method", ["hspe", "hspe_fast", "hspe-fast"])
def test_extract_batch_features_hspe(method):
    wavs = [np.zeros(16000, dtype=np.float32), np.zeros(16000, dtype=np.float32)]
    res = extract_batch_features(
        wavs,
        [100, 100],
        cv_model=_DummyCV(),
        rmvpe=None,
        device="cpu",
        f0_method=method,
        hspe_predictor=_DummyHSPE(),
    )
    assert len(res) == 2
    for cq, cscale, f0, vuv in res:
        assert f0.shape == (100,)
        assert vuv.shape == (100,)
        assert np.allclose(f0, 440.0)
        assert np.allclose(vuv.astype(np.float32), 0.95, atol=1e-2)


def test_download_hspe_invalid_variant():
    with pytest.raises(ValueError, match="Unknown HSPE variant"):
        download_hspe("invalid")


def test_hspe_predictor_missing_file():
    with pytest.raises(FileNotFoundError):
        HSPEPredictor("/nonexistent/hspe_offline.onnx")


def test_hspe_predictor_crossfaded_rolling_windows():
    """Long audio (>250 frames) uses crossfaded rolling windows without GRU drift."""
    pred = HSPEPredictor.__new__(HSPEPredictor)
    pred._pkg_detector = None
    pred._windowed_offline = False
    pred.causal = False
    pred._fast_left_frames = 151
    pred._bounded = pred._local_rms = False
    pred._stateful = False

    calls = []

    def fake_run(audio, fmin, fmax, history, save_state):
        assert history is None
        assert save_state is False
        m = max(1, len(audio) // 160)
        calls.append(m)
        return np.full(m, 440.0, dtype=np.float32), np.full(m, 0.9, dtype=np.float32), None

    pred._run_window = fake_run
    wav = np.full(16000 * 6, 0.1, dtype=np.float32)  # 600 frames (> 250)
    f0, conf = pred.infer_100hz(wav, n_frames=600)
    assert len(calls) >= 3
    assert f0.shape == (600,)
    assert conf.shape == (600,)
    assert np.allclose(f0, 440.0, atol=1e-3)
    assert np.allclose(conf, 0.9, atol=1e-4)


def test_fast_long_file_carries_only_committed_states():
    pred = HSPEPredictor.__new__(HSPEPredictor)
    pred._pkg_detector = None
    pred._windowed_offline = False
    pred.causal = pred._bounded = pred._stateful = True
    pred._fast_left_frames = 151
    starts = []

    def run(audio, fmin, fmax, history, save_state):
        start = int(audio[0])
        starts.append(start)
        if start:
            np.testing.assert_array_equal(history[0, :, 0], np.arange(start, start + 151))
        else:
            assert history is None
        frames = audio[::160]
        states = frames[None, :, None] if save_state else None
        return np.full_like(frames, 220), np.full_like(frames, 0.9), states

    pred._run_window = run
    wav = np.repeat(np.arange(6001, dtype=np.float32), 160)
    pitch, conf = pred.infer_100hz(wav, 6001)
    assert starts == [0, 2849, 5849]
    np.testing.assert_allclose(pitch, 220)
    np.testing.assert_allclose(conf, 0.9)
