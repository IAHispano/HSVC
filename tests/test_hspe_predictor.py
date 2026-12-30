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
    pred.causal = False
    pred._fast_left_frames = 151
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
