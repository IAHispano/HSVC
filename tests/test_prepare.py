"""Tests for HSVC-native unified dataset preparation (slicing, calibration, QA, batching, train auto-detect)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from hsvc.vc.prepare import (
    _build_length_buckets,
    apply_zero_phase_highpass,
    audit_clip_acoustics,
    calibrate_audio_active_rms,
    compute_clip_quality_score,
    fuse_hybrid_pitch,
    slice_audio_hsvc,
    summarize_dataset_qa,
)
from hsvc.vc.train import CachedHSVCDataset


class TestHSVCPrepareDSP(unittest.TestCase):
    def setUp(self):
        self.sr = 48000

    def _make_tone(self, sec: float, freq: float = 220.0, amp: float = 0.25) -> np.ndarray:
        t = np.arange(int(round(sec * self.sr)), dtype=np.float32) / self.sr
        return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    def test_active_rms_calibration_preserves_dynamics_and_ignores_silence(self):
        # Quiet active speech (-32 dBFS) plus 2s of -65 dBFS room noise
        rng = np.random.default_rng(42)
        noise = (rng.standard_normal(self.sr * 2).astype(np.float32) * 10 ** (-65 / 20))
        speech = self._make_tone(2.0, freq=200.0, amp=0.04)
        wav = np.concatenate([noise, speech, noise])

        cal, gain_db = calibrate_audio_active_rms(wav, self.sr, mode="active_rms", target_rms_db=-20.0)
        self.assertIsNotNone(cal)
        self.assertGreater(gain_db, 5.0)
        self.assertLessEqual(float(np.max(np.abs(cal))), 0.892)

        # Pure noise-only clip must NOT be boosted (prevents boosting room floor toward -3 dBFS)
        quiet_only = (rng.standard_normal(self.sr * 2).astype(np.float32) * 10 ** (-62 / 20))
        cal_q, gain_q = calibrate_audio_active_rms(quiet_only, self.sr, mode="active_rms")
        self.assertIsNotNone(cal_q)
        self.assertAlmostEqual(gain_q, 0.0, places=5)
        self.assertLess(float(np.max(np.abs(cal_q))), 0.01)

    def test_zero_phase_highpass_attenuates_rumble(self):
        rumble = self._make_tone(1.0, freq=18.0, amp=0.5)
        voice = self._make_tone(1.0, freq=440.0, amp=0.25)
        filtered = apply_zero_phase_highpass(rumble + voice, self.sr, cutoff_hz=45.0)
        # 18 Hz rumble strongly reduced while 440 Hz voice preserved
        rms_rumble_out = float(np.sqrt(np.mean(apply_zero_phase_highpass(rumble, self.sr, 45.0) ** 2)))
        rms_voice_in = float(np.sqrt(np.mean(voice ** 2)))
        rms_voice_out = float(np.sqrt(np.mean(apply_zero_phase_highpass(voice, self.sr, 45.0) ** 2)))
        self.assertLess(rms_rumble_out, 0.03)
        self.assertAlmostEqual(rms_voice_out / rms_voice_in, 1.0, delta=0.05)
        self.assertEqual(filtered.shape, rumble.shape)

    def test_pause_aware_slicer_splits_on_silence_and_tapers_edges(self):
        sil = np.zeros(int(self.sr * 1.2), dtype=np.float32)
        p1 = self._make_tone(2.5, 220.0, 0.2)
        p2 = self._make_tone(3.0, 330.0, 0.2)
        wav = np.concatenate([sil, p1, sil, p2, sil])

        slices = slice_audio_hsvc(wav, self.sr, mode="Automatic", min_sec=1.0, max_sec=8.0)
        self.assertEqual(len(slices), 2)
        for sl in slices:
            # 10 ms edge taper ensures smooth zero boundaries (no hard-cut click)
            self.assertLess(abs(float(sl[0])), 1e-4)
            self.assertLess(abs(float(sl[-1])), 1e-4)
            self.assertGreaterEqual(len(sl) / self.sr, 2.0)

    def test_long_continuous_phrase_splits_at_energy_dip(self):
        # 12s continuous singing with a clear quiet breath dip at t = 6.5s
        t = np.arange(self.sr * 12, dtype=np.float32) / self.sr
        env = np.ones_like(t) * 0.25
        dip = (t >= 6.4) & (t <= 6.6)
        env[dip] = 0.02
        wav = (env * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

        slices = slice_audio_hsvc(wav, self.sr, mode="Automatic", min_sec=1.0, max_sec=8.0)
        self.assertEqual(len(slices), 2)
        # First slice should end right around the 6.5s energy dip (not blindly at 3.0s or 8.0s)
        first_sec = len(slices[0]) / self.sr
        self.assertGreater(first_sec, 6.2)
        self.assertLess(first_sec, 6.8)

    def test_simple_slicer_keeps_trailing_segment(self):
        wav = self._make_tone(8.0, 260.0, 0.2)
        slices = slice_audio_hsvc(wav, self.sr, mode="Simple", min_sec=1.0, chunk_len=6.0, overlap_len=0.3)
        self.assertEqual(len(slices), 2)
        self.assertAlmostEqual(len(slices[0]) / self.sr, 6.0, delta=0.02)
        self.assertAlmostEqual(len(slices[1]) / self.sr, 2.3, delta=0.05)

    def test_acoustic_qa_detects_bandlimited_vs_fullband_and_clipping(self):
        rng = np.random.default_rng(7)
        # Fullband noise + voice
        fullband = (rng.standard_normal(self.sr * 2).astype(np.float32) * 0.1)
        qa_full = audit_clip_acoustics(fullband, self.sr, orig_sr=48000)
        self.assertGreater(qa_full["effective_bw_hz"], 18000.0)

        # Bandlimited (16 kHz upsampled to 48 kHz)
        import soxr

        bandlim = soxr.resample(
            soxr.resample(fullband, self.sr, 16000, quality="HQ"),
            16000,
            self.sr,
            quality="HQ",
        ).astype(np.float32)
        qa_bl = audit_clip_acoustics(bandlim, self.sr, orig_sr=48000)
        self.assertLess(qa_bl["effective_bw_hz"], 9000.0)

        # Clipped audio
        clipped = np.clip(self._make_tone(2.0, 220.0, 2.0), -1.0, 1.0)
        qa_clip = audit_clip_acoustics(clipped, self.sr, orig_sr=48000)
        self.assertGreater(qa_clip["clip_ratio"], 0.1)

        summary = summarize_dataset_qa([qa_bl, qa_bl, qa_clip], target_sr=48000, source_files_total=3)
        warnings_text = " ".join(summary["warnings"]).lower()
        self.assertIn("bandlimited", warnings_text)
        self.assertIn("clipping", warnings_text)

    def test_length_bucketing_enforces_tight_pad_ratio(self):
        items = [{"n_frames": nf} for nf in [200, 203, 205, 500, 505, 510, 800]]
        buckets = _build_length_buckets(items, max_batch_size=4, max_pad_ratio=0.03)
        # Should group [200,203,205], [500,505,510], [800]
        self.assertEqual([len(b) for b in buckets], [3, 3, 1])

    def test_cached_dataset_ram_cache_and_continuous_vuv(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_p = os.path.join(tmp, "clip0.flac")
            feat_dir = os.path.join(tmp, "features")
            os.makedirs(feat_dir, exist_ok=True)
            n_frames = 100
            hop = 480
            wav = self._make_tone(1.0, 220.0, 0.2)[: n_frames * hop]
            sf.write(wav_p, wav, self.sr, subtype="PCM_16")

            c50 = np.random.randn(50, 768).astype(np.float32) * 0.5
            scale = (np.max(np.abs(c50), axis=1, keepdims=True) / 127.0).clip(min=1e-6)
            cq = np.clip(np.round(c50 / scale), -127, 127).astype(np.int8)
            vuv_continuous = np.linspace(0.05, 0.95, n_frames, dtype=np.float16)
            np.savez(
                os.path.join(feat_dir, "clip0.npz"),
                content_q=cq,
                content_scale=scale.squeeze(1).astype(np.float16),
                f0_100hz=np.full(n_frames, 220.0, dtype=np.float32),
                vuv_conf=vuv_continuous,
                energy_db=np.full(n_frames, -20.0, dtype=np.float16),
                hf_energy_db=np.full(n_frames, -35.0, dtype=np.float16),
                n_frames=np.int32(n_frames),
            )
            items = [{"id": "clip0", "path": wav_p, "sid": 0, "duration": 1.0}]
            ds = CachedHSVCDataset(
                items,
                feat_dir,
                sr=self.sr,
                hop_in=hop,
                crop_frames=80,
                silence_aug_prob=0.0,
                gain_aug_db=0.0,
                cache_in_ram=True,
            )
            sample1 = ds[0]
            self.assertIn(0, ds._cache)
            # Continuous vuv_conf is preserved (not binarized to {0, 1})
            vuv_t = sample1[2]
            mid_vals = vuv_t[(vuv_t > 0.1) & (vuv_t < 0.9)]
            self.assertGreater(len(mid_vals), 10)

    def test_quality_scoring_and_quarantine_rules(self):
        clean_qa = {"snr_db": 35.0, "clip_ratio": 0.0, "silence_ratio": 0.15, "active_rms_db": -20.0}
        q_clean, r_clean = compute_clip_quality_score(clean_qa)
        self.assertEqual(q_clean, 1.0)
        self.assertIsNone(r_clean)

        noisy_qa = {"snr_db": 12.0, "clip_ratio": 0.0, "silence_ratio": 0.2, "active_rms_db": -22.0}
        q_noisy, r_noisy = compute_clip_quality_score(noisy_qa)
        self.assertLess(q_noisy, 0.85)
        self.assertIsNone(r_noisy)  # Down-weighted, not discarded

        broken_clip = {"snr_db": 25.0, "clip_ratio": 0.12, "silence_ratio": 0.1, "active_rms_db": -12.0}
        _, r_clip = compute_clip_quality_score(broken_clip)
        self.assertEqual(r_clip, "heavy_clipping")

        broken_noise = {"snr_db": 3.5, "clip_ratio": 0.0, "silence_ratio": 0.5, "active_rms_db": -45.0}
        _, r_noise = compute_clip_quality_score(broken_noise)
        self.assertEqual(r_noise, "severe_noise")

    def test_hybrid_pitch_fusion_preserves_soft_onsets_suppresses_weak_blips_and_recovers_high_register(self):
        # Frame 0: strong agreement at 220 Hz
        # Frame 1: weak single-model RMVPE noise blip (r_v=0.08 < 0.12, Swift unvoiced) -> suppressed
        # Frame 2: soft voiced onset where both agree within 100 cents (r_v=0.18, s_v=0.22) -> preserved!
        # Frame 3: soprano 1350 Hz (RMVPE octave-folded to 675 Hz) -> recovered from SwiftF0
        f0_r = np.array([220.0, 180.0, 175.0, 675.0], dtype=np.float32)
        vuv_r = np.array([0.92, 0.08, 0.18, 0.85], dtype=np.float32)
        f0_s = np.array([221.0, 0.0, 176.0, 1350.0], dtype=np.float32)
        vuv_s = np.array([0.95, 0.02, 0.22, 0.90], dtype=np.float32)

        f0_h, vuv_h = fuse_hybrid_pitch(f0_r, vuv_r, f0_s, vuv_s)
        self.assertGreater(float(f0_h[0]), 220.0)
        self.assertLess(float(f0_h[0]), 221.0)
        self.assertEqual(float(f0_h[1]), 0.0)
        self.assertLess(float(vuv_h[1]), 0.12)
        self.assertGreater(float(f0_h[2]), 175.0)
        self.assertLess(float(f0_h[2]), 176.0)
        self.assertAlmostEqual(float(f0_h[3]), 1350.0, places=1)
        self.assertGreater(float(vuv_h[3]), 0.85)

    def test_pretrain_dataset_highpass_gain_and_quality_sampling(self):
        from hsvc.vocoder.losses import compute_sub_f0_noise_loss
        from hsvc.vc.pretrain import PretrainHSVCDataset, compute_xlsr_sampling_weights
        from hsvc.vc.prepare import _discover_audio_files

        with tempfile.TemporaryDirectory() as tmp:
            spk_a = os.path.join(tmp, "speech_vctk", "p229")
            spk_h = os.path.join(tmp, "speech_vctk", "p225")
            os.makedirs(spk_a, exist_ok=True)
            os.makedirs(spk_h, exist_ok=True)
            wav = self._make_tone(1.2, freq=220.0, amp=0.1) + self._make_tone(1.2, freq=20.0, amp=0.2)
            p_a = os.path.join(spk_a, "a.flac")
            p_h = os.path.join(spk_h, "h.flac")
            sf.write(p_a, wav, self.sr, subtype="PCM_16")
            sf.write(p_h, wav, self.sr, subtype="PCM_16")

            entries, spk_map = _discover_audio_files(tmp, holdout_speakers=["p225"])
            self.assertEqual(len(spk_map), 1)
            self.assertTrue(any(e["is_holdout"] for e in entries))
            self.assertTrue(any(not e["is_holdout"] for e in entries))

            feat_dir = os.path.join(tmp, "feats")
            os.makedirs(feat_dir, exist_ok=True)
            n_f = 100
            np.savez(
                os.path.join(feat_dir, "clip_ok.npz"),
                content_q=np.zeros((50, 768), dtype=np.int8),
                content_scale=np.ones((50,), dtype=np.float16),
                f0_100hz=np.full(n_f, 300.0, dtype=np.float32),
                vuv_conf=np.ones(n_f, dtype=np.float16),
                energy_db=np.full(n_f, -20.0, dtype=np.float16),
                hf_energy_db=np.full(n_f, -50.0, dtype=np.float16),
                n_frames=np.int32(n_f),
            )
            items = [
                {"id": "clip_ok", "path": p_a, "domain": "speech_vctk", "lang": "en", "duration": 1.2, "sid": 0, "gain_db": 6.0, "quality_score": 1.0},
                {"id": "clip_ok", "path": p_a, "domain": "speech_vctk", "lang": "en", "duration": 1.2, "sid": 0, "gain_db": 0.0, "quality_score": 0.4},
                {"id": "clip_q", "path": p_a, "domain": "speech_vctk", "lang": "en", "duration": 1.2, "sid": 0, "quarantine_reason": "heavy_clipping"},
            ]
            ds = PretrainHSVCDataset(items, feat_dir, sample_rate=self.sr, crop_frames=80, silence_aug_prob=0.0, gain_aug_db=0.0, highpass_hz=45.0)
            self.assertEqual(len(ds), 2)
            w, _, _ = compute_xlsr_sampling_weights(ds.items)
            self.assertGreater(w[0], w[1] * 2.0)

            _, f0_t, _, e_t, _, wav_t, _ = ds[0]
            self.assertEqual(wav_t.shape[-1], 80 * 480)
            loss_sub = compute_sub_f0_noise_loss(wav_t.unsqueeze(0), wav_t.unsqueeze(0), f0_t.unsqueeze(0), e_t.unsqueeze(0), self.sr, 480)
            self.assertAlmostEqual(float(loss_sub.item()), 0.0, places=5)

    def test_auto_effective_sample_rate_ignores_hf_noise_and_adapts_arbitrary_sr(self):
        """Verify Auto-SR rejects stationary HF hiss above a true voice cutoff and adapts to arbitrary rates (e.g. 34k/40k)."""
        from scipy.signal import butter, sosfiltfilt
        from hsvc.audio import detect_dataset_sample_rate
        from hsvc.vc.model import HSVCConfig, HSVCGenerator

        rng = np.random.default_rng(123)
        sr = 48000
        dur = 4.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / sr
        # Realistic speech-like envelope: active phrases alternating with pauses
        env = ((np.sin(2.0 * np.pi * 1.1 * t) > -0.1).astype(np.float32))
        # Modulated broadband speech + sibilant bursts across full 0..24 kHz
        raw_voice = env * (
            0.35 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 660.0 * t)
            + 0.08 * rng.standard_normal(n).astype(np.float32)
        )
        # 1. 40k voice (cutoff 19.5 kHz) + stationary -46 dBFS noise in 20–24 kHz inside a 48 kHz file -> must pick 40000!
        sos_lp40 = butter(10, 19500.0 / 24000.0, btype="low", output="sos")
        sos_hp20 = butter(10, 20200.0 / 24000.0, btype="high", output="sos")
        v40 = sosfiltfilt(sos_lp40, raw_voice).astype(np.float32)
        hiss = sosfiltfilt(sos_hp20, rng.standard_normal(n).astype(np.float32)).astype(np.float32)
        hiss = hiss / (np.sqrt(np.mean(hiss ** 2)) + 1e-9) * (10.0 ** (-46.0 / 20.0))

        # 2. Arbitrary 34k voice (cutoff 16.5 kHz) + stationary noise above 17 kHz inside 48 kHz -> must pick 34000!
        sos_lp34 = butter(10, 16500.0 / 24000.0, btype="low", output="sos")
        sos_hp17 = butter(10, 17200.0 / 24000.0, btype="high", output="sos")
        v34 = sosfiltfilt(sos_lp34, raw_voice).astype(np.float32)
        hiss34 = sosfiltfilt(sos_hp17, rng.standard_normal(n).astype(np.float32)).astype(np.float32)
        hiss34 = hiss34 / (np.sqrt(np.mean(hiss34 ** 2)) + 1e-9) * (10.0 ** (-46.0 / 20.0))

        with tempfile.TemporaryDirectory() as td:
            p48 = os.path.join(td, "full48.wav")
            p40 = os.path.join(td, "v40_plus_hiss.wav")
            p34 = os.path.join(td, "v34_plus_hiss.wav")
            sf.write(p48, raw_voice, sr)
            sf.write(p40, np.clip(v40 + hiss, -1.0, 1.0), sr)
            sf.write(p34, np.clip(v34 + hiss34, -1.0, 1.0), sr)

            r48 = detect_dataset_sample_rate(p48)
            r40 = detect_dataset_sample_rate(p40)
            r34 = detect_dataset_sample_rate(p34)
            self.assertEqual(r48["selected_sr"], 48000, r48)
            self.assertEqual(r40["selected_sr"], 40000, r40)
            self.assertEqual(r34["selected_sr"], 34000, r34)

        # Verify HSVCGenerator adapts cleanly to arbitrary non-standard 34,000 Hz!
        gen = HSVCGenerator(HSVCConfig(n_enc_layers=2, n_dec_1d_layers=1, n_spec_2d_layers=1, hidden_dim=32, bottleneck_dim=16, content_dim=32, spk_dim=16, num_protos=4, spec_2d_channels=16, n_erb_bands=64, erb_2d_bins=32, spec_2d_causal_norm=True, use_soft_limiter=True)).eval()
        gen.adapt_sample_rate(34000)
        self.assertEqual(gen.config.sample_rate, 34000)
        self.assertEqual(gen.config.hop_in, 340)
        self.assertEqual(gen.config.hop_dec, 170)
        with torch.inference_mode():
            y = gen(
                torch.randn(1, 20, 32),
                torch.full((1, 20), 220.0),
                torch.ones(1, 20),
                torch.full((1, 20), -18.0),
                torch.full((1, 20), -28.0),
                torch.tensor([0]),
            )
        self.assertEqual(y.shape, (1, 1, 20 * 340))
        self.assertTrue(torch.isfinite(y).all())

    def test_prepare_dataset_hsvc_accepts_auto_sample_rate(self):
        """Regression test: `hsvc prepare --sample-rate auto` must resolve Auto-SR instead of raising ValueError."""
        from unittest.mock import patch
        from scipy.signal import butter, sosfiltfilt
        import hsvc.vc.prepare as prep_mod

        class _DummyEmbedder(torch.nn.Module):
            def forward(self, wav_16k, attention_mask=None):
                b, n = wav_16k.shape
                t = max(1, n // 320)
                return {"last_hidden_state": torch.zeros((b, t, 768), dtype=torch.float32, device=wav_16k.device)}

        class _DummyRMVPE:
            def __init__(self, *args, **kwargs):
                pass

            def mel_extractor(self, audio_t, center=True):
                b, n = audio_t.shape
                t = max(1, n // 160)
                return torch.zeros((b, 128, t), dtype=torch.float32, device=audio_t.device)

            def mel2hidden(self, mel):
                b, _, t = mel.shape
                return torch.full((b, t, 360), 0.9, dtype=torch.float32, device=mel.device)

            def decode(self, hidden_np, thred=0.03):
                return np.full(hidden_np.shape[0], 220.0, dtype=np.float32)

        rng = np.random.default_rng(99)
        sr = 48000
        n = int(sr * 3.0)
        t = np.arange(n, dtype=np.float32) / sr
        env = ((np.sin(2.0 * np.pi * 1.1 * t) > -0.1).astype(np.float32))
        raw_voice = env * (
            0.35 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 660.0 * t)
            + 0.08 * rng.standard_normal(n).astype(np.float32)
        )
        sos_lp34 = butter(10, 16500.0 / 24000.0, btype="low", output="sos")
        v34 = sosfiltfilt(sos_lp34, raw_voice).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            ds_dir = os.path.join(td, "dataset")
            exp_dir = os.path.join(td, "exp")
            os.makedirs(ds_dir, exist_ok=True)
            sf.write(os.path.join(ds_dir, "clip.wav"), np.clip(v34, -1.0, 1.0), sr)

            with (
                patch.object(prep_mod, "load_embedder", return_value=_DummyEmbedder()),
                patch.object(prep_mod, "download_rmvpe", return_value="dummy_rmvpe.pt"),
                patch.object(prep_mod, "RMVPE0Predictor", _DummyRMVPE),
            ):
                prep_mod.main(
                    [
                        "--dataset-dir", ds_dir,
                        "--exp-dir", exp_dir,
                        "--sample-rate", "auto",
                        "--f0-method", "rmvpe",
                        "--device", "cpu",
                        "--workers", "1",
                        "--cut-mode", "Skip",
                    ]
                )

            manifest_path = os.path.join(exp_dir, "hsvc_prepared", "manifest.json")
            qa_path = os.path.join(exp_dir, "hsvc_prepared", "dataset_qa.json")
            self.assertTrue(os.path.isfile(manifest_path))
            self.assertTrue(os.path.isfile(qa_path))
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            with open(qa_path, encoding="utf-8") as f:
                qa = json.load(f)
            from hsvc.audio import detect_dataset_sample_rate

            expected_sr = detect_dataset_sample_rate(ds_dir, max_sr=48000)["selected_sr"]
            self.assertGreaterEqual(expected_sr, 16000)
            self.assertLess(expected_sr, 48000)
            self.assertEqual(manifest["sample_rate"], expected_sr)
            self.assertEqual(qa["sample_rate"], expected_sr)
            self.assertEqual(qa["target_sample_rate"], expected_sr)
            self.assertEqual(qa["auto_sr"]["selected_sr"], expected_sr)


if __name__ == "__main__":
    unittest.main()
