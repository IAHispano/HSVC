"""HSVC-native unified dataset preparation: pause-aware slicing, active-RMS calibration,
acoustic quality auditing, and single-pass batched GPU feature extraction.

Produces compact sharded ``.npz`` features (int8+fp16 ContentVec, RMVPE F0,
continuous ``vuv_conf``, 100 Hz ``energy_db`` and ``hf_energy_db``) alongside
lossless audio slices, ``manifest.json``, and ``dataset_qa.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf
import soxr
import torch
from scipy import signal

from hsvc.audio import compute_energy_100hz_torch, detect_dataset_sample_rate
from hsvc.hub import download_hspe, download_rmvpe, download_swiftf0, load_embedder
from hsvc.vc.predictors.hspe import HSPEPredictor
from hsvc.vc.predictors.rmvpe import RMVPE0Predictor
from hsvc.vc.predictors.swiftf0 import SwiftF0Predictor
from hsvc.vc.prepare_pretrain import (
    _infer_lang_from_domain,
    feat_path_for,
    pad_or_trim_1d,
    quantize_content_int8,
)

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus", ".aac")
F0_METHODS = ("rmvpe", "rmvpe_high", "swiftf0", "hybrid", "hspe", "hspe_fast")


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def load_audio_mono(path: str, target_sr: int) -> Tuple[np.ndarray, int]:
    """Load an audio file as mono float32 at ``target_sr``, returning ``(wav, orig_sr)``."""
    wav: Optional[np.ndarray] = None
    orig_sr: int = target_sr
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        wav = np.asarray(data, dtype=np.float32)
        orig_sr = int(sr)
    except Exception:
        try:
            import torchaudio

            t_wav, sr = torchaudio.load(path)
            wav = t_wav.float().numpy()
            if wav.ndim == 2:
                wav = wav.mean(axis=0)
            orig_sr = int(sr)
        except Exception as exc:
            raise RuntimeError(f"Failed to decode audio file '{path}': {exc}") from exc

    if wav.ndim > 1:
        # soundfile returns [T, C], torchaudio already collapsed above
        if wav.shape[1] <= wav.shape[0]:
            wav = wav.mean(axis=1)
        else:
            wav = wav.mean(axis=0)
    wav = np.ascontiguousarray(wav, dtype=np.float32)

    if wav.size == 0 or not np.isfinite(wav).all():
        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

    if orig_sr != target_sr and wav.size > 0:
        wav = soxr.resample(wav, orig_sr, target_sr, quality="HQ").astype(np.float32)
    return wav, orig_sr


def apply_zero_phase_highpass(
    wav: np.ndarray,
    sr: int,
    cutoff_hz: float = 45.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter to remove DC rumble without phase distortion."""
    if wav.size < 32 or cutoff_hz <= 0.0 or cutoff_hz >= 0.45 * sr:
        return wav
    sos = signal.butter(order, cutoff_hz, btype="high", fs=sr, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), max(0, wav.size - 1))
    if padlen < 1:
        return wav
    return signal.sosfiltfilt(sos, wav, padlen=padlen).astype(np.float32)


def _frame_rms_db(wav: np.ndarray, sr: int, hop_ms: float = 10.0) -> np.ndarray:
    """Compute per-frame RMS energy in dBFS on a 10 ms grid."""
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    n_frames = len(wav) // hop
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)) + 1e-12))
        return np.array([20.0 * math.log10(max(rms, 1e-6))], dtype=np.float32)
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    power = np.mean(frames.astype(np.float64) ** 2, axis=1)
    return (10.0 * np.log10(np.maximum(power, 1e-12))).astype(np.float32)


def calibrate_audio_active_rms(
    wav: np.ndarray,
    sr: int,
    mode: str = "active_rms",
    target_rms_db: float = -20.0,
    peak_limit: float = 0.89125,  # -1.0 dBFS
    max_gain_db: float = 18.0,
) -> Tuple[Optional[np.ndarray], float]:
    """Calibrate loudness while preserving natural within-utterance dynamics and silence floor.

    Unlike legacy per-chunk peak normalization (which boosts quiet breaths/room-noise slices
    toward -3 dBFS and warps HSVC's ``E_dB`` silence gate), active-RMS calibration measures
    only speech/singing active frames and applies a single linear gain to the entire file.
    """
    if wav.size == 0:
        return None, 0.0

    # Remove DC offset cleanly
    out = (wav - float(np.mean(wav, dtype=np.float64))).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if not np.isfinite(peak) or peak > 2.5:
        return None, 0.0
    if peak < 1e-6:
        return out, 0.0

    norm_mode = (mode or "active_rms").strip().lower()
    if norm_mode in ("none", "off", "false"):
        return out, 0.0

    frame_db = _frame_rms_db(out, sr)
    p10 = float(np.percentile(frame_db, 10))
    active_thresh = max(p10 + 10.0, -50.0)
    active_mask = frame_db > active_thresh
    if int(np.sum(active_mask)) < max(3, int(0.05 * len(frame_db))):
        # Near-silent clip: do not boost background noise
        return out, 0.0

    active_power = np.power(10.0, frame_db[active_mask].astype(np.float64) / 10.0)
    active_rms_db = 10.0 * math.log10(max(float(np.mean(active_power)), 1e-12))
    if active_rms_db < -55.0:
        return out, 0.0

    gain_db = float(np.clip(target_rms_db - active_rms_db, -max_gain_db, max_gain_db))
    gain = float(10.0 ** (gain_db / 20.0))

    # Linear peak headroom guard (never clips, preserves dynamics)
    if peak * gain > peak_limit:
        gain = peak_limit / peak
        gain_db = 20.0 * math.log10(max(gain, 1e-8))

    return (out * gain).astype(np.float32), gain_db


def _apply_edge_taper(wav: np.ndarray, sr: int, taper_ms: float = 10.0) -> np.ndarray:
    """Apply a raised-cosine edge fade-in/out to prevent boundary click transients."""
    n = int(round(sr * taper_ms / 1000.0))
    if n <= 1 or len(wav) < 2 * n:
        return wav
    out = wav.copy()
    ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32)))).astype(np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _split_long_segment_at_min_energy(
    wav: np.ndarray,
    sr: int,
    max_sec: float,
    min_sec: float,
) -> List[np.ndarray]:
    """Split a long continuous speech/singing segment at local energy minima instead of hard cuts."""
    max_samples = max(1, int(round(max_sec * sr)))
    min_samples = max(1, int(round(min_sec * sr)))
    if len(wav) <= max_samples:
        return [wav]

    hop = max(1, int(round(sr * 0.01)))
    slices: List[np.ndarray] = []
    start = 0
    total = len(wav)
    while start < total:
        rem = total - start
        if rem <= max_samples:
            tail = wav[start:]
            if len(tail) >= min_samples or not slices:
                slices.append(tail)
            break

        # Search [65%, 100%] of max_sec for the quietest 10 ms energy valley
        search_lo = start + int(round(max(min_sec, 0.65 * max_sec) * sr))
        search_hi = min(total, start + max_samples)
        if search_hi - search_lo < 2 * hop:
            cut = search_hi
        else:
            seg = wav[search_lo:search_hi]
            frame_db = _frame_rms_db(seg, sr, hop_ms=10.0)
            # Smooth over 50 ms so we pick true dip/breath, not a single zero-crossing
            if len(frame_db) >= 5:
                kernel = np.ones(5, dtype=np.float32) / 5.0
                smooth_db = np.convolve(frame_db, kernel, mode="same")
            else:
                smooth_db = frame_db
            min_idx = int(np.argmin(smooth_db))
            cut = search_lo + min_idx * hop + hop // 2
            cut = max(search_lo, min(cut, search_hi))

        # Avoid leaving a tiny unusable stub at the very end
        if total - cut < min_samples and total - start <= int(round(1.25 * max_samples)):
            slices.append(wav[start:])
            break
        slices.append(wav[start:cut])
        start = cut
    return slices


def slice_audio_hsvc(
    wav: np.ndarray,
    sr: int,
    mode: str = "Automatic",
    min_sec: float = 1.0,
    max_sec: float = 8.0,
    chunk_len: float = 6.0,
    overlap_len: float = 0.3,
    min_silence_ms: float = 250.0,
    keep_margin_ms: float = 150.0,
    taper_ms: float = 10.0,
) -> List[np.ndarray]:
    """Slice mono audio for HSVC training without mid-phoneme hard chops.

    Modes:
      - ``"Automatic"`` (default): Adaptive pause-aware phrase slicing with natural onset/release
        margins, greedy merging up to ``max_sec``, local-minimum splitting for long singing notes,
        and 10 ms raised-cosine edge tapers.
      - ``"Simple"``: Fixed-length chunks (``chunk_len`` / ``overlap_len``) with edge tapers,
        preserving valid trailing audio >= ``min_sec``.
      - ``"Skip"``: Returns the input clip intact (with edge taper only if ends are non-zero).
    """
    if wav.size == 0:
        return []

    cut_mode = (mode or "Automatic").strip().lower()
    min_samples = max(int(round(sr * 0.25)), int(round(min_sec * sr)))

    if cut_mode == "skip":
        if len(wav) < int(round(sr * 0.25)):
            return []
        if abs(float(wav[0])) > 1e-3 or abs(float(wav[-1])) > 1e-3:
            return [_apply_edge_taper(wav, sr, taper_ms=taper_ms)]
        return [wav]

    if cut_mode == "simple":
        c_len = max(int(round(max(0.5, chunk_len) * sr)), min_samples)
        ov_len = max(0, min(int(round(max(0.0, overlap_len) * sr)), c_len // 2))
        step = max(1, c_len - ov_len)
        if len(wav) <= c_len:
            return [_apply_edge_taper(wav, sr, taper_ms=taper_ms)] if len(wav) >= min_samples else []
        out: List[np.ndarray] = []
        i = 0
        while i < len(wav):
            chunk = wav[i : i + c_len]
            if len(chunk) >= min_samples:
                out.append(_apply_edge_taper(chunk, sr, taper_ms=taper_ms))
            if i + c_len >= len(wav):
                break
            i += step
        return out

    # Default: "Automatic" pause-aware phrase slicer
    hop = max(1, int(round(sr * 0.01)))  # 10 ms
    frame_db = _frame_rms_db(wav, sr, hop_ms=10.0)
    n_frames = len(frame_db)
    if n_frames < 25:
        return [_apply_edge_taper(wav, sr, taper_ms=taper_ms)] if len(wav) >= min_samples else []

    p10 = float(np.percentile(frame_db, 10))
    p85 = float(np.percentile(frame_db, 85))
    if p85 < -58.0:
        # Pure silence file
        return []

    sil_thresh = min(max(p10 + 8.0, -58.0), -36.0, p85 - 16.0)
    is_silent = frame_db < sil_thresh

    min_sil_frames = max(5, int(round(min_silence_ms / 10.0)))
    margin_frames = max(2, int(round(keep_margin_ms / 10.0)))

    # Find contiguous silent intervals >= min_sil_frames
    sil_runs: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for idx, flag in enumerate(is_silent):
        if flag and run_start is None:
            run_start = idx
        elif not flag and run_start is not None:
            if idx - run_start >= min_sil_frames:
                sil_runs.append((run_start, idx))
            run_start = None
    if run_start is not None and n_frames - run_start >= min_sil_frames:
        sil_runs.append((run_start, n_frames))

    # Build active speech/singing intervals between silent runs, keeping natural margin
    active_spans: List[Tuple[int, int]] = []
    cur = 0
    for s0, s1 in sil_runs:
        if s0 > cur:
            span_start = max(0, cur - margin_frames) if cur > 0 else max(0, cur)
            span_end = min(n_frames, s0 + margin_frames)
            if span_end > span_start:
                active_spans.append((span_start, span_end))
        cur = s1
    if cur < n_frames:
        span_start = max(0, cur - margin_frames) if cur > 0 else 0
        active_spans.append((span_start, n_frames))

    if not active_spans:
        active_spans = [(0, n_frames)]

    # Greedily merge nearby spans up to max_sec (and <= 0.8s intervening gap)
    max_frames = max(50, int(round(max_sec * 100.0)))
    max_gap_frames = 80  # 0.8 s
    merged: List[Tuple[int, int]] = [active_spans[0]]
    for a, b in active_spans[1:]:
        pa, pb = merged[-1]
        if (a - pb) <= max_gap_frames and (b - pa) <= max_frames:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))

    # Materialize slices, splitting overly long continuous phrases at local energy minima
    slices: List[np.ndarray] = []
    for a, b in merged:
        s_a = a * hop
        s_b = min(len(wav), b * hop)
        seg = wav[s_a:s_b]
        if len(seg) < min_samples:
            continue
        for sub in _split_long_segment_at_min_energy(seg, sr, max_sec=max_sec, min_sec=min_sec):
            if len(sub) < min_samples:
                continue
            # Filter out dead-silence-only slices
            sub_db = _frame_rms_db(sub, sr, hop_ms=10.0)
            if float(np.percentile(sub_db, 90)) < -55.0:
                continue
            slices.append(_apply_edge_taper(sub, sr, taper_ms=taper_ms))

    # Fallback: if the whole file was short (< max_sec) and active, keep it intact
    if not slices and len(wav) >= int(round(sr * 0.5)) and p85 >= -55.0:
        slices.append(_apply_edge_taper(wav, sr, taper_ms=taper_ms))
    return slices


def audit_clip_acoustics(
    wav: np.ndarray,
    sr: int,
    orig_sr: Optional[int] = None,
) -> Dict[str, float]:
    """Compute lightweight acoustic QA metrics for a prepared clip."""
    if wav.size == 0:
        return {
            "duration_sec": 0.0,
            "orig_sr": float(orig_sr or sr),
            "active_rms_db": -100.0,
            "peak_db": -100.0,
            "snr_db": 0.0,
            "clip_ratio": 0.0,
            "silence_ratio": 1.0,
            "effective_bw_hz": 0.0,
            "hf_8k_ratio_db": -100.0,
        }

    frame_db = _frame_rms_db(wav, sr, hop_ms=10.0)
    p10 = float(np.percentile(frame_db, 10))
    p90 = float(np.percentile(frame_db, 90))
    active_mask = frame_db > max(p10 + 10.0, -50.0)
    if np.any(active_mask):
        active_pow = np.power(10.0, frame_db[active_mask].astype(np.float64) / 10.0)
        active_rms_db = 10.0 * math.log10(max(float(np.mean(active_pow)), 1e-12))
    else:
        active_rms_db = p90

    peak = float(np.max(np.abs(wav)))
    peak_db = 20.0 * math.log10(max(peak, 1e-6))
    clip_ratio = float(np.mean(np.abs(wav) >= 0.995))
    silence_ratio = float(np.mean(frame_db < -50.0))
    snr_db = max(0.0, p90 - p10)

    # Effective spectral bandwidth: highest frequency bin (<= 98% Nyquist) where the
    # median-smoothed log-PSD remains within 50 dB of the vocal reference band (0.3-3.5 kHz).
    # Avoids false positives from linear 99% energy on natural voice while catching 16 kHz
    # upsampled or heavily low-passed sources accurately.
    nperseg = min(2048, max(256, len(wav) // 4))
    if len(wav) >= 256:
        freqs, psd = signal.welch(wav, fs=sr, nperseg=nperseg)
        psd = np.maximum(psd, 1e-16)
        psd_db = 10.0 * np.log10(psd)
        ref_mask = (freqs >= 300.0) & (freqs <= 3500.0)
        ref_db = float(np.mean(psd_db[ref_mask])) if np.any(ref_mask) else float(np.max(psd_db))
        k = min(15, len(psd_db) if len(psd_db) % 2 == 1 else len(psd_db) - 1)
        med_db = signal.medfilt(psd_db, kernel_size=max(3, k))
        valid = (freqs <= 0.98 * (sr / 2.0)) & (med_db > (ref_db - 50.0))
        effective_bw_hz = float(freqs[valid][-1]) if np.any(valid) else 0.0
        low_pow = float(np.sum(psd[(freqs >= 100.0) & (freqs <= 4000.0)])) + 1e-15
        hf_pow = float(np.sum(psd[freqs >= 8000.0])) + 1e-15
        hf_8k_ratio_db = 10.0 * math.log10(hf_pow / low_pow)
    else:
        effective_bw_hz = 0.0
        hf_8k_ratio_db = -100.0

    return {
        "duration_sec": round(len(wav) / float(sr), 3),
        "orig_sr": float(orig_sr or sr),
        "active_rms_db": round(active_rms_db, 2),
        "peak_db": round(peak_db, 2),
        "snr_db": round(snr_db, 2),
        "clip_ratio": round(clip_ratio, 6),
        "silence_ratio": round(silence_ratio, 4),
        "effective_bw_hz": round(effective_bw_hz, 1),
        "hf_8k_ratio_db": round(hf_8k_ratio_db, 2),
    }


def compute_clip_quality_score(qa: Dict[str, float]) -> Tuple[float, Optional[str]]:
    """Score a slice in ``[0.2, 1.0]`` and flag objectively broken clips for optional quarantine."""
    snr = float(qa.get("snr_db", 30.0))
    clip_r = float(qa.get("clip_ratio", 0.0))
    sil_r = float(qa.get("silence_ratio", 0.0))
    act_rms = float(qa.get("active_rms_db", -20.0))

    reason: Optional[str] = None
    if clip_r > 0.05:
        reason = "heavy_clipping"
    elif sil_r > 0.90:
        reason = "mostly_silence"
    elif snr < 6.0 and act_rms < -38.0:
        reason = "severe_noise"

    score = 1.0
    if snr < 22.0:
        score -= 0.40 * min(1.0, max(0.0, (22.0 - snr) / 16.0))
    if clip_r > 0.002:
        score -= 0.35 * min(1.0, (clip_r - 0.002) / 0.048)
    if sil_r > 0.65:
        score -= 0.20 * min(1.0, (sil_r - 0.65) / 0.30)
    return round(float(np.clip(score, 0.20, 1.0)), 4), reason


def summarize_dataset_qa(
    clip_metrics: Sequence[Dict[str, float]],
    target_sr: int,
    source_files_total: int = 0,
    skipped_files: int = 0,
    quarantined_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Aggregate clip-level acoustic metrics into a concise dataset QA summary with warnings."""
    if not clip_metrics:
        return {
            "num_source_files": int(source_files_total),
            "skipped_files": int(skipped_files),
            "num_slices": 0,
            "total_duration_sec": 0.0,
            "target_sample_rate": int(target_sr),
            "warnings": ["No valid audio slices were produced."],
        }

    durs = np.array([m["duration_sec"] for m in clip_metrics], dtype=np.float64)
    bws = np.array([m["effective_bw_hz"] for m in clip_metrics], dtype=np.float64)
    snrs = np.array([m["snr_db"] for m in clip_metrics], dtype=np.float64)
    rms = np.array([m["active_rms_db"] for m in clip_metrics], dtype=np.float64)
    clips = np.array([m["clip_ratio"] for m in clip_metrics], dtype=np.float64)
    orig_srs = np.array([m["orig_sr"] for m in clip_metrics], dtype=np.float64)
    hf_ratios = np.array([m["hf_8k_ratio_db"] for m in clip_metrics], dtype=np.float64)

    total_sec = float(np.sum(durs))
    med_bw = float(np.median(bws))
    med_snr = float(np.median(snrs))
    med_rms = float(np.median(rms))
    med_orig_sr = float(np.median(orig_srs))
    frac_clipped = float(np.mean(clips > 0.001))
    frac_bandlimited = float(np.mean(bws < min(10000.0, 0.35 * target_sr)))

    warnings: List[str] = []
    if total_sec < 60.0:
        warnings.append(
            f"Short dataset ({total_sec:.1f}s total): fine-tuning works best with at least 2–10 minutes of clean audio."
        )
    if target_sr >= 32000 and med_orig_sr < 0.85 * target_sr:
        warnings.append(
            f"Source audio median native sample rate is {med_orig_sr/1000.0:.1f} kHz (< {target_sr/1000.0:.1f} kHz target); "
            f"upper spectrum above {med_orig_sr/2000.0:.1f} kHz is empty."
        )
    elif target_sr >= 32000 and frac_bandlimited > 0.35:
        warnings.append(
            f"{frac_bandlimited*100:.0f}% of slices appear bandlimited (median effective bandwidth {med_bw/1000.0:.1f} kHz, "
            f"likely upsampled or heavily compressed audio)."
        )
    if med_snr < 18.0:
        warnings.append(
            f"Low estimated SNR (median {med_snr:.1f} dB): noticeable background noise or reverb detected."
        )
    if frac_clipped > 0.10:
        warnings.append(
            f"{frac_clipped*100:.0f}% of slices show peak clipping (|x| >= 0.995)."
        )

    q_scores = np.array([m.get("quality_score", 1.0) for m in clip_metrics], dtype=np.float64)
    q_counts = dict(quarantined_counts or {})
    q_total = int(sum(q_counts.values()))
    if q_total > 0:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(q_counts.items()) if v > 0)
        warnings.append(f"Quarantined {q_total} corrupted/low-quality slice(s) ({detail}).")

    return {
        "num_source_files": int(source_files_total),
        "skipped_files": int(skipped_files),
        "quarantined_slices": q_total,
        "quarantined_reasons": q_counts,
        "num_slices": len(clip_metrics),
        "total_duration_sec": round(total_sec, 3),
        "total_duration_hms": _format_duration(total_sec),
        "target_sample_rate": int(target_sr),
        "median_orig_sr": round(med_orig_sr, 1),
        "median_slice_sec": round(float(np.median(durs)), 2),
        "median_active_rms_db": round(med_rms, 2),
        "median_snr_db": round(med_snr, 2),
        "median_effective_bw_hz": round(med_bw, 1),
        "median_hf_8k_ratio_db": round(float(np.median(hf_ratios)), 2),
        "median_quality_score": round(float(np.median(q_scores)), 3),
        "clipped_slice_fraction": round(frac_clipped, 4),
        "bandlimited_slice_fraction": round(frac_bandlimited, 4),
        "warnings": warnings,
    }


def _discover_audio_files(
    dataset_dir: str,
    single_speaker_name: Optional[str] = None,
    default_domain: str = "speech_custom",
    default_lang: str = "en",
    holdout_speakers: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Discover audio files across flat, 2-level speaker, or 3-level domain layouts."""
    root = os.path.abspath(dataset_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset directory does not exist: '{root}'")

    holdout_set = {str(s).strip() for s in (holdout_speakers or []) if str(s).strip()}
    audio_files = sorted(
        p
        for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in AUDIO_EXTS
    )
    if not audio_files:
        raise FileNotFoundError(f"No audio files ({AUDIO_EXTS}) found under '{root}'")

    entries: List[Dict[str, Any]] = []
    speaker_to_id: Dict[str, int] = {}

    for path in audio_files:
        rel = os.path.relpath(path, root)
        parts = rel.split(os.sep)
        explicit_sid: Optional[int] = None
        if single_speaker_name:
            domain = default_domain
            speaker = single_speaker_name
            explicit_sid = 0
        elif len(parts) >= 3:
            domain = parts[0]
            speaker = f"{domain}_{parts[1]}"
        elif len(parts) == 2:
            domain = default_domain
            speaker = parts[0]
            if speaker.isdigit():
                explicit_sid = int(speaker)
        else:
            domain = default_domain
            speaker = "speaker_0"
            explicit_sid = 0

        is_holdout = bool(
            holdout_set
            and (
                speaker in holdout_set
                or (len(parts) >= 2 and parts[-2] in holdout_set)
                or (len(parts) >= 3 and parts[1] in holdout_set)
            )
        )
        if is_holdout:
            sid_val = -1
        else:
            if speaker not in speaker_to_id:
                if explicit_sid is not None and explicit_sid not in speaker_to_id.values():
                    speaker_to_id[speaker] = explicit_sid
                else:
                    speaker_to_id[speaker] = len(speaker_to_id)
            sid_val = int(speaker_to_id[speaker])

        entries.append(
            {
                "src_path": os.path.abspath(path),
                "rel": rel,
                "speaker": speaker,
                "sid": sid_val,
                "is_holdout": is_holdout,
                "domain": domain,
                "lang": _infer_lang_from_domain(domain, default_lang=default_lang),
            }
        )
    return entries, speaker_to_id


def _build_length_buckets(
    items: Sequence[Dict[str, Any]],
    max_batch_size: int = 8,
    max_pad_ratio: float = 0.03,
    max_batch_seconds: float = 48.0,
) -> List[List[Dict[str, Any]]]:
    """Group clips sorted by length so zero-padding stays tiny (<= 3%) for ContentVec GroupNorm."""
    if max_batch_size <= 1 or len(items) <= 1:
        return [[it] for it in items]

    ordered = sorted(items, key=lambda x: x["n_frames"])
    buckets: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_min = 0
    for it in ordered:
        nf = int(it["n_frames"])
        if not cur:
            cur = [it]
            cur_min = nf
            continue
        pad_ratio = (nf - cur_min) / max(float(nf), 1.0)
        batch_secs = (len(cur) + 1) * (nf * 0.01)
        if len(cur) < max_batch_size and pad_ratio <= max_pad_ratio and batch_secs <= max_batch_seconds:
            cur.append(it)
        else:
            buckets.append(cur)
            cur = [it]
            cur_min = nf
    if cur:
        buckets.append(cur)
    return buckets


def _has_high_register_candidate(wav_16k: np.ndarray, f0: np.ndarray) -> bool:
    """Fast check whether a clip may contain >950 Hz vocal fundamentals needing half-speed RMVPE."""
    if f0.size > 0 and float(np.max(f0)) >= 400.0:
        return True
    if wav_16k.size < 512:
        return False
    freqs, psd = signal.welch(wav_16k, fs=16000, nperseg=min(1024, wav_16k.size))
    hi = float(np.sum(psd[(freqs >= 950.0) & (freqs <= 2200.0)]))
    lo = float(np.sum(psd[(freqs >= 80.0) & (freqs <= 900.0)])) + 1e-12
    return (hi / lo) > 0.35


@torch.inference_mode()
def _apply_rmvpe_high_register(
    wav_16k: np.ndarray,
    f0: np.ndarray,
    vuv: np.ndarray,
    rmvpe: RMVPE0Predictor,
    n_frames: int,
    device: str,
    use_amp: bool = False,
    f0_ceil: float = 2000.0,
    gate_cents: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Selective half-speed RMVPE pass to recover >1 kHz soprano/whistle pitches cleanly."""
    if not _has_high_register_candidate(wav_16k, f0):
        return f0, vuv

    # Double length (octave-down playback at 16 kHz clock) so 1-2 kHz notes fall cleanly in 500-1000 Hz
    y2 = soxr.resample(wav_16k, 16000, 32000, quality="HQ").astype(np.float32)
    audio_t = torch.from_numpy(y2).to(device, non_blocking=True).unsqueeze(0)
    mel = rmvpe.mel_extractor(audio_t, center=True)
    if use_amp:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            hidden_h = rmvpe.mel2hidden(mel).squeeze(0).float().cpu().numpy()
    else:
        hidden_h = rmvpe.mel2hidden(mel).squeeze(0).float().cpu().numpy()

    f0_h = rmvpe.decode(hidden_h, thred=0.03).astype(np.float64)
    vuv_h = np.max(hidden_h, axis=1).astype(np.float64)
    if len(f0_h) == 0:
        return f0, vuv

    pos = np.arange(n_frames, dtype=np.float64) * 2.0
    j0 = np.minimum(np.floor(pos).astype(int), len(f0_h) - 1)
    j1 = np.minimum(j0 + 1, len(f0_h) - 1)
    w = pos - np.floor(pos)
    v0, v1 = f0_h[j0] > 0.0, f0_h[j1] > 0.0
    voiced_g = np.where(w == 0.0, v0, v0 & v1)
    lg0 = np.log2(np.where(v0, f0_h[j0], 1.0))
    lg1 = np.log2(np.where(v1, f0_h[j1], 1.0))
    guide = np.where(voiced_g, np.power(2.0, (1.0 - w) * lg0 + w * lg1 + 1.0), 0.0)
    guide_vuv = ((1.0 - w) * vuv_h[j0] + w * vuv_h[j1]).astype(np.float32)

    out_f0 = f0.astype(np.float64, copy=True)
    out_vuv = vuv.astype(np.float32, copy=True)
    nv, gv = out_f0 > 1.0, guide > 1.0
    both = nv & gv
    c_keep = np.full(n_frames, 1e9, dtype=np.float64)
    c_double = np.full(n_frames, 1e9, dtype=np.float64)
    c_keep[both] = np.abs(1200.0 * np.log2(out_f0[both] / guide[both]))
    c_double[both] = np.abs(1200.0 * np.log2(2.0 * out_f0[both] / guide[both]))
    agree = both & (c_keep < gate_cents)
    cand_dbl = both & ~agree & (c_double < gate_cents)

    dbl = cand_dbl & (guide >= 460.0) & (2.0 * out_f0 <= f0_ceil)
    other = (both & ~agree & ~cand_dbl) & (guide >= 990.0) & (guide <= f0_ceil)
    filled = (~nv) & gv & (guide >= 460.0) & (guide <= f0_ceil)

    out_f0[dbl] = 2.0 * out_f0[dbl]
    out_f0[other] = guide[other]
    out_f0[filled] = guide[filled]
    updated = dbl | other | filled
    if np.any(updated):
        out_vuv[updated] = np.maximum(out_vuv[updated], guide_vuv[updated])
    return out_f0.astype(np.float32), out_vuv.astype(np.float16)


def fuse_hybrid_pitch(
    f0_rmvpe: np.ndarray,
    vuv_rmvpe: np.ndarray,
    f0_swift: np.ndarray,
    vuv_swift: np.ndarray,
    agree_cents: float = 100.0,
    voicing_thresh: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Soft-consensus RMVPE + SwiftF0 fusion calibrated for clean onsets & noisy speech.

    When RMVPE and SwiftF0 agree within ``agree_cents``, fuses their log-frequencies weighted
    by confidence and retains soft voiced onsets (``max(r_v, s_v) >= 0.08``) without dropping
    breathy/phrase-initial frames. When they disagree, trusts SwiftF0 on high-register (>950 Hz)
    frames above RMVPE's ceiling, preserves confident RMVPE voiced frames (``r_v >= 0.12``;
    >5x above RMVPE's 99th-percentile unvoiced floor), and suppresses single-model noise blips.
    """
    r_f0 = f0_rmvpe.astype(np.float64)
    r_v = np.clip(vuv_rmvpe.astype(np.float32), 0.0, 1.0)
    s_f0 = f0_swift.astype(np.float64)
    s_v = np.clip(vuv_swift.astype(np.float32), 0.0, 1.0)

    both_pos = (r_f0 > 1.0) & (s_f0 > 1.0)
    cents = np.full_like(r_f0, 1e9)
    cents[both_pos] = np.abs(1200.0 * np.log2(r_f0[both_pos] / s_f0[both_pos]))
    agree = both_pos & (cents <= agree_cents)

    # High-register (>950 Hz) where RMVPE hits its ceiling or octave-folds
    high_swift = (s_f0 >= 950.0) & (~agree) & (s_v >= voicing_thresh)

    w_r = np.maximum(r_v.astype(np.float64), 1e-4)
    w_s = np.maximum(s_v.astype(np.float64), 1e-4)
    fused_agree_f0 = np.power(
        2.0,
        (w_r * np.log2(np.maximum(r_f0, 1.0)) + w_s * np.log2(np.maximum(s_f0, 1.0))) / (w_r + w_s),
    )

    voiced_agree = agree & (np.maximum(r_v, s_v) >= 0.08)
    voiced_r_only = (~agree) & (~high_swift) & (r_f0 > 1.0) & (r_v >= 0.12)
    voiced_s_only = (~agree) & (~high_swift) & (~voiced_r_only) & (s_f0 > 1.0) & (s_v >= 0.70)

    cand_f0 = np.where(
        voiced_agree,
        fused_agree_f0,
        np.where(high_swift | voiced_s_only, s_f0, np.where(voiced_r_only, r_f0, 0.0)),
    )
    out_vuv = np.where(
        voiced_agree,
        0.5 * (r_v + s_v),
        np.where(
            high_swift | voiced_s_only,
            s_v,
            np.where(voiced_r_only, r_v, 0.55 * np.minimum(r_v, s_v)),
        ),
    )
    out_vuv = np.clip(out_vuv, 0.0, 1.0)
    out_f0 = np.where(cand_f0 > 1.0, cand_f0, 0.0)
    return out_f0.astype(np.float32), out_vuv.astype(np.float16)


@torch.inference_mode()
def extract_batch_features(
    batch_wavs_16k: Sequence[np.ndarray],
    batch_n_frames: Sequence[int],
    cv_model: torch.nn.Module,
    rmvpe: Optional[RMVPE0Predictor],
    device: str,
    use_amp: bool = False,
    f0_method: str = "rmvpe",
    swift_predictor: Optional[SwiftF0Predictor] = None,
    hspe_predictor: Optional[HSPEPredictor] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run length-bucketed batched ContentVec + pitch/VUV extraction, returning
    ``[(content_q, content_scale, f0_100hz, vuv_conf), ...]``.
    """
    bsz = len(batch_wavs_16k)
    assert bsz == len(batch_n_frames) and bsz >= 1
    method = (f0_method or "rmvpe").strip().lower().replace("-", "_")
    need_rmvpe = method in ("rmvpe", "rmvpe_high", "hybrid")
    need_swift = method in ("swiftf0", "hybrid")
    need_hspe = method in ("hspe", "hspe_fast")

    if bsz == 1:
        wav_16k = batch_wavs_16k[0]
        n_frames = int(batch_n_frames[0])
        audio_t = torch.from_numpy(wav_16k).to(device, non_blocking=True).unsqueeze(0)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                c50 = cv_model(audio_t)["last_hidden_state"][0].float().cpu().numpy()
        else:
            c50 = cv_model(audio_t)["last_hidden_state"][0].float().cpu().numpy()
        cq, cscale = quantize_content_int8(c50)

        f0_r, vuv_r = None, None
        if need_rmvpe:
            assert rmvpe is not None
            mel = rmvpe.mel_extractor(audio_t, center=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    hidden = rmvpe.mel2hidden(mel)
            else:
                hidden = rmvpe.mel2hidden(mel)
            hidden_np = hidden.squeeze(0).float().cpu().numpy()
            vuv_r = pad_or_trim_1d(np.max(hidden_np, axis=1), n_frames).astype(np.float16)
            f0_r = pad_or_trim_1d(rmvpe.decode(hidden_np, thred=0.03), n_frames).astype(np.float32)

        if method == "rmvpe":
            return [(cq, cscale, f0_r, vuv_r)]
        if method == "rmvpe_high":
            f0_hi, vuv_hi = _apply_rmvpe_high_register(
                wav_16k, f0_r, vuv_r, rmvpe, n_frames, device=device, use_amp=use_amp
            )
            return [(cq, cscale, f0_hi, vuv_hi)]
        if need_hspe:
            assert hspe_predictor is not None
            f0_h, vuv_h = hspe_predictor.infer_100hz(wav_16k, n_frames)
            return [(cq, cscale, f0_h, vuv_h.astype(np.float16))]
        assert swift_predictor is not None
        if method == "swiftf0":
            f0_s, vuv_s = swift_predictor.infer_100hz(wav_16k, n_frames)
            return [(cq, cscale, f0_s, vuv_s.astype(np.float16))]
        f0_s, vuv_s = swift_predictor.infer_100hz(wav_16k, n_frames, threshold=0.05)
        f0_hyb, vuv_hyb = fuse_hybrid_pitch(f0_r, vuv_r, f0_s, vuv_s)
        return [(cq, cscale, f0_hyb, vuv_hyb)]

    # Pad batch to max length in this tight bucket
    lengths = [len(w) for w in batch_wavs_16k]
    max_len = max(lengths)
    padded = np.zeros((bsz, max_len), dtype=np.float32)
    attn_mask = np.zeros((bsz, max_len), dtype=np.int64)
    for i, w in enumerate(batch_wavs_16k):
        padded[i, : len(w)] = w
        attn_mask[i, : len(w)] = 1

    audio_t = torch.from_numpy(padded).to(device, non_blocking=True)
    mask_t = torch.from_numpy(attn_mask).to(device, non_blocking=True)

    # Batched ContentVec with attention_mask
    if use_amp:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            cv_out = cv_model(audio_t, attention_mask=mask_t)["last_hidden_state"].float().cpu().numpy()
    else:
        cv_out = cv_model(audio_t, attention_mask=mask_t)["last_hidden_state"].float().cpu().numpy()

    if hasattr(cv_model, "_get_feat_extract_output_lengths"):
        len_t = torch.tensor(lengths, dtype=torch.long)
        c50_lens = [int(v) for v in cv_model._get_feat_extract_output_lengths(len_t).tolist()]
    else:
        c50_lens = [max(1, min(cv_out.shape[1], (L - 80) // 320)) for L in lengths]

    hidden_batch = None
    if need_rmvpe:
        assert rmvpe is not None
        mel = rmvpe.mel_extractor(audio_t, center=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                hidden_batch = rmvpe.mel2hidden(mel).float().cpu().numpy()
        else:
            hidden_batch = rmvpe.mel2hidden(mel).float().cpu().numpy()

    results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(bsz):
        n_frames = int(batch_n_frames[i])
        c50_i = cv_out[i, : min(c50_lens[i], cv_out.shape[1])]
        cq, cscale = quantize_content_int8(c50_i)

        f0_r, vuv_r = None, None
        if need_rmvpe and hidden_batch is not None:
            h_len = min(hidden_batch.shape[1], lengths[i] // 160 + 1)
            hidden_i = hidden_batch[i, :h_len]
            vuv_r = pad_or_trim_1d(np.max(hidden_i, axis=1), n_frames).astype(np.float16)
            f0_r = pad_or_trim_1d(rmvpe.decode(hidden_i, thred=0.03), n_frames).astype(np.float32)

        if method == "rmvpe":
            results.append((cq, cscale, f0_r, vuv_r))
        elif method == "rmvpe_high":
            f0_hi, vuv_hi = _apply_rmvpe_high_register(
                batch_wavs_16k[i], f0_r, vuv_r, rmvpe, n_frames, device=device, use_amp=use_amp
            )
            results.append((cq, cscale, f0_hi, vuv_hi))
        elif method == "swiftf0":
            assert swift_predictor is not None
            f0_s, vuv_s = swift_predictor.infer_100hz(batch_wavs_16k[i], n_frames)
            results.append((cq, cscale, f0_s, vuv_s.astype(np.float16)))
        elif need_hspe:
            assert hspe_predictor is not None
            f0_h, vuv_h = hspe_predictor.infer_100hz(batch_wavs_16k[i], n_frames)
            results.append((cq, cscale, f0_h, vuv_h.astype(np.float16)))
        else:
            assert swift_predictor is not None
            f0_s, vuv_s = swift_predictor.infer_100hz(batch_wavs_16k[i], n_frames, threshold=0.05)
            f0_hyb, vuv_hyb = fuse_hybrid_pitch(f0_r, vuv_r, f0_s, vuv_s)
            results.append((cq, cscale, f0_hyb, vuv_hyb))
    return results


def _resolve_device(device: Optional[str], gpu: str = "") -> str:
    if gpu is not None and str(gpu).strip() != "":
        g = str(gpu).strip()
        if g == "-":
            return "cpu"
        if torch.cuda.is_available():
            first = g.split("-")[0].split(",")[0].strip()
            return f"cuda:{first}" if first.isdigit() else "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device:
        if device.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _write_experiment_metadata(
    exp_dir: str,
    qa_summary: Dict[str, Any],
    embedder_label: str,
    sample_rate: int,
    cut_mode: str,
    normalization_mode: str,
    num_speakers: int = 1,
) -> None:
    """Update ``model_info.json`` and ``config.json`` when preparing an experiment directory."""
    os.makedirs(exp_dir, exist_ok=True)
    info_path = os.path.join(exp_dir, "model_info.json")
    try:
        with open(info_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}

    data.update(
        {
            "total_dataset_duration": qa_summary.get("total_duration_hms", "00:00:00"),
            "total_seconds": qa_summary.get("total_duration_sec", 0.0),
            "embedder_model": embedder_label,
            "speakers_id": max(1, int(num_speakers)),
            "hsvc_prepared": True,
            "hsvc_sample_rate": int(sample_rate),
            "hsvc_cut_mode": str(cut_mode),
            "hsvc_normalization": str(normalization_mode),
            "hsvc_qa": qa_summary,
        }
    )
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    # Ensure config.json exists for experiment-directory metadata and PID tracking.
    cfg_path = os.path.join(exp_dir, "config.json")
    if not os.path.isfile(cfg_path):
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"sample_rate": int(sample_rate), "architecture": "hsvc"}, f, indent=4)


def prepare_dataset_hsvc(
    dataset_dir: str,
    output_dir: str,
    sample_rate: Union[int, str] = 48000,
    cut_mode: str = "Automatic",
    normalization_mode: str = "active_rms",
    highpass: bool = False,
    min_sec: float = 1.0,
    max_sec: float = 8.0,
    chunk_len: float = 6.0,
    overlap_len: float = 0.3,
    embedder: str = "spin-v2",
    embedder_label: Optional[str] = None,
    f0_method: str = "rmvpe",
    rmvpe_path: Optional[str] = None,
    swift_path: Optional[str] = None,
    hspe_path: Optional[str] = None,
    filter_bad_slices: bool = False,
    device: Optional[str] = None,
    gpu: str = "",
    batch_size: int = 8,
    workers: int = 4,
    macro_batch_clips: int = 256,
    single_speaker_name: Optional[str] = None,
    holdout_speakers: Optional[Sequence[str]] = None,
    exp_dir: Optional[str] = None,
    audio_format: str = "flac",
    overwrite: bool = False,
    cache_dir: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run HSVC-native single-pass preprocessing + feature extraction + acoustic QA.

    Processes audio in bounded-RAM streaming macro-batches (default 256 slices at a time)
    so peak memory remains low on both 5-minute fine-tunes and multi-hundred-hour corpora.

    Directory layout written under ``output_dir``::

        <output_dir>/
          audio/          # Prepared lossless FLAC (or WAV) slices
          features/       # 256-bucket sharded .npz (int8 ContentVec, F0, continuous vuv_conf, E_dB, HF_dB)
          manifest.json   # Compatible with hsvc.vc.train.CachedHSVCDataset (includes per-clip quality_score)
          dataset_qa.json # Effective bandwidth, SNR, clipping, loudness, quarantine counts, and warnings
    """
    t_start = time.time()
    auto_sr_info: Optional[Dict[str, Any]] = None
    if isinstance(sample_rate, str) and sample_rate.strip().lower() == "auto":
        auto_sr_info = detect_dataset_sample_rate(dataset_dir, max_sr=48000)
        sr = int(auto_sr_info["selected_sr"])
    else:
        sr = int(str(sample_rate).strip())
    if sr < 16000 or sr > 48000:
        raise ValueError(f"HSVC sample_rate must be in [16000, 48000] Hz (got {sr}).")
    hop = int(round(sr / 100.0))

    method = (f0_method or "rmvpe").strip().lower().replace("-", "_")
    if method not in F0_METHODS:
        raise ValueError(f"Unknown f0_method '{f0_method}'. Choose from: {F0_METHODS}")

    prep_root = os.path.abspath(output_dir)
    audio_dir = os.path.join(prep_root, "audio")
    feat_dir = os.path.join(prep_root, "features")
    manifest_path = os.path.join(prep_root, "manifest.json")
    qa_path = os.path.join(prep_root, "dataset_qa.json")

    if overwrite and os.path.isdir(prep_root):
        shutil.rmtree(prep_root)
    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(feat_dir, exist_ok=True)

    ext = ".flac" if audio_format.lower() == "flac" else ".wav"
    subtype = "PCM_16" if ext == ".flac" else "FLOAT"

    source_entries, speaker_to_id = _discover_audio_files(
        dataset_dir=dataset_dir,
        single_speaker_name=single_speaker_name,
        holdout_speakers=holdout_speakers,
    )

    def _log(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb is not None:
            progress_cb(msg)

    if auto_sr_info is not None:
        _log(
            f"[HSVC Prepare Auto-SR] Analyzed {auto_sr_info['clips_analyzed']} clips: "
            f"header={auto_sr_info['median_header_sr']} Hz, "
            f"effective voice BW={auto_sr_info['median_effective_bw_hz']/1000.0:.2f} kHz "
            f"-> preparing at {sr} Hz"
        )

    _log(
        f"[HSVC Prepare] Found {len(source_entries):,} audio file(s) ({len(speaker_to_id)} speaker(s)) "
        f"| sr={sr} Hz | cut={cut_mode} | norm={normalization_mode} | f0={method} | hpf={highpass}"
    )

    resolved_dev = _resolve_device(device=device, gpu=gpu)
    if resolved_dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if (
            getattr(torch.version, "hip", None) is None
            and (
                "AMD" in torch.cuda.get_device_name(resolved_dev).upper()
                or "RADEON" in torch.cuda.get_device_name(resolved_dev).upper()
                or torch.cuda.get_device_name(resolved_dev).endswith("[ZLUDA]")
            )
        ):
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False

    # Lazy-loaded GPU/ONNX models (only loaded once when the first uncached macro-batch arrives)
    models_state: Dict[str, Any] = {
        "loaded": False,
        "dev": resolved_dev,
        "cv": None,
        "rmvpe": None,
        "swift": None,
        "hspe": None,
        "eff_bs": max(1, int(batch_size)) if resolved_dev.startswith("cuda") else 1,
        "use_amp": resolved_dev.startswith("cuda") and getattr(torch.version, "hip", None) is None,
    }

    def _ensure_models() -> None:
        if models_state["loaded"]:
            return
        dev = models_state["dev"]
        cv_model = load_embedder(embedder, cache_dir=cache_dir).float()
        try:
            cv_model = cv_model.to(dev)
        except (RuntimeError, NotImplementedError, TypeError) as err:
            if dev == "mps":
                _log(f"  [Warn] MPS embedder setup failed ({err}); using CPU.")
                dev = "cpu"
                cv_model = cv_model.to("cpu")
            else:
                raise
        cv_model.eval()

        rmvpe_obj: Optional[RMVPE0Predictor] = None
        if method in ("rmvpe", "rmvpe_high", "hybrid"):
            resolved_rmvpe = (
                rmvpe_path
                if (rmvpe_path and os.path.isfile(rmvpe_path))
                else download_rmvpe(cache_dir=cache_dir)
            )
            rmvpe_obj = RMVPE0Predictor(resolved_rmvpe, device=dev)

        swift_obj: Optional[SwiftF0Predictor] = None
        if method in ("swiftf0", "hybrid"):
            resolved_swift = (
                swift_path
                if (swift_path and os.path.isfile(swift_path))
                else download_swiftf0(cache_dir=cache_dir)
            )
            swift_obj = SwiftF0Predictor(resolved_swift, device=dev, threads=max(1, min(4, workers)))

        hspe_obj: Optional[HSPEPredictor] = None
        if method in ("hspe", "hspe_fast"):
            variant = "fast" if method == "hspe_fast" else "offline"
            resolved_hspe = (
                hspe_path
                if (hspe_path and os.path.isfile(hspe_path))
                else download_hspe(variant=variant, cache_dir=cache_dir)
            )
            hspe_obj = HSPEPredictor(resolved_hspe, device=dev, threads=max(1, min(4, workers)))

        models_state["dev"] = dev
        models_state["cv"] = cv_model
        models_state["rmvpe"] = rmvpe_obj
        models_state["swift"] = swift_obj
        models_state["hspe"] = hspe_obj
        models_state["eff_bs"] = max(1, int(batch_size)) if dev.startswith("cuda") else 1
        models_state["use_amp"] = dev.startswith("cuda") and getattr(torch.version, "hip", None) is None
        models_state["loaded"] = True
        _log(
            f"[HSVC Prepare] Loaded models on {dev} (f0={method}, batch_size={models_state['eff_bs']})."
        )

    def _process_source(
        entry: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, float]], Dict[str, int], bool]:
        src_path = entry["src_path"]
        try:
            wav, orig_sr = load_audio_mono(src_path, target_sr=sr)
        except Exception as exc:
            print(f"  [Warn] Skipping '{src_path}': {exc}", flush=True)
            return [], [], {}, True

        if wav.size < int(round(0.25 * sr)):
            return [], [], {}, True

        if highpass:
            wav = apply_zero_phase_highpass(wav, sr, cutoff_hz=45.0)

        norm_key = (normalization_mode or "active_rms").strip().lower()
        per_slice_norm = norm_key == "post"
        if not per_slice_norm:
            wav, _ = calibrate_audio_active_rms(wav, sr, mode=norm_key)
            if wav is None:
                return [], [], {}, True

        slices = slice_audio_hsvc(
            wav,
            sr=sr,
            mode=cut_mode,
            min_sec=min_sec,
            max_sec=max_sec,
            chunk_len=chunk_len,
            overlap_len=overlap_len,
        )
        if not slices:
            return [], [], {}, True

        stem = os.path.splitext(os.path.basename(src_path))[0]
        h8 = hashlib.md5(entry["rel"].encode("utf-8")).hexdigest()[:8]
        out_records: List[Dict[str, Any]] = []
        out_qa: List[Dict[str, float]] = []
        q_counts: Dict[str, int] = {}

        for idx, sl in enumerate(slices):
            if per_slice_norm:
                sl, _ = calibrate_audio_active_rms(sl, sr, mode="active_rms")
                if sl is None:
                    continue
            n_frames = len(sl) // hop
            if n_frames < 20:
                continue
            sl = np.ascontiguousarray(sl[: n_frames * hop], dtype=np.float32)

            qa = audit_clip_acoustics(sl, sr=sr, orig_sr=orig_sr)
            q_score, q_reason = compute_clip_quality_score(qa)
            if filter_bad_slices and q_reason is not None:
                q_counts[q_reason] = q_counts.get(q_reason, 0) + 1
                continue
            qa["quality_score"] = q_score

            clip_id = f"{entry['speaker']}_{stem}_{h8}_{idx:04d}"
            safe_id = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in clip_id)
            slice_path = os.path.join(audio_dir, f"{safe_id}{ext}")
            sf.write(slice_path, sl, sr, subtype=subtype)
            out_qa.append(qa)

            feat_p = feat_path_for(feat_dir, safe_id)
            need_extract = overwrite or not os.path.isfile(feat_p)
            rec: Dict[str, Any] = {
                "id": safe_id,
                "path": os.path.abspath(slice_path),
                "speaker": entry["speaker"],
                "sid": entry["sid"],
                "domain": entry["domain"],
                "lang": entry["lang"],
                "style": entry["domain"],
                "duration": qa["duration_sec"],
                "quality_score": q_score,
                "n_frames": int(n_frames),
                "_is_holdout": bool(entry.get("is_holdout", False)),
                "_feat_path": feat_p,
                "_need_extract": need_extract,
            }
            if need_extract:
                wav_16k = soxr.resample(sl, sr, 16000, quality="HQ").astype(np.float32)
                wav_t = torch.from_numpy(sl).unsqueeze(0)
                e_t, hf_t = compute_energy_100hz_torch(wav_t, sr=sr, n_frames=n_frames)
                rec["_wav_16k"] = wav_16k
                rec["_e_db"] = e_t[0].numpy().astype(np.float16)
                rec["_hf_db"] = hf_t[0].numpy().astype(np.float16)
            out_records.append(rec)
        return out_records, out_qa, q_counts, False

    def _write_npz(rec: Dict[str, Any], cq: np.ndarray, cscale: np.ndarray, f0: np.ndarray, vuv: np.ndarray) -> None:
        out_p = rec["_feat_path"]
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        tmp_p = out_p + ".tmp.npz"
        try:
            np.savez(
                tmp_p,
                content_q=cq,
                content_scale=cscale,
                f0_100hz=f0,
                vuv_conf=vuv,
                energy_db=rec["_e_db"],
                hf_energy_db=rec["_hf_db"],
                n_frames=np.int32(rec["n_frames"]),
            )
            os.replace(tmp_p, out_p)
        finally:
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass

    extracted_total = 0
    t_ext_total = 0.0

    def _flush_macro_batch(
        pending_buf: List[Dict[str, Any]],
        writer_pool: concurrent.futures.ThreadPoolExecutor,
    ) -> None:
        nonlocal extracted_total, t_ext_total
        if not pending_buf:
            return
        _ensure_models()
        t_b = time.time()
        buckets = _build_length_buckets(pending_buf, max_batch_size=models_state["eff_bs"], max_pad_ratio=0.03)
        write_futures: List[concurrent.futures.Future] = []
        for bucket in buckets:
            wavs_16k = [r["_wav_16k"] for r in bucket]
            n_frames_list = [r["n_frames"] for r in bucket]
            try:
                batch_res = extract_batch_features(
                    wavs_16k,
                    n_frames_list,
                    cv_model=models_state["cv"],
                    rmvpe=models_state["rmvpe"],
                    device=models_state["dev"],
                    use_amp=models_state["use_amp"],
                    f0_method=method,
                    swift_predictor=models_state["swift"],
                    hspe_predictor=models_state["hspe"],
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and len(bucket) > 1:
                    if models_state["dev"].startswith("cuda"):
                        torch.cuda.empty_cache()
                    batch_res = []
                    for r in bucket:
                        batch_res.extend(
                            extract_batch_features(
                                [r["_wav_16k"]],
                                [r["n_frames"]],
                                cv_model=models_state["cv"],
                                rmvpe=models_state["rmvpe"],
                                device=models_state["dev"],
                                use_amp=models_state["use_amp"],
                                f0_method=method,
                                swift_predictor=models_state["swift"],
                                hspe_predictor=models_state["hspe"],
                            )
                        )
                else:
                    raise

            for r, (cq, cscale, f0, vuv) in zip(bucket, batch_res):
                write_futures.append(writer_pool.submit(_write_npz, r, cq, cscale, f0, vuv))
                r.pop("_wav_16k", None)

        for fut in write_futures:
            fut.result()
        for r in pending_buf:
            r.pop("_e_db", None)
            r.pop("_hf_db", None)
        extracted_total += len(pending_buf)
        t_ext_total += time.time() - t_b
        _log(f"  [HSVC Prepare] Extracted {extracted_total:,} clip(s) ({t_ext_total:.1f}s GPU)")
        pending_buf.clear()

    # Streaming macro-batch execution: bounded RAM regardless of corpus size
    manifest_train: List[Dict[str, Any]] = []
    manifest_unseen: List[Dict[str, Any]] = []
    all_qa: List[Dict[str, float]] = []
    quarantined_counts: Dict[str, int] = {}
    skipped_files = 0
    pending_buf: List[Dict[str, Any]] = []
    max_workers = max(1, min(int(workers), len(source_entries)))
    macro_limit = max(16, int(macro_batch_clips))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as writer_pool:
        def _consume_result(res_tuple):
            nonlocal skipped_files
            recs, qas, q_cnts, skipped = res_tuple
            if skipped:
                skipped_files += 1
            for k, v in q_cnts.items():
                quarantined_counts[k] = quarantined_counts.get(k, 0) + v
            all_qa.extend(qas)
            for r in recs:
                item_meta = {
                    "id": r["id"],
                    "path": r["path"],
                    "speaker": r["speaker"],
                    "domain": r["domain"],
                    "lang": r["lang"],
                    "style": r["style"],
                    "duration": r["duration"],
                    "quality_score": r["quality_score"],
                }
                if r.get("_is_holdout"):
                    manifest_unseen.append(item_meta)
                else:
                    item_meta["sid"] = r["sid"]
                    manifest_train.append(item_meta)
                if r["_need_extract"]:
                    pending_buf.append(r)
                if len(pending_buf) >= macro_limit:
                    _flush_macro_batch(pending_buf, writer_pool)

        if max_workers == 1:
            for entry in source_entries:
                _consume_result(_process_source(entry))
        else:
            # Feed source entries in bounded windows so CPU workers never outrun GPU RAM
            src_chunk = max(max_workers * 4, 16)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as cpu_pool:
                for start_i in range(0, len(source_entries), src_chunk):
                    sub_entries = source_entries[start_i : start_i + src_chunk]
                    for res_tuple in cpu_pool.map(_process_source, sub_entries):
                        _consume_result(res_tuple)

        _flush_macro_batch(pending_buf, writer_pool)

    if not manifest_train:
        raise RuntimeError(
            f"No valid audio slices produced from '{dataset_dir}'. "
            "Check that the audio files are readable and contain non-silent speech or singing."
        )

    qa_summary = summarize_dataset_qa(
        all_qa,
        target_sr=sr,
        source_files_total=len(source_entries),
        skipped_files=skipped_files,
        quarantined_counts=quarantined_counts,
    )
    qa_summary["sample_rate"] = int(sr)
    qa_summary["f0_method"] = method
    if auto_sr_info is not None:
        qa_summary["auto_sr"] = auto_sr_info
    for w in qa_summary["warnings"]:
        _log(f"  [QA Warning] {w}")

    resolved_embedder_label = embedder_label or os.path.basename(embedder.rstrip("/\\")) or "spin-v2"
    manifest = {
        "hsvc_prepare_version": 2,
        "sample_rate": sr,
        "embedder_model": resolved_embedder_label,
        "f0_method": method,
        "num_speakers": len(speaker_to_id),
        "speaker_to_id": speaker_to_id,
        "train": manifest_train,
        "unseen_eval": manifest_unseen,
        "qa": qa_summary,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(qa_path, "w", encoding="utf-8") as f:
        json.dump(qa_summary, f, indent=2)

    if exp_dir:
        _write_experiment_metadata(
            exp_dir=exp_dir,
            qa_summary=qa_summary,
            embedder_label=resolved_embedder_label,
            sample_rate=sr,
            cut_mode=cut_mode,
            normalization_mode=normalization_mode,
            num_speakers=len(speaker_to_id),
        )

    total_elapsed = time.time() - t_start
    speed_x = qa_summary["total_duration_sec"] / max(total_elapsed, 1e-3)
    _log(
        f"[HSVC Prepare] DONE: {len(manifest_train):,} slices ({qa_summary['total_duration_hms']}, "
        f"median {qa_summary['median_slice_sec']:.1f}s, BW {qa_summary['median_effective_bw_hz']/1000.0:.1f} kHz, "
        f"SNR {qa_summary['median_snr_db']:.1f} dB, Q={qa_summary['median_quality_score']:.2f}) "
        f"in {total_elapsed:.1f}s ({speed_x:.1f}x RT) -> {prep_root}"
    )

    return {
        "output_dir": prep_root,
        "manifest_path": manifest_path,
        "feat_dir": feat_dir,
        "audio_dir": audio_dir,
        "qa_path": qa_path,
        "qa": qa_summary,
        "elapsed_sec": round(total_elapsed, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="HSVC-native single-pass dataset preparation (pause-aware slicing, active-RMS calibration, acoustic QA, and batched feature extraction)."
    )
    parser.add_argument("--dataset-dir", type=str, required=True, help="Root folder containing raw audio files.")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory for hsvc_prepared artifacts.")
    parser.add_argument("--exp-dir", type=str, default="", help="Optional experiment directory (defaults output-dir to <exp-dir>/hsvc_prepared).")
    parser.add_argument("--sample-rate", type=str, default="auto", help="Target sample rate in Hz (16000-48000) or 'auto' to detect true voice bandwidth (default: auto).")
    parser.add_argument("--cut-mode", type=str, default="Automatic", choices=("Automatic", "Simple", "Skip"))
    parser.add_argument("--normalization", type=str, default="active_rms", choices=("active_rms", "pre", "post", "none"))
    parser.add_argument("--highpass", action="store_true", help="Apply 45 Hz zero-phase Butterworth high-pass filter.")
    parser.add_argument("--min-sec", type=float, default=1.0, help="Minimum slice length in seconds.")
    parser.add_argument("--max-sec", type=float, default=8.0, help="Maximum phrase length in seconds for Automatic mode.")
    parser.add_argument("--chunk-len", type=float, default=6.0, help="Chunk length in seconds for Simple mode.")
    parser.add_argument("--overlap-len", type=float, default=0.3, help="Overlap length in seconds for Simple mode.")
    parser.add_argument("--embedder", type=str, default="spin-v2", help="Embedder name or local directory.")
    parser.add_argument("--embedder-label", type=str, default=None, help="Canonical embedder name saved in metadata.")
    parser.add_argument("--f0-method", type=str, default="rmvpe", choices=F0_METHODS, help="Pitch/voicing frontend.")
    parser.add_argument("--rmvpe-path", type=str, default=None, help="Optional local rmvpe.pt path.")
    parser.add_argument("--swift-path", type=str, default=None, help="Optional local swift.onnx path.")
    parser.add_argument("--hspe-path", type=str, default=None, help="Optional local hspe_offline.onnx or hspe_fast.onnx path.")
    parser.add_argument("--filter-bad-slices", action="store_true", help="Quarantine heavily clipped or pure-noise slices.")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device (cuda, cpu, mps).")
    parser.add_argument("--gpu", type=str, default="", help="GPU index string (e.g. '0' or '-').")
    parser.add_argument("--batch-size", type=int, default=8, help="GPU batch size for length-bucketed extraction.")
    parser.add_argument("--workers", type=int, default=4, help="CPU worker threads for decoding and slicing.")
    parser.add_argument("--macro-batch-clips", type=int, default=256, help="Max slices held in RAM before GPU flush.")
    parser.add_argument("--single-speaker-name", type=str, default=None, help="Optional single speaker name (merges all clips to sid=0).")
    parser.add_argument("--holdout-speakers", type=str, default="", help="Comma-separated speaker names to route into manifest['unseen_eval'].")
    parser.add_argument("--audio-format", type=str, default="flac", choices=("flac", "wav"))
    parser.add_argument("--overwrite", action="store_true", help="Rebuild prepared slices and features from scratch.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override HSVC cache directory.")
    args = parser.parse_args(argv)

    exp_dir = args.exp_dir.strip() or None
    out_dir = args.output_dir.strip()
    if not out_dir:
        if exp_dir:
            out_dir = os.path.join(exp_dir, "hsvc_prepared")
        else:
            raise SystemExit("Provide either --output-dir or --exp-dir.")

    prepare_dataset_hsvc(
        dataset_dir=args.dataset_dir,
        output_dir=out_dir,
        sample_rate=args.sample_rate,
        cut_mode=args.cut_mode,
        normalization_mode=args.normalization,
        highpass=args.highpass,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        chunk_len=args.chunk_len,
        overlap_len=args.overlap_len,
        embedder=args.embedder,
        embedder_label=args.embedder_label,
        f0_method=args.f0_method,
        rmvpe_path=args.rmvpe_path,
        swift_path=args.swift_path,
        hspe_path=args.hspe_path,
        filter_bad_slices=args.filter_bad_slices,
        device=args.device,
        gpu=args.gpu,
        batch_size=args.batch_size,
        workers=args.workers,
        macro_batch_clips=args.macro_batch_clips,
        single_speaker_name=args.single_speaker_name,
        holdout_speakers=[s.strip() for s in args.holdout_speakers.split(",") if s.strip()] or None,
        exp_dir=exp_dir,
        audio_format=args.audio_format,
        overwrite=args.overwrite,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
