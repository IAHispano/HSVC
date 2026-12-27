"""Audio DSP helpers for HSVC: GPU energy extraction, soft noise gate, and optional denoising."""

from __future__ import annotations

import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn.functional as F

from hsvc.hub import download_file, get_cache_dir

DFN_VERSION = "0.5.6"
DFN_MODEL_REVISION = "d375b2d8309e0935d165700c91da9de862a99c31"
DFN_MODEL_HASH = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
DFN_RUNTIMES = {
    ("Windows", "x86_64"): (
        "deep-filter-0.5.6-x86_64-pc-windows-msvc.exe",
        "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915",
    ),
    ("Darwin", "aarch64"): (
        "deep-filter-0.5.6-aarch64-apple-darwin",
        "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081",
    ),
    ("Darwin", "x86_64"): (
        "deep-filter-0.5.6-x86_64-apple-darwin",
        "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f",
    ),
    ("Linux", "x86_64"): (
        "deep-filter-0.5.6-x86_64-unknown-linux-musl",
        "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da",
    ),
    ("Linux", "aarch64"): (
        "deep-filter-0.5.6-aarch64-unknown-linux-gnu",
        "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166",
    ),
}


def _hz_to_mel_slaney(frequencies: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = np.asarray(frequencies, dtype=np.float64)
    mels = freqs / f_sp
    return np.where(
        freqs >= min_log_hz,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mels_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_sp * mels_arr
    return np.where(
        mels_arr >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)),
        freqs,
    )


def mel_frequencies(n_mels: int = 128, fmin: float = 0.0, fmax: float = 11025.0) -> np.ndarray:
    """Compute Slaney-scale Mel center frequencies in Hz (exact librosa-compatible formula)."""
    min_mel = float(_hz_to_mel_slaney(fmin))
    max_mel = float(_hz_to_mel_slaney(fmax))
    mels = np.linspace(min_mel, max_mel, int(n_mels), dtype=np.float64)
    return _mel_to_hz_slaney(mels)


def mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    *,
    htk: bool = False,
) -> np.ndarray:
    """Build a Slaney-normalized triangular Mel filterbank matrix of shape ``[n_mels, n_fft // 2 + 1]``."""
    if fmax is None:
        fmax = float(sr) / 2.0
    # Match the original librosa filterbank's float32 rounding before
    # normalization. Casting only at the end changes the trained loss.
    weights = np.zeros((int(n_mels), 1 + int(n_fft) // 2), dtype=np.float32)
    fftfreqs = np.fft.rfftfreq(n=int(n_fft), d=1.0 / float(sr))
    if htk:
        mel_min, mel_max = 2595.0 * np.log10(1.0 + np.asarray([fmin, fmax]) / 700.0)
        mels = np.linspace(mel_min, mel_max, int(n_mels) + 2)
        mel_f = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    else:
        mel_f = mel_frequencies(int(n_mels) + 2, fmin=float(fmin), fmax=float(fmax))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(int(n_mels)):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : int(n_mels) + 2] - mel_f[: int(n_mels)])
    weights *= enorm[:, np.newaxis]
    return weights


@torch.no_grad()
def compute_energy_100hz_torch(
    wav: torch.Tensor, sr: int, n_frames: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 100 Hz RMS ``energy_db`` and >3 kHz ``hf_energy_db`` extractor (GPU or CPU)."""
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    wav_f = wav.float()
    hop = max(1, sr // 100)
    win = hop * 2
    pad = hop // 2
    needed = (n_frames - 1) * hop + win
    w_pad = F.pad(wav_f, (pad, max(0, needed - wav_f.shape[-1] - pad + hop)))
    frames = w_pad.unfold(-1, win, hop)[:, :n_frames, :]
    rms = torch.sqrt(frames.pow(2).mean(dim=-1) + 1e-12)
    energy_db = 20.0 * torch.log10(rms.clamp_min(1e-6))

    n_fft = 1024 if sr >= 32000 else 512
    win_stft = min(n_fft, win)
    window = torch.hann_window(win_stft, device=wav.device, dtype=torch.float32)
    spec = torch.stft(
        wav_f, n_fft=n_fft, hop_length=hop, win_length=win_stft, window=window, center=True, return_complex=True
    ).abs()
    hf_bin = int(round(3000.0 * n_fft / float(sr)))
    hf_spec = spec[:, hf_bin:, :n_frames]
    if hf_spec.shape[-1] < n_frames:
        hf_spec = F.pad(hf_spec, (0, n_frames - hf_spec.shape[-1]), mode="replicate")
    scale = float(n_fft) / 2.0
    # Normalize >3 kHz power to the 48 kHz reference STFT grid (n_fft=1024, win=960, 449 bins)
    # so 16k/24k/32k/40k/44.1k inputs match 48k hf_energy_db calibration without narrowband bias.
    # At 48 kHz this simplifies identically to mean((hf_spec / scale)^2).
    win_norm = (float(win_stft) / float(n_fft)) / (960.0 / 1024.0)
    bw_ratio = (float(sr) / float(n_fft)) / (48000.0 / 1024.0)
    hf_power = (hf_spec / scale).pow(2).sum(dim=1) * bw_ratio / (449.0 * (win_norm * win_norm))
    hf_rms = torch.sqrt(hf_power + 1e-12)
    hf_energy_db = 20.0 * torch.log10(hf_rms.clamp_min(1e-6))
    return energy_db, hf_energy_db


@torch.no_grad()
def clean_hsvc_controls(
    f0_100hz: torch.Tensor,
    vuv_conf: torch.Tensor,
    energy_db: torch.Tensor,
    hf_energy_db: torch.Tensor,
    min_voiced_frames: int = 3,
    calibrate_quiet: bool = True,
    max_gap_frames: int = 2,
    active_peak_db: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clean 100 Hz HSVC control curves to eliminate noise-floor F0 thumps, clicks, and voicing cutouts.

    1. Noise-floor-aware quiet calibration: lifts severely quiet recordings (p98 in [-68, -26] dBFS
       with >12 dB vocal dynamic range) above HSVC's -64 dBFS silence gate without amplifying
       background room tone (p10 > -70 dBFS) into hiss.
    2. Hysteresis voicing floor: suppresses spurious F0/VUV hallucinations in background noise
       (below ``clamp(peak - 34 dB, -58, -42)`` dBFS) while preserving smooth pitch-continuous
       voiced decay tails so syllables fade naturally instead of snapping off into clicks.
    3. Morphological opening: removes isolated 1..2 frame (<= 20 ms) voiced F0 blips.
    4. Micro-dropout bridging: smoothly log-interpolates isolated 1..2 frame (10..20 ms) unvoiced
       pitch glitches inside continuous voiced notes when pitch and energy stay consistent.

    Returns:
        Tuple[f0, vuv_conf, energy_db, hf_energy_db, voice_floor_db]
    """
    f0 = f0_100hz.float().clone()
    vuv = vuv_conf.float().clamp(0.0, 1.0).clone()
    e_db = energy_db.float().clone()
    hf_db = hf_energy_db.float().clone()
    B, T = f0.shape

    if calibrate_quiet and T >= 16:
        p98 = torch.quantile(e_db, 0.98, dim=-1, keepdim=True)
        p10 = torch.quantile(e_db, 0.10, dim=-1, keepdim=True)
        voiced_frac = ((f0 > 1.0) & (vuv >= 0.30)).float().mean(dim=-1, keepdim=True)
        dynamic_voice = (p98 > -68.0) & ((p98 - p10) > 12.0)
        sustained_voice = (p98 > -58.0) & (voiced_frac > 0.20)
        active_voice = dynamic_voice | sustained_voice
        # Calibrate active-speech RMS smoothly toward HSVC's trained operating point
        # (~-17.5 dBFS active RMS, capped at p98 <= -10.5 dBFS for headroom) so quiet,
        # dynamic, and loud recordings render with consistent loudness while silence
        # and flat noise stay untouched.
        act_mask = (e_db >= (p98 - 22.0)) & (e_db > -68.0)
        lin_p = torch.where(act_mask, torch.pow(10.0, e_db / 10.0), torch.zeros_like(e_db))
        act_count = act_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        act_rms_db = 10.0 * torch.log10((lin_p.sum(dim=-1, keepdim=True) / act_count).clamp_min(1e-12))
        raw_gain_db = (-17.5 - act_rms_db).clamp(-10.0, 42.0)
        headroom_cap_db = (-10.5 - p98).clamp(-10.0, 42.0)
        raw_gain_db = torch.minimum(raw_gain_db, headroom_cap_db)
        gain_db = torch.where(active_voice, raw_gain_db, torch.zeros_like(p98))
        has_room_noise = dynamic_voice & (p10 > -70.0) & (gain_db > 0.0)
        above_floor = torch.sigmoid((e_db - (p10 + 6.0)) / 3.5)
        frame_gain = torch.where(has_room_noise, gain_db * above_floor, gain_db)
        e_db = (e_db + frame_gain).clamp(-100.0, 0.0)
        hf_db = (hf_db + frame_gain).clamp(-100.0, 0.0)

    if active_peak_db is not None:
        active_peak = torch.full((B, 1), float(active_peak_db), device=e_db.device, dtype=e_db.dtype)
    elif T >= 8:
        active_peak = torch.quantile(e_db, 0.98, dim=-1, keepdim=True)
    else:
        active_peak = e_db.amax(dim=-1, keepdim=True)
    voice_floor_db = (active_peak - 34.0).clamp(min=-58.0, max=-42.0)

    # Gate out spurious F0 hallucinations in background room noise while preserving smooth voiced tails
    voiced_raw = f0 > 1.0
    low_e = e_db < voice_floor_db
    weak_near_floor = (e_db < (voice_floor_db + 8.0)) & (vuv < 0.20)
    strong_voiced = voiced_raw & ~(low_e | weak_near_floor)

    tail_floor_db = (voice_floor_db - 8.0).clamp(min=-58.0)
    cand_tail = voiced_raw & (e_db >= tail_floor_db) & (vuv >= 0.08)
    keep_voiced = strong_voiced.clone()

    if T > 1:
        log_f0 = torch.log2(f0.clamp_min(1.0))
        step_ok = (log_f0[:, 1:] - log_f0[:, :-1]).abs() <= (2.5 / 12.0)
        for _ in range(4):
            fwd = F.pad(keep_voiced[:, :-1] & step_ok, (1, 0), value=False)
            bwd = F.pad(keep_voiced[:, 1:] & step_ok, (0, 1), value=False)
            keep_voiced = keep_voiced | (cand_tail & (fwd | bwd))

    f0 = torch.where(keep_voiced, f0, torch.zeros_like(f0))
    vuv = torch.where(keep_voiced, vuv, torch.zeros_like(vuv))

    # Morphological opening: remove isolated <= (min_voiced_frames - 1) frame voiced F0 blips
    k = int(min_voiced_frames)
    if k >= 2 and T >= k:
        voiced = (f0 > 1.0).float().unsqueeze(1)
        runs = (F.avg_pool1d(voiced, kernel_size=k, stride=1) > (1.0 - 1e-4)).float()
        keep = F.max_pool1d(F.pad(runs, (k - 1, k - 1)), kernel_size=k, stride=1).squeeze(1) > 0.5
        f0 = torch.where(keep, f0, torch.zeros_like(f0))
        vuv = torch.where(keep, vuv, torch.zeros_like(vuv))

    # Bridge isolated 1..max_gap_frames (10..20 ms) unvoiced dropouts inside continuous voiced notes
    # when flanking pitches match smoothly and energy does not plunge into a stop closure.
    gap_limit = int(max_gap_frames)
    if gap_limit >= 1 and T >= gap_limit + 2:
        for b in range(B):
            vb = (f0[b] > 1.0).cpu().numpy()
            f0_np = f0[b].cpu().numpy()
            vuv_np = vuv[b].cpu().numpy()
            e_np = e_db[b].cpu().numpy()
            tf_b = float(tail_floor_db[b, 0])
            changed = False
            i = 0
            while i < T:
                if not vb[i]:
                    j = i
                    while j < T and not vb[j]:
                        j += 1
                    gap = j - i
                    if 1 <= gap <= gap_limit and i > 0 and j < T:
                        f_l, f_r = float(f0_np[i - 1]), float(f0_np[j])
                        vl, vr = float(vuv_np[i - 1]), float(vuv_np[j])
                        semitones = abs(12.0 * math.log2(max(f_r, 1.0) / max(f_l, 1.0)))
                        edge_e = min(float(e_np[i - 1]), float(e_np[j]))
                        min_gap_e = float(np.min(e_np[i:j]))
                        if (
                            min(vl, vr) >= 0.20
                            and semitones <= 3.0
                            and (edge_e - min_gap_e) <= 8.0
                            and min_gap_e >= tf_b
                        ):
                            lf_l, lf_r = math.log2(f_l), math.log2(f_r)
                            for g in range(gap):
                                alpha = (g + 1.0) / (gap + 1.0)
                                f0_np[i + g] = 2.0 ** (lf_l * (1.0 - alpha) + lf_r * alpha)
                                vuv_np[i + g] = max(
                                    float(vuv_np[i + g]), 0.65 * (vl * (1.0 - alpha) + vr * alpha)
                                )
                            changed = True
                    i = j
                else:
                    i += 1
            if changed:
                f0[b] = torch.from_numpy(f0_np).to(f0.device)
                vuv[b] = torch.from_numpy(vuv_np).to(vuv.device)

    return f0, vuv, e_db, hf_db, voice_floor_db


def apply_soft_noise_gate(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float = -100.0,
    knee_db: float = 6.0,
    max_attenuation_db: float = 45.0,
    attack_ms: float = 15.0,
    release_ms: float = 120.0,
    hold_ms: float = 40.0,
) -> np.ndarray:
    """Smooth soft-knee background noise gate (safe for both speech and singing).

    Attenuates quiet background room noise / hum below ``threshold_db`` before
    feature extraction so it does not turn metallic during conversion.
    Returns ``audio`` unchanged when ``threshold_db <= -95.0``.
    """
    threshold_db = float(threshold_db)
    if not math.isfinite(threshold_db) or threshold_db <= -95.0:
        return audio
    original = np.asarray(audio)
    if original.size == 0:
        return audio
    data = original.astype(np.float32, copy=False)
    mono = data.mean(axis=1) if data.ndim == 2 else data

    hop = max(1, int(sample_rate) // 100)
    win = hop * 2
    n_samples = len(mono)
    n_frames = max(1, (n_samples + hop - 1) // hop)
    pad = hop // 2
    needed = (n_frames - 1) * hop + win
    padded = np.pad(mono, (pad, max(0, needed - n_samples - pad)), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop][:n_frames]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-18)
    frame_db = (20.0 * np.log10(np.maximum(frame_rms, 1e-9))).astype(np.float32)

    lookahead = np.concatenate([frame_db[1:], frame_db[-1:]])
    peak_db = np.maximum(frame_db, lookahead)
    hold_frames = max(1, int(round(hold_ms / 10.0)))
    if hold_frames > 1 and n_frames > hold_frames:
        held = peak_db.copy()
        for k in range(1, hold_frames):
            held[k:] = np.maximum(held[k:], peak_db[:-k])
        peak_db = held

    alpha_atk = 1.0 - math.exp(-10.0 / max(1.0, float(attack_ms)))
    alpha_rel = 1.0 - math.exp(-10.0 / max(1.0, float(release_ms)))
    env_db = np.empty_like(peak_db)
    cur = float(peak_db[0])
    for i in range(n_frames):
        val = float(peak_db[i])
        a = alpha_atk if val > cur else alpha_rel
        cur = cur + a * (val - cur)
        env_db[i] = cur

    knee = max(2.0, float(knee_db))
    below = (threshold_db + 0.25 * knee) - env_db
    att_db = np.zeros_like(env_db)
    in_knee = (below > 0.0) & (below < knee)
    att_db[in_knee] = (below[in_knee] ** 2) / (2.0 * knee) * 4.0
    deep = below >= knee
    att_db[deep] = (knee / 2.0) * 4.0 + (below[deep] - knee) * 4.0
    att_db = np.clip(att_db, 0.0, float(max_attenuation_db))

    gain_frames = (10.0 ** (-att_db / 20.0)).astype(np.float32)
    frame_centers = (np.arange(n_frames, dtype=np.float32) + 0.5) * hop
    sample_idx = np.arange(n_samples, dtype=np.float32)
    gain_samples = np.interp(sample_idx, frame_centers, gain_frames).astype(np.float32)

    if data.ndim == 2:
        return (data * gain_samples[:, None]).astype(data.dtype, copy=False)
    return (data * gain_samples).astype(data.dtype, copy=False)


def _dfn_assets(cache_dir: Optional[str] = None) -> Tuple[Path, Path]:
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("arm64", "aarch64") else ("x86_64" if machine in ("amd64", "x64") else machine)
    key = (platform.system(), arch)
    if key not in DFN_RUNTIMES:
        raise RuntimeError(f"Speech cleanup (DeepFilterNet3) is unavailable for {key[0]} {key[1]}. Use mode='light'.")
    filename, digest = DFN_RUNTIMES[key]
    root = get_cache_dir(cache_dir) / "audio-cleanup" / DFN_VERSION
    exe = download_file(
        f"https://github.com/Rikorose/DeepFilterNet/releases/download/v{DFN_VERSION}/{filename}",
        root / filename,
        sha256=digest,
    )
    model = download_file(
        f"https://raw.githubusercontent.com/Rikorose/DeepFilterNet/{DFN_MODEL_REVISION}/models/DeepFilterNet3_onnx.tar.gz",
        root / "DeepFilterNet3_onnx.tar.gz",
        sha256=DFN_MODEL_HASH,
    )
    if os.name != "nt":
        exe.chmod(exe.stat().st_mode | 0o100)
    return exe, model


def cleanup_audio(
    audio: np.ndarray,
    sample_rate: int,
    mode: str = "off",
    strength: float = 12.0,
    cache_dir: Optional[str] = None,
) -> np.ndarray:
    """Optional local audio denoising (``'off'``, ``'light'`` FFmpeg, or ``'speech'`` DeepFilterNet3)."""
    if mode == "off":
        return audio
    if mode not in ("light", "speech"):
        raise ValueError(f"Unknown cleanup mode '{mode}'. Choose from: off, light, speech")
    strength = float(strength)
    if not math.isfinite(strength) or not 1.0 <= strength <= 30.0:
        raise ValueError("Cleanup strength must be between 1 and 30 dB")
    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0 or not data.any():
        return data

    rate = 48000
    common = math.gcd(int(sample_rate), rate)
    work = resample_poly(data, rate // common, int(sample_rate) // common, axis=0) if sample_rate != rate else data
    length = len(work)

    with tempfile.TemporaryDirectory(prefix="hsvc-cleanup-") as directory:
        folder = Path(directory)
        source, target = folder / "input.wav", folder / "output.wav"
        if mode == "light":
            ffmpeg = shutil.which("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
            if not ffmpeg:
                raise RuntimeError("Light cleanup requires FFmpeg on PATH.")
            sf.write(source, work, rate, subtype="FLOAT")
            filters = (
                f"apad=pad_dur=0.05,afftdn=nr={strength:g}:nf=-65:tn=1:gs=8,"
                f"atrim=start_sample=1200:end_sample={length + 1200},asetpts=PTS-STARTPTS"
            )
            res = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-af", filters, "-c:a", "pcm_f32le", str(target)],
                capture_output=True,
                text=True,
                timeout=max(120, int(length / rate * 2) + 60),
            )
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg cleanup failed: {(res.stderr or res.stdout)[-1000:]}")
        else:
            exe, model = _dfn_assets(cache_dir=cache_dir)
            padding = ((0, 4800),) + ((0, 0),) * (work.ndim - 1)
            sf.write(source, np.pad(work, padding), rate, subtype="FLOAT")
            out_dir = folder / "enhanced"
            out_dir.mkdir()
            res = subprocess.run(
                [str(exe), "-m", str(model), "-D", "-a", "100", "-o", str(out_dir), str(source)],
                capture_output=True,
                text=True,
                timeout=max(120, int(length / rate * 2) + 60),
            )
            if res.returncode != 0:
                raise RuntimeError(f"DeepFilterNet3 cleanup failed: {(res.stderr or res.stdout)[-1000:]}")
            target = out_dir / source.name

        cleaned, _ = sf.read(target, dtype="float32", always_2d=(work.ndim == 2))
        cleaned = cleaned[:length]
        if mode == "speech":
            original_mix = 10.0 ** (-strength / 20.0)
            cleaned = work * original_mix + cleaned * (1.0 - original_mix)

    if sample_rate != rate:
        cleaned = resample_poly(cleaned, int(sample_rate) // common, rate // common, axis=0)
    return cleaned[: len(data)].astype(np.float32)


def _k_weighting_sos(sample_rate: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting two-stage biquad filterbank (48 kHz exact or bilinear-scaled)."""
    from scipy.signal import bilinear, butter

    sr = float(sample_rate)
    # Stage 1: pre-filter high shelf (+4 dB above ~1.68 kHz)
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b_shelf = np.array(
        [(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0],
        dtype=np.float64,
    )
    a_shelf = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0], dtype=np.float64)
    # Stage 2: 2nd-order RLB high-pass (~38.135 Hz)
    sos_hp = butter(2, min(38.13547087602444, sr * 0.45), btype="high", fs=sr, output="sos")
    sos_shelf = np.array([[b_shelf[0], b_shelf[1], b_shelf[2], 1.0, a_shelf[1], a_shelf[2]]], dtype=np.float64)
    return np.vstack([sos_shelf, sos_hp])


def limit_loudness_lookahead(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -18.0,
    ceiling_db: float = -1.0,
    hold_ms: float = 50.0,
    ramp_ms: float = 20.0,
    max_boost_db: float = 18.0,
) -> np.ndarray:
    """ITU-R BS.1770 integrated loudness normalization + smooth look-ahead peak limiter.

    Stabilizes utterance loudness around ``target_lufs`` without per-cycle waveform clipping
    distortion: peaks above ``ceiling_db`` are reduced using a ``hold_ms`` symmetric peak
    hold window convolved with a ``ramp_ms`` raised-cosine smoothing kernel, while digital
    silence remains bit-exact zero.
    """
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import fftconvolve, sosfilt

    x = np.asarray(audio, dtype=np.float32)
    if x.size == 0 or float(np.max(np.abs(x))) < 1e-8:
        return x.copy()

    mono = x.mean(axis=1) if x.ndim > 1 else x
    sr = int(sample_rate)
    sos = _k_weighting_sos(sr)
    kw = sosfilt(sos, mono.astype(np.float64))

    block = max(1, int(round(0.400 * sr)))
    hop = max(1, int(round(0.100 * sr)))
    if len(kw) < block:
        mean_sq = float(np.mean(kw * kw))
        lufs = -0.691 + 10.0 * math.log10(max(mean_sq, 1e-12))
    else:
        n_blocks = 1 + (len(kw) - block) // hop
        cs = np.concatenate([[0.0], np.cumsum(kw * kw)])
        starts = np.arange(n_blocks) * hop
        energies = (cs[starts + block] - cs[starts]) / float(block)
        loud = -0.691 + 10.0 * np.log10(np.maximum(energies, 1e-12))
        abs_keep = loud > -70.0
        if not np.any(abs_keep):
            return x.copy()
        rel_thresh = -0.691 + 10.0 * math.log10(max(float(np.mean(energies[abs_keep])), 1e-12)) - 10.0
        rel_keep = abs_keep & (loud > rel_thresh)
        sel = energies[rel_keep] if np.any(rel_keep) else energies[abs_keep]
        lufs = -0.691 + 10.0 * math.log10(max(float(np.mean(sel)), 1e-12))

    gain_db = max(-24.0, min(float(max_boost_db), float(target_lufs) - lufs))
    y = x * float(10.0 ** (gain_db / 20.0))

    ceiling = float(10.0 ** (float(ceiling_db) / 20.0))
    abs_y = np.max(np.abs(y), axis=1) if y.ndim > 1 else np.abs(y)
    if float(np.max(abs_y)) <= ceiling:
        return y.astype(np.float32)

    hold_n = max(1, int(round(float(hold_ms) * 1e-3 * sr)))
    if hold_n % 2 == 0:
        hold_n += 1
    peak_env = maximum_filter1d(abs_y.astype(np.float64), size=hold_n, mode="constant", cval=0.0)
    raw_gain = np.minimum(1.0, ceiling / np.maximum(peak_env, 1e-12))

    ramp_n = max(3, int(round(float(ramp_ms) * 1e-3 * sr)))
    if ramp_n % 2 == 0:
        ramp_n += 1
    t = np.linspace(0.0, 1.0, ramp_n, dtype=np.float64)
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * t))
    win /= win.sum()
    smooth_gain = 1.0 - fftconvolve(1.0 - raw_gain, win, mode="same")
    smooth_gain = np.clip(smooth_gain, 0.0, 1.0)
    # Guarantee strict ceiling even on single-sample transients
    final_gain = np.minimum(smooth_gain, ceiling / np.maximum(abs_y.astype(np.float64), 1e-12)).astype(np.float32)
    if y.ndim > 1:
        final_gain = final_gain[:, None]
    out = y * final_gain
    # Preserve exact digital silence where input was bit-exact zero
    out = np.where(x == 0.0, 0.0, out)
    return out.astype(np.float32)


_AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus", ".aac")


def detect_clip_effective_bandwidth(
    audio: np.ndarray,
    sample_rate: int,
    max_sec: float = 30.0,
    band_step_hz: float = 500.0,
    rel_thresh_db: float = -54.0,
    mod_thresh_db: float = 7.0,
    dyn_thresh_db: float = 6.0,
) -> dict:
    """Estimate the true active vocal bandwidth of a clip, rejecting high-frequency stationary noise.

    Instead of trusting file header sample rates (which are often upsampled from 22/32/40 kHz
    or MP3-cut with flat hiss above the vocal cutoff), analyzes narrow high-frequency subbands
    above 4 kHz and requires **both**:
      1. Audible energy relative to the 0.3–4 kHz vocal core (``P95_active - core_P95 >= rel_thresh_db``), and
      2. Speech-correlated temporal modulation (``P95_active - quiet_median >= mod_thresh_db`` and
         ``P95_active - P20_active >= dyn_thresh_db``) so stationary noise shelves above a true
         voice cutoff (e.g. 40 kHz voice + 20–24 kHz hiss inside a 48 kHz container) are ignored.

    Returns:
        dict: ``header_sr``, ``effective_bw_hz``, ``raw_effective_sr``, and ``duration_sec``.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    sr = int(sample_rate)
    dur_sec = float(len(x)) / float(max(sr, 1))
    if len(x) < max(2048, sr // 2) or float(np.max(np.abs(x))) < 1e-6:
        return {
            "header_sr": sr,
            "effective_bw_hz": float(sr) * 0.5,
            "raw_effective_sr": float(sr),
            "duration_sec": dur_sec,
        }

    # For long recordings (> max_sec), pick active vocal windows + a quiet reference slice
    # rather than fixed start/end chunks (which often land in silent intros/outros of song stems).
    max_n = int(max_sec * sr)
    if len(x) > max_n:
        win_n = sr  # 1-second scan windows
        n_win = len(x) // win_n
        if n_win >= 4:
            rms_w = np.sqrt(np.mean(x[: n_win * win_n].reshape(n_win, win_n) ** 2, axis=1) + 1e-12)
            order = np.argsort(rms_w)
            n_pick = max(4, int(max_sec))
            n_quiet = max(2, min(4, n_pick // 6))
            n_act = min(n_win - n_quiet, n_pick - n_quiet)
            chosen = np.sort(np.concatenate([order[:n_quiet], order[-n_act:]]))
            x = np.concatenate([x[i * win_n : (i + 1) * win_n] for i in chosen])
        else:
            x = x[:max_n]

    n_fft = 2048 if sr >= 32000 else 1024
    hop = n_fft // 4
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = max(1, (len(x) - n_fft) // hop + 1)
    if n_frames < 8:
        return {
            "header_sr": sr,
            "effective_bw_hz": float(sr) * 0.5,
            "raw_effective_sr": float(sr),
            "duration_sec": dur_sec,
        }

    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    pwr = (spec.real ** 2 + spec.imag ** 2) / (n_fft * float(np.sum(win ** 2))) + 1e-18
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    core_mask = (freqs >= 300.0) & (freqs <= 4000.0)
    core_db = 10.0 * np.log10(np.mean(pwr[:, core_mask], axis=1) + 1e-18)
    core_p95 = float(np.percentile(core_db, 95))
    active_mask = core_db >= (core_p95 - 22.0)
    quiet_mask = core_db <= (core_p95 - 32.0)
    if int(active_mask.sum()) < 5:
        active_mask = core_db >= float(np.median(core_db))

    nyq = 0.5 * float(sr)
    eff_bw = min(nyq, 4000.0)
    consec_dead = 0
    f_lo = 4000.0
    while f_lo < nyq - 100.0:
        f_hi = min(nyq, f_lo + band_step_hz)
        bm = (freqs >= f_lo) & (freqs < f_hi)
        if np.any(bm):
            b_db = 10.0 * np.log10(np.mean(pwr[:, bm], axis=1) + 1e-18)
            p95_act = float(np.percentile(b_db[active_mask], 95))
            p20_act = float(np.percentile(b_db[active_mask], 20))
            rel_db = p95_act - core_p95
            dyn_db = p95_act - p20_act
            if int(quiet_mask.sum()) >= 5:
                mod_db = p95_act - float(np.median(b_db[quiet_mask]))
                has_voice_mod = mod_db >= mod_thresh_db
            else:
                has_voice_mod = dyn_db >= dyn_thresh_db

            if (rel_db >= rel_thresh_db) and has_voice_mod:
                eff_bw = f_hi
                consec_dead = 0
            else:
                consec_dead += 1
                if consec_dead >= 3:
                    break
        f_lo += band_step_hz

    raw_eff_sr = min(float(sr), 2.0 * eff_bw)
    return {
        "header_sr": sr,
        "effective_bw_hz": round(float(eff_bw), 1),
        "raw_effective_sr": round(float(raw_eff_sr), 1),
        "duration_sec": round(dur_sec, 2),
    }


def quantize_hsvc_sample_rate(
    raw_sr: float,
    max_header_sr: int = 48000,
    min_sr: int = 16000,
    max_sr: int = 48000,
    step_hz: int = 2000,
) -> int:
    """Snap a continuous effective sample rate to an exact HSVC-compatible multi-rate target.

    Supports arbitrary continuous rates in ``[min_sr, max_sr]`` at ``step_hz`` granularity
    (default 2,000 Hz, where both 10 ms ``hop_in`` and 5 ms ``hop_dec`` are exact integers),
    while preserving exact ``44100 Hz`` when a 44.1 kHz dataset genuinely uses its full band.
    """
    cap = min(int(max_sr), max(int(min_sr), int(max_header_sr)))
    # Preserve exact 44.1 kHz when the container is 44.1 kHz and voice reaches >= 20.2 kHz
    if int(max_header_sr) == 44100 and raw_sr >= 40400.0 and 44100 <= int(max_sr):
        return 44100
    # f_hi is already the upper edge of the last active 500 Hz band, so round cleanly without extra inflation
    target = min(float(cap), float(raw_sr))
    step = max(200, int(step_hz))
    snapped = int(round(target / float(step))) * step
    snapped = max(int(min_sr), min(int(max_sr), snapped))
    if snapped > cap:
        snapped = max(int(min_sr), (cap // step) * step)
    return snapped


def detect_dataset_sample_rate(
    source,
    max_clips: int = 24,
    min_sr: int = 16000,
    max_sr: int = 48000,
    step_hz: int = 2000,
) -> dict:
    """Detect the true duration-weighted median effective sample rate of an audio dataset.

    Args:
        source: Directory path, single audio file path, or sequence of audio file paths.
        max_clips: Maximum evenly-spaced files to analyze (default: 24).
        min_sr: Lower bound for adapted HSVC sample rate (default: 16000).
        max_sr: Upper bound for adapted HSVC sample rate (default: 48000).
        step_hz: Quantization granularity in Hz (default: 2000 -> exact integer hops).

    Returns:
        dict: ``selected_sr``, ``median_header_sr``, ``median_effective_bw_hz``,
        ``raw_effective_sr``, and ``clips_analyzed``.
    """
    import soundfile as sf

    files: list[str] = []
    if isinstance(source, (str, os.PathLike)):
        p = str(source)
        if os.path.isfile(p):
            files = [p]
        elif os.path.isdir(p):
            for root, _, names in os.walk(p):
                for fn in sorted(names):
                    if fn.lower().endswith(_AUDIO_EXTS):
                        files.append(os.path.join(root, fn))
    else:
        files = [str(x) for x in source if os.path.isfile(str(x))]

    if not files:
        return {
            "selected_sr": int(max_sr),
            "median_header_sr": int(max_sr),
            "median_effective_bw_hz": float(max_sr) * 0.5,
            "raw_effective_sr": float(max_sr),
            "clips_analyzed": 0,
        }

    files = sorted(files)
    if len(files) > max_clips:
        pick = np.linspace(0, len(files) - 1, num=max_clips, dtype=int)
        files = [files[i] for i in pick]

    bws, raws, hdrs, weights = [], [], [], []
    for fp in files:
        try:
            try:
                w, s = sf.read(fp, dtype="float32")
            except Exception:
                import torchaudio

                t_w, s = torchaudio.load(fp)
                w = t_w.float().numpy()
                if w.ndim == 2:
                    w = w.mean(axis=0)
            res = detect_clip_effective_bandwidth(w, int(s))
            bws.append(res["effective_bw_hz"])
            raws.append(res["raw_effective_sr"])
            hdrs.append(res["header_sr"])
            weights.append(max(0.5, min(60.0, res["duration_sec"])))
        except Exception:
            continue

    if not bws:
        return {
            "selected_sr": int(max_sr),
            "median_header_sr": int(max_sr),
            "median_effective_bw_hz": float(max_sr) * 0.5,
            "raw_effective_sr": float(max_sr),
            "clips_analyzed": 0,
        }

    def _weighted_median(vals, wts) -> float:
        order = np.argsort(vals)
        v_arr = np.asarray(vals, dtype=np.float64)[order]
        w_arr = np.asarray(wts, dtype=np.float64)[order]
        cdf = np.cumsum(w_arr) / float(np.sum(w_arr))
        idx = int(np.searchsorted(cdf, 0.5))
        return float(v_arr[min(idx, len(v_arr) - 1)])

    med_bw = _weighted_median(bws, weights)
    med_raw = _weighted_median(raws, weights)
    med_hdr = int(round(_weighted_median(hdrs, weights)))
    selected = quantize_hsvc_sample_rate(
        med_raw, max_header_sr=med_hdr, min_sr=min_sr, max_sr=max_sr, step_hz=step_hz
    )
    return {
        "selected_sr": int(selected),
        "median_header_sr": int(med_hdr),
        "median_effective_bw_hz": round(med_bw, 1),
        "raw_effective_sr": round(med_raw, 1),
        "clips_analyzed": len(bws),
    }


def compute_broadband_noise_prob(
    wav: np.ndarray,
    sr: int,
    n_frames: int,
    vuv_100hz: np.ndarray,
    energy_db_100hz: np.ndarray,
    *,
    smooth_frames: int = 5,
    causal: bool = True,
    flat_lo: float = 0.42,
    flat_hi: float = 0.54,
    harm_hi: float = 0.46,
) -> np.ndarray:
    """Estimate causal [0, 1] per-frame stationary broadband noise probability at 100 Hz.

    Combines four sample-rate-invariant acoustic cues:
      1. 1/f-whitened spectral flatness over 80–4000 Hz (pink/white noise is flat while
         both voiced vowels and formant-shaped whispers retain deep spectral valleys).
      2. Normalized pitch-lag autocorrelation peak over 75–500 Hz (voiced speech/singing > 0.55;
         broadband noise < 0.30).
      3. Low-to-mid broadband energy fraction (80–2500 Hz / 80–12000 Hz) so high-frequency
         sibilants (/s/, /sh/, /f/) never trigger flattening.
      4. Low RMVPE voicing confidence (``vuv < 0.22``) above silence floor.
    """
    n_frames = int(n_frames)
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)

    sr = int(sr)
    hop = max(1, int(round(sr / 100.0)))
    win_len = hop * 2
    n_fft = 1024 if sr >= 32000 else 512
    win_len = min(win_len, n_fft)

    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    need = n_frames * hop
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    else:
        x = x[:need]

    x_t = torch.from_numpy(x).unsqueeze(0)
    win = torch.hann_window(win_len)
    spec = torch.stft(
        x_t, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, center=True, return_complex=True
    )
    pwr = (spec.real.pow(2) + spec.imag.pow(2))[0, :, :n_frames]
    if pwr.shape[-1] < n_frames:
        pwr = F.pad(pwr, (0, n_frames - pwr.shape[-1]), mode="replicate")

    freqs = torch.linspace(0.0, float(sr) / 2.0, n_fft // 2 + 1)
    nyq = float(sr) / 2.0

    # 1. 1/f-whitened spectral flatness in 80..min(4000, nyq) Hz
    m_flat = (freqs >= 80.0) & (freqs <= min(4000.0, nyq))
    p_band = pwr[m_flat] * (freqs[m_flat].unsqueeze(1) / 80.0)
    gmean = torch.exp(torch.log(p_band.clamp_min(1e-12)).mean(dim=0))
    amean = p_band.mean(dim=0).clamp_min(1e-12)
    flatness = (gmean / amean).clamp(0.0, 1.0)

    # 2. Low-mid band fraction (80..2500 Hz vs 80..min(12000, nyq) Hz)
    m_low = (freqs >= 80.0) & (freqs <= min(2500.0, nyq))
    m_tot = (freqs >= 80.0) & (freqs <= min(12000.0, nyq))
    band_frac = (pwr[m_low].sum(dim=0) / pwr[m_tot].sum(dim=0).clamp_min(1e-12)).clamp(0.0, 1.0)

    # 3. Autocorrelation harmonicity over lags corresponding to 75..500 Hz
    ac_full = torch.fft.irfft(pwr.T, n=n_fft, dim=-1)
    ac0 = ac_full[:, 0].clamp_min(1e-12)
    lag_lo = max(1, int(sr / 500.0))
    lag_hi = min(n_fft // 2, max(lag_lo + 1, int(sr / 75.0)))
    harm_peak = (ac_full[:, lag_lo:lag_hi].amax(dim=-1) / ac0).clamp(0.0, 1.0)

    def _smooth(v: torch.Tensor) -> torch.Tensor:
        k = int(smooth_frames)
        if k <= 1 or v.numel() <= 1:
            return v
        v3 = v.view(1, 1, -1)
        if causal:
            v3 = F.pad(v3, (k - 1, 0), mode="replicate")
        else:
            p_l = k // 2
            p_r = k - 1 - p_l
            v3 = F.pad(v3, (p_l, p_r), mode="replicate")
        w = torch.ones(1, 1, k) / float(k)
        return F.conv1d(v3, w)[0, 0]

    flat_s = _smooth(flatness)
    harm_s = _smooth(harm_peak)
    bfrac_s = _smooth(band_frac)
    vuv_t = torch.from_numpy(np.asarray(vuv_100hz[:n_frames], dtype=np.float32))
    vuv_s = _smooth(vuv_t)
    e_t = torch.from_numpy(np.asarray(energy_db_100hz[:n_frames], dtype=np.float32))

    g_flat = ((flat_s - float(flat_lo)) / max(float(flat_hi - flat_lo), 1e-4)).clamp(0.0, 1.0)
    g_harm = ((float(harm_hi) - harm_s) / 0.14).clamp(0.0, 1.0)
    g_band = ((bfrac_s - 0.30) / 0.15).clamp(0.0, 1.0)
    g_vuv = ((0.22 - vuv_s) / 0.14).clamp(0.0, 1.0)
    g_active = ((e_t + 64.0) / 8.0).clamp(0.0, 1.0)
    return (g_flat * g_harm * g_band * g_vuv * g_active).clamp(0.0, 1.0).numpy().astype(np.float32)


def estimate_auto_pitch_shift(
    src_f0: np.ndarray,
    target_median_f0_hz: Optional[float],
    *,
    strength: float = 0.85,
    max_semitones: float = 12.0,
) -> float:
    """Estimate speech register-matching pitch shift in semitones toward ``target_median_f0_hz``.

    Intended for spoken voice conversion (preserve ``pitch_shift=0`` for musical singing).
    Returns ``0.0`` if either source or target lacks sufficient voiced frames.
    """
    if target_median_f0_hz is None or not math.isfinite(float(target_median_f0_hz)) or float(target_median_f0_hz) <= 40.0:
        return 0.0
    s_arr = np.asarray(src_f0, dtype=np.float32).reshape(-1)
    voiced = s_arr[s_arr > 40.0]
    if len(voiced) < 5:
        return 0.0
    src_med = float(np.median(voiced))
    delta = 12.0 * math.log2(float(target_median_f0_hz) / src_med) * float(strength)
    limit = abs(float(max_semitones))
    return float(max(-limit, min(limit, delta)))


def match_integrated_loudness(
    audio: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    *,
    min_loudness_lufs: float = -18.0,
    max_gain_db: float = 12.0,
    peak_ceiling: float = 0.99,
) -> np.ndarray:
    """Match ITU-R BS.1770-4 integrated loudness (LUFS) of ``audio`` to ``reference``.

    Enforces a floor of ``min_loudness_lufs`` so quiet targets remain audible, clamps gain
    adjustments to ``[-max_gain_db, +max_gain_db]``, guards peaks at ``peak_ceiling``, and
    leaves silent or very short (<400 ms) signals untouched.
    """
    out = np.asarray(audio, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    min_samples = max(1, int(round(0.4 * int(sample_rate))))
    if out.ndim == 0 or ref.ndim == 0:
        return out
    out_mono = out.mean(axis=1) if out.ndim > 1 else out
    ref_mono = ref.mean(axis=1) if ref.ndim > 1 else ref
    if len(out_mono) < min_samples or len(ref_mono) < min_samples:
        return out

    try:
        import torchaudio.functional as TAF

        in_lufs = float(TAF.loudness(torch.from_numpy(ref_mono).unsqueeze(0), int(sample_rate)).item())
        out_lufs = float(TAF.loudness(torch.from_numpy(out_mono).unsqueeze(0), int(sample_rate)).item())
    except Exception:
        return out

    if not (math.isfinite(in_lufs) and math.isfinite(out_lufs)):
        return out
    # Never amplify digital silence or near-silent noise floors.
    if in_lufs <= -60.0 or out_lufs <= -60.0:
        return out

    target_lufs = max(in_lufs, float(min_loudness_lufs))
    limit = abs(float(max_gain_db))
    gain_db = float(max(-limit, min(limit, target_lufs - out_lufs)))
    scaled = out * float(10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(scaled)))
    ceil = float(peak_ceiling)
    if peak > ceil > 0.0:
        scaled = scaled * (ceil / peak)
    return scaled.astype(np.float32, copy=False)
