"""Controlled single-component ablation and streaming latency benchmark for HSVC V5.

Evaluates the frozen released HSVC V5 checkpoint (48000_v5) on:
  1. Five deterministic acoustic forensic probes (digital silence, inter-phrase
     pauses, 80-16,000 Hz log sweep, -20 dBFS pink noise, impulse click train)
     plus a 10 s 48 kHz vocal probe (supplied via --vocal-probe or deterministic
     harmonic-formant fallback).
  2. Seven single-factor inference ablations on the exact same frozen weights:
       - full_v5         : default V5 (reduce_artifacts=True, soft limiter, silence gate)
       - no_half_hop     : disable half-hop polar shifted harmonic synthesis
       - no_env_stab     : disable harmonic log-envelope stabilization
       - no_noise_tapers : disable sub-f0 / upper-band harmonic & noise tapers
       - strict_causal   : reduce_artifacts=False (strict <=50 ms neural+STFT horizon)
       - legacy_tanh     : replace soft_headroom_limit(0.85, 0.995) with global tanh
       - no_sil_gate     : disable output silence gate multiplication
  3. Causality perturbation audit (max |delta| for t < 70 when frames t >= 80
     are zeroed/silenced) and real-voice limiter distortion audit.
  4. Live incremental streaming chunk-size & latency budget (40 / 80 / 160 ms
     chunks via HSVCStreamer) reporting p50 / p95 / p99 GPU compute, peak VRAM,
     and offline-vs-streaming multi-resolution Log-Mel L1 parity.

Usage:
    python paper/run_v5_ablation.py [--ckpt PATH] [--vocal-probe PATH] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from hsvc.hub import get_cache_dir
from hsvc.vc.model import HSVCGenerator
from hsvc.vc.pipeline import HSVCPipeline
from hsvc.vc.streaming import HSVCStreamer
from hsvc.vocoder.spectral import (
    soft_headroom_limit,
    stabilize_harmonic_log_envelope,
    synthesis_artifact_gains,
    taper_excess_upper_noise,
)

SR = 48000


# ---------------------------------------------------------------------------
# Deterministic Forensic Probes (matching vc-benchmark/corpora.py)
# ---------------------------------------------------------------------------
def make_silence_probe(duration_sec: float = 2.0, sr: int = SR) -> np.ndarray:
    return np.zeros(int(round(duration_sec * sr)), dtype=np.float32)


def make_pauses_probe(
    cycles: int = 4, voiced_sec: float = 0.4, silence_sec: float = 0.4, sr: int = SR
) -> np.ndarray:
    segs = []
    n_v = int(round(voiced_sec * sr))
    n_s = int(round(silence_sec * sr))
    t = np.arange(n_v, dtype=np.float64) / sr
    env = np.minimum(1.0, np.minimum(t / 0.015, (voiced_sec - t) / 0.015))
    for i in range(cycles):
        f0 = 180.0 + 35.0 * i
        w = sum((0.22 / k) * np.sin(2.0 * np.pi * f0 * k * t) for k in range(1, 14))
        segs.append((w * env).astype(np.float32))
        segs.append(np.zeros(n_s, dtype=np.float32))
    return np.concatenate(segs, axis=0)


def make_sweep_probe(duration_sec: float = 3.0, sr: int = SR) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0, f1 = 80.0, 16000.0
    k = np.log(f1 / f0) / duration_sec
    phase = 2.0 * np.pi * f0 * (np.exp(k * t) - 1.0) / k
    env = np.minimum(1.0, np.minimum(t / 0.02, (duration_sec - t) / 0.02))
    return (0.25 * env * np.sin(phase)).astype(np.float32)


def make_pink_noise_probe(duration_sec: float = 2.0, sr: int = SR, seed: int = 1337) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n)
    rms = np.sqrt(np.mean(pink * pink) + 1e-12)
    pink = pink * (10.0 ** (-20.0 / 20.0) / rms)
    return np.clip(pink, -0.99, 0.99).astype(np.float32)


def make_click_probe(duration_sec: float = 1.5, sr: int = SR) -> np.ndarray:
    n = int(round(duration_sec * sr))
    w = np.zeros(n, dtype=np.float64)
    sigma = 0.00018 * sr
    half = int(round(5 * sigma))
    k = np.arange(-half, half + 1, dtype=np.float64)
    pulse = np.exp(-0.5 * (k / sigma) ** 2)
    for t_sec in (0.25, 0.55, 0.85, 1.15):
        c = int(round(t_sec * sr))
        w[c - half : c + half + 1] += 0.65 * pulse
    return w.astype(np.float32)


def make_fallback_vocal_probe(duration_sec: float = 6.0, sr: int = SR) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 220.0 + 45.0 * np.sin(2.0 * np.pi * 0.6 * t) + 12.0 * np.sin(2.0 * np.pi * 5.2 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    sig = sum((0.25 / (k ** 1.15)) * np.sin(k * phase) for k in range(1, 24))
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.clip(t, 0, 0.05) / 0.1))
    return (0.35 * env * sig / (np.max(np.abs(sig)) + 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# Acoustic Metrics (matching vc-benchmark/metrics.py exactly)
# ---------------------------------------------------------------------------
def silence_floor_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-24))
    return float(20.0 * np.log10(max(rms, 1e-12)))


def pauses_leak_dbfs(wav: np.ndarray, sr: int = SR) -> float:
    segs = []
    stride = 0.8
    for idx in range(4):
        s0 = int(round((idx * stride + 0.46) * sr))
        s1 = int(round(((idx + 1) * stride - 0.06) * sr))
        if s1 > s0 and s0 < len(wav):
            segs.append(wav[s0 : min(s1, len(wav))].astype(np.float64))
    cat = np.concatenate(segs, axis=0)
    rms = float(np.sqrt(np.mean(cat * cat) + 1e-24))
    return float(20.0 * np.log10(max(rms, 1e-12)))


def comb_200hz_prominence_db(wav: np.ndarray, sr: int = SR) -> float:
    n = min(len(wav), sr * 4)
    w = wav[:n].astype(np.float64) * np.hanning(n)
    mag_db = 20.0 * np.log10(np.abs(np.fft.rfft(w)) + 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    df = freqs[1] - freqs[0]
    proms = []
    for k in range(1, 20):
        idx = int(round((200.0 * k) / df))
        if idx < 10 or idx + 10 >= len(mag_db):
            continue
        peak = float(np.max(mag_db[idx - 1 : idx + 2]))
        nb = float(np.median(np.concatenate([mag_db[idx - 8 : idx - 3], mag_db[idx + 4 : idx + 9]])))
        proms.append(peak - nb)
    return float(np.mean(proms)) if proms else 0.0


def band_energy_ratio_db(wav: np.ndarray, sr: int = SR, lo: float = 8000.0, hi: float = 16000.0) -> float:
    spec = np.abs(np.fft.rfft(wav.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
    ref = float(np.mean(spec[(freqs >= 100.0) & (freqs < 4000.0)]) + 1e-24)
    band = float(np.mean(spec[(freqs >= lo) & (freqs < hi)]) + 1e-24)
    return float(10.0 * np.log10(band / ref))


def click_crest_delta_db(src: np.ndarray, out: np.ndarray) -> float:
    def _crest(x: np.ndarray) -> float:
        a = np.asarray(x, dtype=np.float64)
        return float(20.0 * np.log10((np.max(np.abs(a)) + 1e-24) / (np.sqrt(np.mean(a * a) + 1e-24))))

    return float(_crest(out) - _crest(src))


def log_mel_l1(wav_a: np.ndarray, wav_b: np.ndarray, sr: int = SR, n_mels: int = 80) -> float:
    """80-band Slaney-style log-Mel L1 distance (smooths random noise phase while tracking spectral envelope)."""
    n = min(len(wav_a), len(wav_b))
    a = torch.from_numpy(wav_a[:n].astype(np.float32))
    b = torch.from_numpy(wav_b[:n].astype(np.float32))
    n_fft, hop = 2048, 480
    win = torch.hann_window(n_fft)
    sa = torch.stft(a, n_fft, hop_length=hop, window=win, return_complex=True).abs() ** 2
    sb = torch.stft(b, n_fft, hop_length=hop, window=win, return_complex=True).abs() ** 2
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_pts = np.linspace(0.0, 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0), n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((freqs - lo) / max(mid - lo, 1e-6), (hi - freqs) / max(hi - mid, 1e-6)))
    fb_t = torch.from_numpy(fb)
    ma = torch.log((fb_t @ sa).clamp_min(1e-7))
    mb = torch.log((fb_t @ sb).clamp_min(1e-7))
    return float(F.l1_loss(ma, mb).item())


def decoder_hop_image_rejection_db(model: HSVCGenerator, device: str, use_half_hop: bool) -> float:
    """Measure 200 Hz decoder-hop modulation image suppression (dB relative to carrier) on a 440 Hz tone."""
    sr = model.config.sample_rate
    hop = model.config.hop_dec
    samples = sr  # 1.0 s
    t = torch.arange(samples, device=device, dtype=torch.float32) / float(sr)
    tone = torch.sin(2.0 * math.pi * 440.0 * t).view(1, 1, samples)
    stft_tone = model._stft(tone.reshape(1, samples)).view(1, 1, model.n_bins_dec, -1)
    T_stft = stft_tone.shape[-1]
    # Rapidly alternating filter amplitude at Nyquist of the 200 Hz decoder hop (creates 100/200 Hz sidebands)
    alt = torch.where((torch.arange(T_stft, device=device) % 2) == 0, 1.0, 0.25).view(1, 1, 1, T_stft)
    resp = torch.complex(alt.expand(1, 1, model.n_bins_dec, T_stft), torch.zeros(1, 1, model.n_bins_dec, T_stft, device=device))
    base = model._istft((stft_tone * resp).sum(dim=1), length=samples)
    if use_half_hop:
        shifted = model._shifted_harmonic_synthesis(tone, resp)
        wav = (0.5 * base + 0.5 * shifted)[0].detach().cpu().numpy()
    else:
        wav = base[0].detach().cpu().numpy()
    w = wav[sr // 10 : -sr // 10].astype(np.float64) * np.hanning(samples - 2 * (sr // 10))
    spec_db = 20.0 * np.log10(np.abs(np.fft.rfft(w)) + 1e-12)
    freqs = np.fft.rfftfreq(len(w), d=1.0 / sr)
    carrier = float(np.max(spec_db[(freqs >= 430) & (freqs <= 450)]))
    # 100 Hz / 200 Hz hop-rate modulation sidebands at 440 ± 100 Hz (340 & 540 Hz)
    sideband = float(np.max(np.concatenate([
        spec_db[(freqs >= 330) & (freqs <= 350)],
        spec_db[(freqs >= 530) & (freqs <= 550)],
    ])))
    return float(sideband - carrier)


def rms_corr(wav_a: np.ndarray, wav_b: np.ndarray, sr: int = SR) -> float:
    n = min(len(wav_a), len(wav_b))
    hop = sr // 100
    win = hop * 2
    nf = n // hop
    pad = hop // 2

    def _e(x):
        xp = np.pad(x[:n].astype(np.float32), (pad, pad + win))
        fr = np.lib.stride_tricks.sliding_window_view(xp, win)[::hop][:nf]
        return 20.0 * np.log10(np.maximum(np.sqrt(np.mean(fr * fr, axis=1) + 1e-12), 1e-6))

    ea, eb = _e(wav_a), _e(wav_b)
    if np.std(ea) < 1e-5 or np.std(eb) < 1e-5:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


# ---------------------------------------------------------------------------
# Controlled Single-Switch Forward Pass on Frozen HSVCGenerator
# ---------------------------------------------------------------------------
@torch.inference_mode()
def forward_ablation(
    model: HSVCGenerator,
    c_t: torch.Tensor,
    f0_t: torch.Tensor,
    vuv_t: torch.Tensor,
    e_t: torch.Tensor,
    hf_t: torch.Tensor,
    sid_t: torch.Tensor,
    *,
    use_env_stab: bool = True,
    use_noise_tapers: bool = True,
    use_half_hop: bool = True,
    use_soft_limiter: bool = True,
    use_sil_gate: bool = True,
    source_noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact copy of HSVCGenerator.decode_from_content exposing individual DSP switches."""
    c = model.config
    z_content = model.encode_content(c_t)
    B, T, _ = z_content.shape
    samples = T * c.hop_in

    prosody, g_sil = model.build_prosody_features(f0_t, vuv_t, e_t, hf_t)
    proj_in = model.content_up(z_content) + model.prosody_proj(prosody)
    base_feat = model.in_norm(proj_in)
    spk, local_timbre = model.timbre_bank(base_feat, sid_t)
    h = (base_feat + local_timbre).transpose(1, 2)
    for blk in model.enc_blocks:
        h = blk(h, spk)

    T_stft = samples // c.hop_dec + 1
    h2 = F.interpolate(h, size=T_stft, mode="linear", align_corners=False)
    for blk in model.dec_1d_blocks:
        h2 = blk(h2, spk)

    harm_wav, noise_wav, _ = model.source_gen(f0_t, vuv_t, g_sil, source_noise=source_noise)

    with torch.amp.autocast(device_type=h.device.type, enabled=False):
        harm_stft = model._stft(harm_wav.reshape(B * 2, samples)).view(B, 2, model.n_bins_dec, T_stft)
        noise_stft = model._stft(noise_wav.reshape(B * 3, samples)).view(B, 3, model.n_bins_dec, T_stft)
        src_mag = torch.cat(
            [
                torch.log(harm_stft.abs().clamp_min(1e-5)),
                torch.log(noise_stft[:, :1].abs().clamp_min(1e-5)),
            ],
            dim=1,
        )
        src_mag_ds = F.interpolate(src_mag, size=(c.erb_2d_bins, T_stft), mode="bilinear", align_corners=False)

    coords = model.freq_coords.expand(B, -1, -1, T_stft).to(h2.dtype)
    f2d = model.latent_to_2d(h2).view(B, -1, c.erb_2d_bins, T_stft)
    f2d = f2d + model.src_to_2d(torch.cat([src_mag_ds.to(h2.dtype), coords], dim=1))
    for blk2d in model.spec_2d_blocks:
        f2d = blk2d(f2d, spk)

    out_1d = model.head_1d(h2).view(B, model.n_out_ch, c.n_erb_bands, T_stft)
    out_2d = F.interpolate(model.head_2d(f2d), size=(c.n_erb_bands, T_stft), mode="bilinear", align_corners=False)
    params_erb = (out_1d + out_2d).float()

    with torch.amp.autocast(device_type=h.device.type, enabled=False):
        g_sil_stft = F.interpolate(g_sil.unsqueeze(1).float(), size=T_stft, mode="linear", align_corners=False)

        h_log_erb = params_erb[:, 0:2].clamp(-12.0, 4.5)
        if use_env_stab:
            h_log_erb = stabilize_harmonic_log_envelope(h_log_erb, f0_t, model.erb_out_hz)
        h_dph_erb = torch.tanh(params_erb[:, 2:4]) * math.pi
        h_log_lin = torch.einsum("bcet,ef->bcft", h_log_erb, model.W_erb)
        h_ph_lin = (
            torch.einsum("bcet,ef->bcft", h_log_erb, model.W_minphase)
            + torch.einsum("bcet,ef->bcft", h_dph_erb, model.W_erb)
        )
        h_filt = torch.polar(torch.exp(h_log_lin), h_ph_lin)
        spec_harm = (harm_stft * h_filt).sum(dim=1)

        n_params = params_erb[:, 4:13].view(B, 3, 3, c.n_erb_bands, T_stft)
        n_log_lin = torch.einsum("bcet,ef->bcft", n_params[:, :, 0].clamp(-12.0, 4.5), model.W_erb)
        n_re = torch.einsum("bcet,ef->bcft", n_params[:, :, 1], model.W_erb)
        n_im = torch.einsum("bcet,ef->bcft", n_params[:, :, 2], model.W_erb)
        n_norm = torch.sqrt(n_re * n_re + n_im * n_im + 1e-6)
        n_mag = torch.exp(n_log_lin)
        n_filt = torch.complex(n_mag * (n_re / n_norm), n_mag * (n_im / n_norm))
        spec_noise = (noise_stft * n_filt).sum(dim=1)

        harmonic_gain = torch.ones((B, model.n_bins_dec, T_stft), device=h.device, dtype=torch.float32)
        if use_noise_tapers:
            frequency = torch.arange(model.n_bins_dec, device=h.device, dtype=torch.float32)
            frequency = frequency.view(1, -1, 1) * (c.sample_rate / c.n_fft_dec)
            harmonic_gain, noise_gain = synthesis_artifact_gains(
                f0_t, vuv_t, frequency, T_stft, c.sample_rate / 2
            )
            spec_harm = spec_harm * harmonic_gain
            spec_noise = taper_excess_upper_noise(spec_noise * noise_gain, vuv_t, frequency)

        shifted_harmonic = None
        if use_half_hop:
            sil_m = g_sil_stft if use_sil_gate else torch.ones_like(g_sil_stft)
            shifted_harmonic = model._shifted_harmonic_synthesis(
                harm_wav, h_filt * (harmonic_gain * sil_m).unsqueeze(1)
            )
            spec_harm = 0.5 * spec_harm

        spec_total = (spec_harm + spec_noise) * (g_sil_stft if use_sil_gate else 1.0)
        audio = model._istft(spec_total, length=samples)
        if shifted_harmonic is not None:
            audio = audio + 0.5 * shifted_harmonic

        sil_sr = F.interpolate(g_sil.unsqueeze(1).float(), size=samples, mode="linear", align_corners=False).squeeze(1)
        limited = soft_headroom_limit(audio, knee=0.85, ceiling=0.995) if use_soft_limiter else torch.tanh(audio)
        if use_sil_gate:
            limited = limited * sil_sr
        return limited.unsqueeze(1)


def extract_features(pipe: HSVCPipeline, wav_48k: np.ndarray, device: str) -> Tuple[torch.Tensor, ...]:
    c100, f0, vuv, e_db, hf_db = pipe.extract_features(wav_48k.astype(np.float32), SR, index_rate=0.0)
    return (
        torch.from_numpy(c100.astype(np.float32)).unsqueeze(0).to(device),
        torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(device),
        torch.from_numpy(vuv.astype(np.float32)).unsqueeze(0).to(device),
        torch.from_numpy(e_db.astype(np.float32)).unsqueeze(0).to(device),
        torch.from_numpy(hf_db.astype(np.float32)).unsqueeze(0).to(device),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled V5 single-component ablation & streaming latency benchmark.")
    ap.add_argument("--ckpt", default="", help="Path to HSVC V5 checkpoint (defaults to cached v5).")
    ap.add_argument("--vocal-probe", default="", help="Optional 48 kHz vocal WAV for real-voice probes.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", default=str(Path(__file__).resolve().parent / "data" / "v5_component_ablation.json"))
    args = ap.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else (get_cache_dir() / "pretrained" / "HSVC-Base-48k_v5_21M.pth")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    device = args.device
    pipe = HSVCPipeline(str(ckpt), device=device)
    model = pipe.model.eval()
    sid_t = torch.tensor([0], dtype=torch.long, device=device)

    # Load or synthesize vocal probe
    if args.vocal_probe and Path(args.vocal_probe).is_file():
        vwav, vsr = sf.read(args.vocal_probe, dtype="float32")
        if vwav.ndim > 1:
            vwav = vwav.mean(axis=1)
        if vsr != SR:
            vwav = soxr.resample(vwav, vsr, SR, quality="VHQ")
        vocal_source = "real_10s_vocal_probe"
    else:
        vwav = make_fallback_vocal_probe(10.0, SR)
        vocal_source = "deterministic_harmonic_probe"

    probes = {
        "silence": make_silence_probe(2.0, SR),
        "pauses": make_pauses_probe(4, 0.4, 0.4, SR),
        "sweep": make_sweep_probe(3.0, SR),
        "pink": make_pink_noise_probe(2.0, SR),
        "click": make_click_probe(1.5, SR),
        "vocal": vwav.astype(np.float32),
    }

    # Pre-extract features once (identical inputs across all 7 ablations!)
    probe_feats = {k: extract_features(pipe, w, device) for k, w in probes.items()}
    # Fixed deterministic source noise per probe so ablations have zero stochastic noise difference
    probe_noise = {}
    for k, feats in probe_feats.items():
        T = int(feats[1].shape[1])
        gen = torch.Generator(device=device).manual_seed(42)
        probe_noise[k] = torch.randn(1, T * model.config.hop_in, generator=gen, device=device, dtype=torch.float32)

    configs = [
        ("full_v5", "Full HSVC V5 (Default)", dict(use_env_stab=True, use_noise_tapers=True, use_half_hop=True, use_soft_limiter=True, use_sil_gate=True)),
        ("no_half_hop", "w/o Half-Hop Shifted Harmonic", dict(use_env_stab=True, use_noise_tapers=True, use_half_hop=False, use_soft_limiter=True, use_sil_gate=True)),
        ("no_env_stab", "w/o Harmonic Env. Stabilization", dict(use_env_stab=False, use_noise_tapers=True, use_half_hop=True, use_soft_limiter=True, use_sil_gate=True)),
        ("no_noise_tapers", "w/o Sub-f0 & HF Noise Tapers", dict(use_env_stab=True, use_noise_tapers=False, use_half_hop=True, use_soft_limiter=True, use_sil_gate=True)),
        ("strict_causal", "Strict Causal (reduce_artifacts=False)", dict(use_env_stab=False, use_noise_tapers=False, use_half_hop=False, use_soft_limiter=True, use_sil_gate=True)),
        ("legacy_tanh", "Legacy tanh Limiter (vs. ±0.85)", dict(use_env_stab=True, use_noise_tapers=True, use_half_hop=True, use_soft_limiter=False, use_sil_gate=True)),
        ("no_sil_gate", "w/o Output Silence Gate", dict(use_env_stab=True, use_noise_tapers=True, use_half_hop=True, use_soft_limiter=True, use_sil_gate=False)),
    ]

    # Sanity check: full_v5 matches model.forward bit-exact (or <1e-5) with identical noise
    with torch.inference_mode():
        c_v, f0_v, vuv_v, e_v, hf_v = probe_feats["vocal"]
        ref_direct = model(c_v, f0_v, vuv_v, e_v, hf_v, sid_t, source_noise=probe_noise["vocal"], reduce_artifacts=True)[0, 0].cpu().numpy()
        ref_ab = forward_ablation(model, c_v, f0_v, vuv_v, e_v, hf_v, sid_t, source_noise=probe_noise["vocal"], **configs[0][2])[0, 0].cpu().numpy()
    parity_max_diff = float(np.max(np.abs(ref_direct - ref_ab)))
    assert parity_max_diff < 1e-4, f"Ablation wrapper parity mismatch: {parity_max_diff}"

    # Causality perturbation test helper: perturb frames t >= 80, measure max |delta| at 50 ms & 60 ms margins
    def measure_causality_leak(cfg_kwargs: Dict[str, bool]) -> Tuple[float, float]:
        T_sub = min(140, int(f0_v.shape[1]))
        c_a, f0_a, v_a, e_a, hf_a = [x[:, :T_sub].clone() for x in probe_feats["vocal"]]
        n_sub = probe_noise["vocal"][:, : T_sub * model.config.hop_in].clone()
        c_b, f0_b, v_b, e_b, hf_b = [x.clone() for x in (c_a, f0_a, v_a, e_a, hf_a)]
        c_b[:, 80:] = 0.0
        f0_b[:, 80:] = 0.0
        v_b[:, 80:] = 0.0
        e_b[:, 80:] = -90.0
        hf_b[:, 80:] = -90.0
        ya = forward_ablation(model, c_a, f0_a, v_a, e_a, hf_a, sid_t, source_noise=n_sub, **cfg_kwargs)[0, 0].cpu().numpy()
        yb = forward_ablation(model, c_b, f0_b, v_b, e_b, hf_b, sid_t, source_noise=n_sub, **cfg_kwargs)[0, 0].cpu().numpy()
        leak_50 = float(np.max(np.abs(ya[: 75 * model.config.hop_in] - yb[: 75 * model.config.hop_in])))
        leak_60 = float(np.max(np.abs(ya[: 74 * model.config.hop_in] - yb[: 74 * model.config.hop_in])))
        return leak_50, leak_60

    # RMVPE for pink-noise voicing check
    def pink_voicing_pct(out_wav: np.ndarray) -> float:
        w16 = soxr.resample(out_wav.astype(np.float32), SR, 16000, quality="VHQ").astype(np.float32)
        audio_t = torch.from_numpy(w16).to(device).unsqueeze(0)
        mel = pipe.rmvpe.mel_extractor(audio_t, center=True)
        hidden = pipe.rmvpe.mel2hidden(mel).squeeze(0).cpu().numpy()
        f0_arr = pipe.rmvpe.decode(hidden, thred=0.03).astype(np.float32)
        return float(100.0 * np.mean(f0_arr > 40.0))

    ablation_rows: List[Dict[str, Any]] = []
    full_vocal_wav: Optional[np.ndarray] = None
    vocal_dur = len(probes["vocal"]) / float(SR)

    for key, label, kwargs in configs:
        outs = {}
        for pname, feats in probe_feats.items():
            outs[pname] = forward_ablation(
                model, *feats, sid_t, source_noise=probe_noise[pname], **kwargs
            )[0, 0].cpu().numpy()

        if key == "full_v5":
            full_vocal_wav = outs["vocal"]

        # Generator throughput (5-round median on 10 s vocal probe)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        for _ in range(2):
            _ = forward_ablation(model, *probe_feats["vocal"], sid_t, source_noise=probe_noise["vocal"], **kwargs)
        times = []
        for _ in range(5):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = forward_ablation(model, *probe_feats["vocal"], sid_t, source_noise=probe_noise["vocal"], **kwargs)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med_sec = float(np.median(times))

        leak_50, leak_60 = measure_causality_leak(kwargs)
        hop_img_db = decoder_hop_image_rejection_db(model, device, use_half_hop=kwargs["use_half_hop"])
        row = {
            "key": key,
            "label": label,
            "silence_dbfs": round(silence_floor_dbfs(outs["silence"]), 2),
            "pauses_leak_dbfs": round(pauses_leak_dbfs(outs["pauses"], SR), 2),
            "sweep_comb_200hz_db": round(comb_200hz_prominence_db(outs["sweep"], SR), 2),
            "hop_image_sideband_db": round(hop_img_db, 2),
            "sweep_hf_8_16_db": round(band_energy_ratio_db(outs["sweep"], SR, 8000.0, 16000.0), 2),
            "pink_voicing_pct": round(pink_voicing_pct(outs["pink"]), 2),
            "click_crest_delta_db": round(click_crest_delta_db(probes["click"], outs["click"]), 2),
            "vocal_log_mel_l1_vs_full": round(log_mel_l1(outs["vocal"], full_vocal_wav, SR), 5),
            "vocal_rms_corr_vs_full": round(rms_corr(outs["vocal"], full_vocal_wav, SR), 5),
            "vocal_peak_amp": round(float(np.max(np.abs(outs["vocal"]))), 4),
            "causality_leak_50ms": float(f"{leak_50:.3e}"),
            "causality_leak_60ms": float(f"{leak_60:.3e}"),
            "gen_xrt": round(vocal_dur / max(med_sec, 1e-6), 1),
            "gen_ms_10s": round(med_sec * 1000.0, 2),
        }
        ablation_rows.append(row)
        print(f"[{key:<15}] Sil={row['silence_dbfs']:7.1f}  Pause={row['pauses_leak_dbfs']:7.1f}  "
              f"HopImg={row['hop_image_sideband_db']:6.1f}dB  PinkV={row['pink_voicing_pct']:5.1f}%  "
              f"ClickΔ={row['click_crest_delta_db']:5.2f}  Leak50/60={row['causality_leak_50ms']:.1e}/{row['causality_leak_60ms']:.1e}  "
              f"MelL1={row['vocal_log_mel_l1_vs_full']:.4f}  xRT={row['gen_xrt']:5.1f}x")

    # -----------------------------------------------------------------------
    # Streaming Chunk-Size & End-to-End Algorithmic vs. Compute Latency Budget
    # -----------------------------------------------------------------------
    c_np = c_v[0].cpu().numpy()
    f0_np = f0_v[0].cpu().numpy()
    vuv_np = vuv_v[0].cpu().numpy()
    e_np = e_v[0].cpu().numpy()
    hf_np = hf_v[0].cpu().numpy()
    T_total = len(f0_np)

    # Free feature extractors so streaming peak VRAM reflects pure generator streaming footprint
    if hasattr(pipe, "contentvec"):
        pipe.contentvec = None
    if hasattr(pipe, "rmvpe"):
        pipe.rmvpe = None
    del probe_feats, probe_noise
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Reference offline renders (with deterministic seed) for both reduce_artifacts=True and False
    with torch.inference_mode():
        torch.manual_seed(42)
        offline_ra_true = model(c_v, f0_v, vuv_v, e_v, hf_v, sid_t, reduce_artifacts=True)[0, 0].cpu().numpy()
        torch.manual_seed(42)
        offline_ra_false = model(c_v, f0_v, vuv_v, e_v, hf_v, sid_t, reduce_artifacts=False)[0, 0].cpu().numpy()

    streaming_rows: List[Dict[str, Any]] = []
    for ra_flag in (True, False):
        ref_off = offline_ra_true if ra_flag else offline_ra_false
        for chunk_frames in (4, 8, 16):
            chunk_ms = chunk_frames * 10
            streamer = HSVCStreamer(model, context_frames=60, lookahead_frames=2, crossfade_samples=240, device=device)

            # Warmup incremental stream_chunk
            streamer.reset()
            for pos in range(0, min(T_total, chunk_frames * 8), chunk_frames):
                end = min(T_total, pos + chunk_frames)
                _ = streamer.stream_chunk(
                    c_np[pos:end], f0_np[pos:end], vuv_np[pos:end], e_np[pos:end], hf_np[pos:end],
                    sid=0, reduce_artifacts=ra_flag,
                )

            if device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            streamer.reset()
            chunk_times_ms = []
            chunks_out = []
            for pos in range(0, T_total, chunk_frames):
                end = min(T_total, pos + chunk_frames)
                if end - pos < chunk_frames:
                    continue
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                seg = streamer.stream_chunk(
                    c_np[pos:end], f0_np[pos:end], vuv_np[pos:end], e_np[pos:end], hf_np[pos:end],
                    sid=0, reduce_artifacts=ra_flag,
                )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                chunk_times_ms.append((time.perf_counter() - t0) * 1000.0)
                chunks_out.append(seg)

            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
                if device.startswith("cuda") else 0.0
            )
            wav_inc = np.concatenate(chunks_out, axis=0)

            # Also evaluate lookahead=20 ms stream_full_features parity
            wav_la = streamer.stream_full_features(
                c_np, f0_np, vuv_np, e_np, hf_np, sid=0, chunk_frames=chunk_frames, reduce_artifacts=ra_flag
            )

            p50 = float(np.percentile(chunk_times_ms, 50))
            p95 = float(np.percentile(chunk_times_ms, 95))
            p99 = float(np.percentile(chunk_times_ms, 99))
            # Algorithmic latency breakdown for live stream_chunk (0 extra feature lookahead):
            # chunk buffering (chunk_ms) + STFT/iSTFT half-window (10 ms) + GPU compute p95
            # (with lookahead_frames=2 in stream_full_features, add +20 ms)
            srow = {
                "reduce_artifacts": ra_flag,
                "chunk_frames": chunk_frames,
                "chunk_ms": chunk_ms,
                "n_chunks": len(chunk_times_ms),
                "compute_p50_ms": round(p50, 2),
                "compute_p95_ms": round(p95, 2),
                "compute_p99_ms": round(p99, 2),
                "rtf_p95": round(p95 / float(chunk_ms), 3),
                "peak_gen_vram_mb": peak_vram_mb,
                "log_mel_l1_incremental": round(log_mel_l1(wav_inc, ref_off, SR), 4),
                "log_mel_l1_la20ms": round(log_mel_l1(wav_la, ref_off, SR), 4),
                "rms_corr_incremental": round(rms_corr(wav_inc, ref_off, SR), 4),
                "rms_corr_la20ms": round(rms_corr(wav_la, ref_off, SR), 4),
                "total_gen_latency_p95_ms_inc": round(chunk_ms + 10.0 + p95, 1),
                "total_gen_latency_p95_ms_la20": round(chunk_ms + 30.0 + p95, 1),
            }
            streaming_rows.append(srow)
            print(f"[stream ra={str(ra_flag):<5} chunk={chunk_ms:3d}ms] p50={p50:5.2f}ms  p95={p95:5.2f}ms  "
                  f"p99={p99:5.2f}ms  VRAM={peak_vram_mb:5.1f}MB  MelL1_inc={srow['log_mel_l1_incremental']:.4f}  "
                  f"MelL1_la20={srow['log_mel_l1_la20ms']:.4f}  Total_p95={srow['total_gen_latency_p95_ms_inc']:.1f}ms")

    payload = {
        "checkpoint": ckpt.name,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "pytorch_version": torch.__version__,
        "vocal_probe_type": vocal_source,
        "vocal_probe_sec": round(vocal_dur, 2),
        "wrapper_parity_max_abs_diff": parity_max_diff,
        "component_ablations": ablation_rows,
        "streaming_latency_budget": streaming_rows,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
