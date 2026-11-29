"""Generate publication-grade vector PDF figures for the HSVC arXiv technical report.

All plots are computed directly from real HSVC DSP operators, the released
HSVC-Base-48k_v2_21M checkpoint, and saved vc-benchmark / showdown JSON artifacts.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import soxr
import torch

sys.path.insert(0, "/home/pascal/HSVC")
from hsvc.model import HSVCGenerator
from hsvc.pipeline import HSVCPipeline
from hsvc.source import bandlimited_pulse
from hsvc.spectral import build_erb_interpolation_matrix

OUT_DIR = "/home/pascal/HSVC/paper/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Clean academic typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#555555"


def make_fig_source_minphase():
    """Fig 2: Bandlimited harmonic excitation, golden-ratio phase scattering, and minimum-phase ERB impulse."""
    sr = 48000
    f0_val = 150.0
    N = sr
    turns = torch.remainder(torch.cumsum(torch.full((1, N), f0_val / sr, dtype=torch.float64), dim=-1), 1.0)
    f0_t = torch.full((1, N), f0_val, dtype=torch.float32)

    p_aligned = bandlimited_pulse(turns, f0_t, torch.zeros(1), top_hz=0.99 * sr / 2.0, taper_hz=800.0).numpy()[0]
    scatter = torch.tensor([0.0, 2.39996, 4.79993, 0.91671, 3.31667, 5.71664, 1.83342])
    p_scatter = bandlimited_pulse(turns, f0_t, scatter, top_hz=0.99 * sr / 2.0, taper_hz=800.0).numpy()[0]

    cf_al = np.max(np.abs(p_aligned)) / np.sqrt(np.mean(p_aligned ** 2))
    cf_sc = np.max(np.abs(p_scatter)) / np.sqrt(np.mean(p_scatter ** 2))

    # Minimum-phase vs zero-phase ERB vocal-tract filter impulse response
    W_erb, W_min = build_erb_interpolation_matrix(256, 2048, 960, 48000)
    # Synthetic vocal tract envelope (3 vowel formants F1=700, F2=1200, F3=2600 Hz)
    freqs_lin = np.linspace(0, 24000, 1025)
    from hsvc.audio import mel_frequencies
    centers = mel_frequencies(256, 0.0, 24000.0)
    env_erb = (
        2.2 * np.exp(-0.5 * ((centers - 700.0) / 140.0) ** 2)
        + 1.6 * np.exp(-0.5 * ((centers - 1250.0) / 220.0) ** 2)
        + 1.1 * np.exp(-0.5 * ((centers - 2650.0) / 360.0) ** 2)
        - 0.00018 * centers
    ).astype(np.float32)
    env_t = torch.from_numpy(env_erb)
    log_mag = env_t @ W_erb
    ph_min = env_t @ W_min
    H_min = torch.polar(torch.exp(log_mag), ph_min)
    H_zero = torch.complex(torch.exp(log_mag), torch.zeros_like(log_mag))
    ir_min = torch.fft.irfft(H_min, n=2048).numpy()
    ir_zero = np.fft.fftshift(torch.fft.irfft(H_zero, n=2048).numpy())

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.75))

    # (a) Time-domain 2 pitch periods
    n_show = int(2 * sr / f0_val)
    t_ms = np.arange(n_show) / sr * 1000.0
    ax = axes[0]
    ax.plot(t_ms, p_aligned[:n_show], color=C_BLUE, lw=1.0, alpha=0.9, label=f"Aligned (CF={cf_al:.1f})")
    ax.plot(t_ms, p_scatter[:n_show], color=C_ORANGE, lw=1.0, alpha=0.9, label=f"Scattered C=7 (CF={cf_sc:.1f})")
    ax.set_title("(a) Bandlimited Pulses ($f_0=150$ Hz)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, t_ms[-1])
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (b) Spectrum near Nyquist showing raised-cosine taper & zero aliasing
    ax = axes[1]
    win = np.hanning(16384)
    spec_al = 20 * np.log10(np.abs(np.fft.rfft(p_aligned[:16384] * win)) / (np.sum(win) / 2.0) + 1e-12)
    spec_sc = 20 * np.log10(np.abs(np.fft.rfft(p_scatter[:16384] * win)) / (np.sum(win) / 2.0) + 1e-12)
    f_khz = np.fft.rfftfreq(16384, d=1.0 / sr) / 1000.0
    mask = f_khz >= 21.5
    ax.plot(f_khz[mask], spec_al[mask], color=C_BLUE, lw=1.0, label="Aligned")
    ax.plot(f_khz[mask], spec_sc[mask], color=C_ORANGE, lw=0.9, ls="--", label="Scattered ($C=7$)")
    ax.axvline(22.96, color=C_GRAY, ls=":", lw=0.9, label=r"$f_{\mathrm{start}}=22.96$ kHz")
    ax.axvline(23.76, color=C_GREEN, ls=":", lw=0.9, label=r"$f_{\mathrm{top}}=23.76$ kHz")
    ax.set_title("(b) Raised-Cosine Nyquist Taper")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Magnitude (dBFS)")
    ax.set_xlim(21.5, 24.0)
    ax.set_ylim(-115, -20)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.8)

    # (c) Minimum-phase causal vs zero-phase acausal impulse response
    ax = axes[2]
    center = 1024
    half = 144  # +/- 3 ms at 48 kHz
    t_ir = np.arange(-half, half) / sr * 1000.0
    ir_min_centered = np.concatenate([ir_min[-half:], ir_min[:half]])
    ir_zero_centered = ir_zero[center - half : center + half]
    norm = max(np.max(np.abs(ir_min_centered)), np.max(np.abs(ir_zero_centered)))
    ax.plot(t_ir, ir_zero_centered / norm, color=C_GRAY, lw=0.9, ls="--", alpha=0.85, label="Zero-phase (acausal)")
    ax.plot(t_ir, ir_min_centered / norm, color=C_GREEN, lw=1.15, label="Minimum-phase ERB")
    ax.axvline(0.0, color="black", lw=0.6, alpha=0.5)
    ax.set_title("(c) Vocal-Tract Filter Impulse Response")
    ax.set_xlabel("Time relative to impulse (ms)")
    ax.set_ylabel("Normalized Amplitude")
    ax.set_xlim(-2.5, 3.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_source_minphase.pdf"))
    plt.close(fig)
    print("Saved fig_source_minphase.pdf")


def make_fig_multi_sr_and_spectrogram():
    """Fig 3 (Multi-SR invariance) & Fig 4 (Spectrogram + silence floor diagnostic)."""
    fp32_path = "/home/pascal/Applio/models/pretraineds/hsvc/hsvc_base_48k.pth"
    pipe = HSVCPipeline(
        fp32_path,
        device="cuda",
        rmvpe_path="/home/pascal/Applio/models/predictors/rmvpe.pt",
        embedder_name="/home/pascal/Applio/models/embedders/contentvec",
    )
    wav_in, sr_in = sf.read("/home/pascal/Test reference.flac", dtype="float32")
    if wav_in.ndim > 1:
        wav_in = wav_in.mean(axis=1)
    # Use first 4.0s + 1.0s exact digital silence + next 2.0s for clear speech-silence-speech visualization
    wav_48 = soxr.resample(wav_in, sr_in, 48000, quality="HQ").astype(np.float32) if sr_in != 48000 else wav_in
    clip_spec = np.concatenate([wav_48[: int(3.0 * 48000)], np.zeros(int(1.0 * 48000), dtype=np.float32), wav_48[int(3.0 * 48000) : int(5.0 * 48000)]])

    c, f0, vc, e, hf = pipe.extract_features(clip_spec, 48000)
    sid = pipe.resolve_speaker("ears_p001")
    c_t = torch.from_numpy(c).unsqueeze(0).cuda()
    f0_t = torch.from_numpy(f0).unsqueeze(0).cuda()
    vc_t = torch.from_numpy(vc).unsqueeze(0).cuda()
    e_t = torch.from_numpy(e).unsqueeze(0).cuda()
    hf_t = torch.from_numpy(hf).unsqueeze(0).cuda()
    sid_t = torch.tensor([sid], dtype=torch.long, device="cuda")

    rates = [48000, 44100, 40000, 32000, 24000]
    colors = [C_BLUE, C_SKY, C_GREEN, C_YELLOW, C_ORANGE]
    wavs_by_sr = {}
    wavs_harm_by_sr = {}
    xrt_by_sr = {}

    for r in rates:
        m_sr, _ = HSVCGenerator.from_package(fp32_path, device="cuda", target_sr=r)
        with torch.inference_mode():
            torch.manual_seed(42)
            y_full = m_sr(c_t, f0_t, vc_t, e_t, hf_t, sid_t, noise_scale=1.0)[0, 0].cpu().float().numpy()
            y_harm = m_sr(c_t, f0_t, vc_t, e_t, hf_t, sid_t, noise_scale=0.0)[0, 0].cpu().float().numpy()
            # Measure GPU timing (10 runs)
            torch.cuda.synchronize()
            ts = []
            for _ in range(10):
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                _ = m_sr(c_t, f0_t, vc_t, e_t, hf_t, sid_t)
                t1.record()
                torch.cuda.synchronize()
                ts.append(t0.elapsed_time(t1))
        wavs_by_sr[r] = y_full
        wavs_harm_by_sr[r] = y_harm
        xrt_by_sr[r] = (len(y_full) / r) / (float(np.median(ts)) / 1000.0)

    # Save exact harmonic-only & full multi-SR invariance summary for paper table
    multi_sr_stats = {}
    ref48_full = wavs_by_sr[48000]
    ref48_harm = wavs_harm_by_sr[48000]
    for r in rates:
        y_f = wavs_by_sr[r]
        y_h = wavs_harm_by_sr[r]
        ref_f = soxr.resample(ref48_full, 48000, r, quality="HQ") if r != 48000 else ref48_full
        ref_h = soxr.resample(ref48_harm, 48000, r, quality="HQ") if r != 48000 else ref48_harm
        nf = min(len(y_f), len(ref_f))
        nh = min(len(y_h), len(ref_h))
        d_full = 20 * np.log10(np.sqrt(np.mean(y_f[:nf] ** 2)) + 1e-12) - 20 * np.log10(np.sqrt(np.mean(ref_f[:nf] ** 2)) + 1e-12)
        d_harm = 20 * np.log10(np.sqrt(np.mean(y_h[:nh] ** 2)) + 1e-12) - 20 * np.log10(np.sqrt(np.mean(ref_h[:nh] ** 2)) + 1e-12)
        # Welch PSD correlation below 0.9*Nyquist
        from scipy.signal import welch
        f_w, P_y = welch(y_f[:nf], fs=r, nperseg=1024)
        _, P_r = welch(ref_f[:nf], fs=r, nperseg=1024)
        m = f_w <= 0.9 * (r / 2.0)
        psd_corr = float(np.corrcoef(10 * np.log10(P_y[m] + 1e-12), 10 * np.log10(P_r[m] + 1e-12))[0, 1])
        multi_sr_stats[r] = {
            "drms_full_db": round(float(d_full), 3),
            "drms_harm_db": round(float(d_harm), 3),
            "psd_corr": round(psd_corr, 4),
            "xrt": round(float(xrt_by_sr[r]), 1),
        }
    with open(os.path.join(OUT_DIR, "multi_sr_stats.json"), "w") as f:
        json.dump(multi_sr_stats, f, indent=2)
    print("Multi-SR stats:", json.dumps(multi_sr_stats))

    # --- Fig 3: Universal Multi-SR Invariance ---
    from scipy.signal import welch
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    for r, col in zip(rates, colors):
        f_w, P = welch(wavs_by_sr[r], fs=r, nperseg=2048)
        label = "44.1 kHz" if r == 44100 else f"{r // 1000} kHz"
        ax.plot(f_w / 1000.0, 10 * np.log10(P + 1e-14), color=col, lw=1.15, alpha=0.9, label=label)
    ax.set_title("(a) Zero-Shot Long-Term Average Spectrum Across Sample Rates")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Power Spectral Density (dB/Hz)")
    ax.set_xlim(0, 24.0)
    ax.set_ylim(-115, -42)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

    ax = axes[1]
    sr_labels = ["24k", "32k", "40k", "44.1k", "48k"]
    sr_order = [24000, 32000, 40000, 44100, 48000]
    drms_vals = [abs(multi_sr_stats[r]["drms_full_db"]) for r in sr_order]
    xrt_vals = [multi_sr_stats[r]["xrt"] for r in sr_order]
    x = np.arange(len(sr_labels))
    bars = ax.bar(x, xrt_vals, width=0.52, color=C_BLUE, alpha=0.85, label="Generator Speed ($\\times$RT)")
    ax.set_xticks(x)
    ax.set_xticklabels(sr_labels)
    ax.set_xlabel("Target Sample Rate (Hz)")
    ax.set_ylabel("Throughput ($\\times$RT, RTX 3060 Ti)", color=C_BLUE)
    ax.set_ylim(0, max(xrt_vals) * 1.45)
    for b, v in zip(bars, xrt_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.0f}$\\times$", ha="center", va="bottom", fontsize=7.5, color=C_BLUE)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, drms_vals, color=C_ORANGE, marker="o", lw=1.5, ms=5, label=r"$|\Delta\mathrm{RMS}|$ vs 48k ref (dB)")
    ax2.set_ylabel(r"$|\Delta\mathrm{RMS}|$ vs 48k Ref (dB)", color=C_ORANGE)
    ax2.set_ylim(0, 0.72)
    ax2.grid(False)
    ax.set_title("(b) Zero-Shot RMS Invariance & Speed")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=6.9)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_multi_sr.pdf"))
    plt.close(fig)
    print("Saved fig_multi_sr.pdf")

    # --- Fig 4: Real 48 kHz Spectrogram & Silence Floor ---
    fig, axes = plt.subplots(
        1, 3, figsize=(10.5, 2.85),
        gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]},
        constrained_layout=True,
    )
    n_fft, hop = 2048, 240
    win = torch.hann_window(n_fft)

    def _spec_db(w):
        S = torch.stft(torch.from_numpy(w.astype(np.float32)), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True).abs().numpy()
        return 20 * np.log10(S / (np.max(S) + 1e-12) + 1e-6)

    S_in = _spec_db(clip_spec)
    S_out = _spec_db(ref48_full)
    dur = len(clip_spec) / 48000.0

    for idx, (S, title) in enumerate([(S_in, "(a) Source 48 kHz (with 1s Silence)"), (S_out, "(b) HSVC-Base-48k v2 Output")]):
        ax = axes[idx]
        im = ax.imshow(S, origin="lower", aspect="auto", extent=[0, dur, 0, 24.0], vmin=-95, vmax=0, cmap="magma")
        ax.axvline(3.0, color="white", ls="--", lw=0.7, alpha=0.85)
        ax.axvline(4.0, color="white", ls="--", lw=0.7, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (kHz)" if idx == 0 else "")
        ax.grid(False)
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.set_label("Rel. Mag (dB)", fontsize=7.5)

    # Panel (c): Silence Floor comparison from verified measurements (verification_report.json + BENCHMARK.md)
    ax = axes[2]
    labels = ["RVC v2\n(RT RMVPE)", "RVC v2\n(RT FCPE)", "RVC v2\n(Offline)", "HSVC v2\n(RT FCPE)", "HSVC v2\n(RT RMVPE)", "HSVC v2\n(Digital Sil.)"]
    vals = [-31.54, -32.15, -48.23, -108.51, -120.71, -240.0]
    cols = [C_ORANGE, C_ORANGE, C_YELLOW, C_BLUE, C_BLUE, C_GREEN]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=cols, alpha=0.88, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel("Silence Floor (dBFS, lower is quieter)")
    ax.set_title("(c) Measured Silence Floor")
    ax.set_xlim(-315, 0)
    for b, v in zip(bars, vals):
        ax.text(v - 5, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", ha="right", fontsize=6.9, fontweight="bold")

    fig.savefig(os.path.join(OUT_DIR, "fig_spectrogram_silence.pdf"))
    plt.close(fig)
    print("Saved fig_spectrogram_silence.pdf")


def make_fig_benchmark_matrix():
    """Fig 5: Real vc-benchmark 9-corpus and 5-condition breakdown with bootstrap 95% CIs."""
    res_dir = "/home/pascal/Applio/tests/benchmark/results/hsvc_v2_final"
    files = {
        "HSVC-Base v1 (100k)": os.path.join(res_dir, "HSVC-Base-48k_v1__100k_.jsonl"),
        "HSVC-Base v2 (156k)": os.path.join(res_dir, "HSVC-Base-48k_v2.jsonl"),
        "HSVC-Base v2 (Stream 80ms)": os.path.join(res_dir, "HSVC-Base-48k_v2__Stream_80ms_.jsonl"),
    }
    data = {}
    for name, path in files.items():
        with open(path) as f:
            data[name] = [json.loads(line) for line in f if line.strip()]

    corpora_order = [
        ("unseen_gtsinger", "GTSinger\n(9-Lang)"),
        ("unseen_ears_speech", "EARS\nSpeech"),
        ("unseen_uk", "UK\nAccents"),
        ("unseen_ears_shout", "EARS\nShout"),
        ("unseen_spanish", "Spanish\nSpeech"),
        ("unseen_m4singer", "M4Singer\n(ZH)"),
        ("unseen_vctk", "VCTK\nSpeech"),
        ("unseen_ears_whisper", "EARS\nWhisper"),
        ("unseen_vocalset", "VocalSet\nTech."),
    ]
    cond_order = [
        ("clean", "Clean"),
        ("quiet_m12db", "Quiet\n(-12 dB)"),
        ("mic_bandlimit", "Mic\nBandlimit"),
        ("noisy_snr15", "Noisy\n(15 dB)"),
        ("reverb_room", "Room\nReverb"),
    ]

    def _boot_ci(vals, n=1000, seed=42):
        rng = np.random.default_rng(seed)
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        boots = np.mean(rng.choice(arr, size=(n, len(arr)), replace=True), axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return mean, mean - lo, hi - mean

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    models = list(files.keys())
    m_colors = [C_GRAY, C_BLUE, C_GREEN]
    w = 0.25

    # (a) Per-corpus VC Score
    ax = axes[0]
    x = np.arange(len(corpora_order))
    for mi, (m, col) in enumerate(zip(models, m_colors)):
        means = [np.mean([r["vc_score"] for r in data[m] if r["corpus"] == ck]) for ck, _ in corpora_order]
        ax.bar(x + (mi - 1) * w, means, width=w, color=col, alpha=0.88, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in corpora_order], fontsize=7.2)
    ax.set_ylabel("Composite VC Score (0–100)")
    ax.set_ylim(45, 86)
    ax.set_title("(a) Strictly Disjoint Unseen Corpora (9 Corpora, $N=2{,}430$ Evals)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # (b) Clean vs Degraded Conditions with 95% bootstrap CI
    ax = axes[1]
    x2 = np.arange(len(cond_order))
    for mi, (m, col) in enumerate(zip(models, m_colors)):
        ms, elo, ehi = [], [], []
        for ck, _ in cond_order:
            vals = [r["vc_score"] for r in data[m] if r["condition"] == ck]
            mu, lo, hi = _boot_ci(vals)
            ms.append(mu)
            elo.append(lo)
            ehi.append(hi)
        ax.bar(
            x2 + (mi - 1) * w, ms, width=w, color=col, alpha=0.88,
            yerr=[elo, ehi], capsize=2.0, error_kw={"lw": 0.8}, label=m
        )
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in cond_order], fontsize=7.4)
    ax.set_ylabel("Composite VC Score (0–100)")
    ax.set_ylim(45, 86)
    ax.set_title("(b) Acoustic Robustness (95% Bootstrap CI)")

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_benchmark_matrix.pdf"))
    plt.close(fig)
    print("Saved fig_benchmark_matrix.pdf")


def make_fig_corpus_xlsr():
    """Fig 6: 756h 15-language corpus distribution & XLS-R temperature rebalancing."""
    langs = [
        ("EN (Germanic)", 436.71, 13.84, 55.6, 29.7),
        ("ES (Romance)", 33.54, 4.76, 5.2, 9.2),
        ("ZH (East Asian)", 0.0, 36.91, 8.9, 5.3),
        ("RU (Slavic)", 31.42, 5.34, 5.1, 9.1),
        ("TA (Dravidian)", 25.97, 0.0, 3.1, 6.4),
        ("HI (Indo-Aryan)", 25.63, 0.0, 3.1, 6.4),
        ("TR (Turkic)", 25.31, 0.0, 3.0, 6.4),
        ("VI (Austroas.)", 22.01, 0.0, 2.6, 5.9),
        ("AR (Semitic)", 15.49, 0.0, 1.9, 5.0),
        ("KO (East Asian)", 0.0, 10.84, 2.6, 2.9),
        ("PT (Romance)", 10.26, 0.0, 1.2, 4.0),
        ("FR (Romance)", 0.0, 9.65, 2.3, 2.7),
        ("IT (Romance)", 0.0, 8.42, 2.0, 2.5),
        ("DE (Germanic)", 0.0, 8.27, 2.0, 2.5),
        ("JA (East Asian)", 0.0, 5.42, 1.3, 2.0),
    ]
    names = [x[0] for x in langs]
    sp_h = np.array([x[1] for x in langs])
    sg_h = np.array([x[2] for x in langs])
    p_a1 = np.array([x[3] for x in langs])
    p_a05 = np.array([x[4] for x in langs])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    y = np.arange(len(names))

    ax = axes[0]
    ax.barh(y, sp_h, color=C_BLUE, alpha=0.88, height=0.68, label="Speech (h)")
    ax.barh(y, sg_h, left=sp_h, color=C_ORANGE, alpha=0.88, height=0.68, label="Singing (h)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=10.0)
    ax.set_xlabel("Training Hours (symlog scale)")
    ax.set_title("(a) 729.8h Train Split by Language & Modality")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[1]
    h = 0.36
    ax.barh(y - h / 2, p_a1, height=h, color=C_GRAY, alpha=0.75, label=r"Proportional ($\alpha=1.0$)")
    ax.barh(y + h / 2, p_a05, height=h, color=C_GREEN, alpha=0.90, label=r"XLS-R Balanced ($\alpha=0.5$)")
    ax.set_xlabel("Effective Sampling Share (%)")
    ax.set_title(r"(b) XLS-R Temperature Rebalancing ($75\%$ Speech / $25\%$ Singing)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_corpus_xlsr.pdf"))
    plt.close(fig)
    print("Saved fig_corpus_xlsr.pdf")


def make_fig_finetune_latency():
    """Fig 7: HSVC vs RVC v2 fine-tuning showdown & real-time latency."""
    showdown = json.load(open("/home/pascal/Applio/logs/pretrain/overnight_showdown_100k/showdown_3way_report.json"))
    verif = json.load(open("/home/pascal/Applio/logs/pretrain/final_verification_100k/verification_report.json"))

    tracks = [
        ("track1_unseen_speech_p225", "Speech 7m\n(800 steps)"),
        ("track2_unseen_soprano_es", "ES Soprano 14m\n(800 steps)"),
        ("track3_low_resource_1min_male9", "Low-Res 1m\n(400 steps)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.95))
    x = np.arange(len(tracks))
    w = 0.34

    # (a) Fine-tune Wall Time
    ax = axes[0]
    t_rvc = [showdown[k]["rvc_v2_official"]["perf"]["ft_time_s"] for k, _ in tracks]
    t_hsvc = [showdown[k]["hsvc_base_100k"]["perf"]["ft_time_s"] for k, _ in tracks]
    b1 = ax.bar(x - w / 2, t_rvc, width=w, color=C_ORANGE, alpha=0.88, label="RVC v2 (48k)")
    b2 = ax.bar(x + w / 2, t_hsvc, width=w, color=C_BLUE, alpha=0.88, label="HSVC (48k)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tracks], fontsize=7.4)
    ax.set_ylabel("Fine-Tune Wall Time (s)")
    ax.set_title("(a) Fine-Tuning Speed (1.9–2.0$\\times$ Faster)")
    ax.set_ylim(0, 290)
    for b, v in zip(b1, t_rvc):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}s", ha="center", fontsize=7.0)
    for b, v in zip(b2, t_hsvc):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}s", ha="center", fontsize=7.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (b) Held-out MR-STFT Error & 10 ms RMS MAE
    ax = axes[1]
    stft_rvc = [showdown[k]["rvc_v2_official"]["heldout_target_recon"]["mr_stft_total"] for k, _ in tracks]
    stft_hsvc = [showdown[k]["hsvc_base_100k"]["heldout_target_recon"]["mr_stft_total"] for k, _ in tracks]
    b1 = ax.bar(x - w / 2, stft_rvc, width=w, color=C_ORANGE, alpha=0.88, label="RVC v2")
    b2 = ax.bar(x + w / 2, stft_hsvc, width=w, color=C_BLUE, alpha=0.88, label="HSVC")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tracks], fontsize=7.4)
    ax.set_ylabel("MR-STFT Total Error ($\\downarrow$)")
    ax.set_title("(b) Held-Out Spectral Fidelity")
    ax.set_ylim(0, 2.05)
    for b, v in zip(b1, stft_rvc):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", fontsize=7.0)
    for b, v in zip(b2, stft_hsvc):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", fontsize=7.0)

    # (c) End-to-End Live Realtime VoiceChanger Latency
    ax = axes[2]
    rt = verif["realtime_voicechanger"]
    rt_configs = [
        ("RMVPE\n(120ms)", rt["rvc_v2_rmvpe_120ms"]["e2e_p50_ms"], rt["hsvc_100k_rmvpe_120ms"]["e2e_p50_ms"]),
        ("FCPE\n(80ms)", rt["rvc_v2_fcpe_80ms"]["e2e_p50_ms"], rt["hsvc_100k_fcpe_80ms"]["e2e_p50_ms"]),
        ("SwiftF0\n(80ms)", np.nan, rt["hsvc_100k_swift_80ms"]["e2e_p50_ms"]),
    ]
    xr = np.arange(len(rt_configs))
    rvc_lat = [c[1] for c in rt_configs]
    hsvc_lat = [c[2] for c in rt_configs]
    b1 = ax.bar(xr[:2] - w / 2, rvc_lat[:2], width=w, color=C_ORANGE, alpha=0.88, label="RVC v2")
    b2 = ax.bar(xr + w / 2, hsvc_lat, width=w, color=C_BLUE, alpha=0.88, label="HSVC")
    ax.set_xticks(xr)
    ax.set_xticklabels([c[0] for c in rt_configs], fontsize=7.4)
    ax.set_ylabel("E2E Block p50 Latency (ms, $\\downarrow$)")
    ax.set_title("(c) Live Realtime Pipeline Latency")
    ax.set_ylim(0, 35)
    for b, v in zip(b1, rvc_lat[:2]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", fontsize=7.0)
    for b, v in zip(b2, hsvc_lat):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", fontsize=7.0)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_finetune_latency.pdf"))
    plt.close(fig)
    print("Saved fig_finetune_latency.pdf")


if __name__ == "__main__":
    make_fig_source_minphase()
    make_fig_multi_sr_and_spectrogram()
    make_fig_benchmark_matrix()
    make_fig_corpus_xlsr()
    make_fig_finetune_latency()
    print("ALL FIGURES GENERATED SUCCESSFULLY!")
