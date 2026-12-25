"""Generate publication-grade HSVC-v4 excitation, FIR kernel, decomposition, and multi-rate figures.

Produces:
  1. figures/fig_v4_excitation_decomp.pdf (Fig. 2)
  2. figures/fig_v4_multi_sr.pdf          (Fig. 4)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from scipy.signal import welch

PAPER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER_DIR.parent))
sys.path.insert(0, str(PAPER_DIR))

from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.vc.pipeline import HSVCPipeline
from hsvc.vocoder.linear_fir import SCATTER_DRIFT_HZ, _multiclass_harmonic_pulse
from plot_style import (
    BG_BLUE,
    BG_CORAL,
    BG_SLATE,
    BG_TEAL,
    C_CARD_BG,
    C_CARD_EDGE,
    C_CORAL,
    C_GOLD,
    C_GRID,
    C_INK,
    C_NAVY,
    C_PURPLE,
    C_SKY,
    C_SLATE,
    C_SLATE_LT,
    C_SPINE,
    C_TEAL,
    C_TEAL_DK,
    C_ZEBRA,
    add_panel_cards,
    apply_paper_style,
    panel_header,
    pill,
    style_axes_clean,
)

FIG_DIR = PAPER_DIR / "figures"
DATA_DIR = PAPER_DIR / "data"
DEFAULT_CKPT_PATH = os.environ.get("HSVC_V4_CKPT", "")
DEFAULT_MANIFEST_PATH = os.environ.get("HSVC_MANIFEST", "")

apply_paper_style()


def crest_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10((np.max(np.abs(x)) + 1e-12) / (np.sqrt(np.mean(x ** 2)) + 1e-12)))


def plot_fig_v4_multi_sr(multi_sr_data: dict) -> None:
    """Fig. 4: Native HSVC-v4 Multi-SR across 32, 40, 44.1, 48 kHz."""
    target_srs = [32000, 40000, 44100, 48000]
    sr_khz = [s / 1000.0 for s in target_srs]
    sr_labels = ["32", "40", "44.1", "48"]

    clip_styles = [
        ("unseen_vctk", "VCTK (speech)", C_NAVY, "-", "o"),
        ("unseen_ears", "EARS (speech)", C_TEAL, "-", "s"),
        ("unseen_spanish", "Spanish (speech)", C_SLATE, "-", "D"),
        ("unseen_gtsinger", "GTSinger (sing)", C_CORAL, "--", "^"),
        ("unseen_m4singer", "M4Singer (sing)", C_PURPLE, "--", "v"),
        ("unseen_vocalset", "VocalSet (sing)", C_SKY, "--", "P"),
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(9.0, 3.05),
        gridspec_kw={"wspace": 0.44},
    )

    for ax in axes:
        style_axes_clean(ax, grid_axis="y")

    # Subtle tolerance band on Panel (a)
    axes[0].axhspan(-0.033, 0.033, color=C_TEAL, alpha=0.07, zorder=0)
    axes[0].axhline(0.0, color=C_SLATE_LT, lw=0.85, linestyle=":", zorder=1)
    axes[1].axhline(1.0, color=C_SLATE_LT, lw=0.85, linestyle=":", zorder=1)

    spd_32, spd_48 = [], []
    for key, label, col, ls, mk in clip_styles:
        if key not in multi_sr_data:
            continue
        clip_res = multi_sr_data[key]
        drms_v = [clip_res[str(s)]["delta_rms_db"] for s in target_srs]
        corr_v = [clip_res[str(s)]["psd_corr"] for s in target_srs]
        spd_v = [clip_res[str(s)]["speed_xrt"] for s in target_srs]
        spd_32.append(spd_v[0])
        spd_48.append(spd_v[-1])

        kw = dict(
            marker=mk, markersize=4.6, markeredgecolor="white", markeredgewidth=0.5,
            linewidth=1.35, color=col, linestyle=ls, label=label, zorder=3,
        )
        axes[0].plot(sr_khz, drms_v, **kw)
        axes[1].plot(sr_khz, corr_v, **kw)
        axes[2].plot(sr_khz, spd_v, **kw)

    # Panel (a)
    panel_header(axes[0], "a", "Output Level Drift", accent=C_TEAL)
    axes[0].set_xlabel("Target Output Rate (kHz)")
    axes[0].set_ylabel(r"$\Delta$RMS vs. 48 kHz (dB)")
    axes[0].set_xticks(sr_khz, sr_labels)
    axes[0].set_xlim(30.8, 49.2)
    axes[0].set_ylim(-0.038, 0.038)
    axes[0].set_yticks([-0.03, -0.02, -0.01, 0.00, 0.01, 0.02, 0.03])
    pill(axes[0], 40.4, -0.031, "Within ±0.033 dB", color=C_TEAL_DK, bg=BG_TEAL, fontsize=6.6)

    # Panel (b)
    panel_header(axes[1], "b", "Sub-Nyquist Log-PSD", accent=C_NAVY)
    axes[1].set_xlabel("Target Output Rate (kHz)")
    axes[1].set_ylabel("Welch Log-PSD Pearson $r$")
    axes[1].set_xticks(sr_khz, sr_labels)
    axes[1].set_xlim(30.8, 49.2)
    axes[1].set_ylim(0.9765, 1.0022)
    axes[1].set_yticks([0.980, 0.985, 0.990, 0.995, 1.000])
    pill(axes[1], 42.6, 0.9802, "$r = 0.979$–$0.998$", color=C_NAVY, bg=BG_BLUE, fontsize=6.6)

    # Panel (c)
    mean_32 = float(np.mean(spd_32))
    mean_48 = float(np.mean(spd_48))
    pct_gain = (mean_32 / mean_48 - 1.0) * 100.0
    panel_header(axes[2], "c", "Native Generator Speed", accent=C_CORAL)
    axes[2].set_xlabel("Target Output Rate (kHz)")
    axes[2].set_ylabel(r"Throughput ($\times$RT, $\uparrow$)")
    axes[2].set_xticks(sr_khz, sr_labels)
    axes[2].set_xlim(30.8, 49.2)
    axes[2].set_ylim(77, 113)
    axes[2].set_yticks([80, 90, 100, 110])
    axes[2].annotate(
        f"+{pct_gain:.0f}% faster at 32 kHz\n({mean_48:.0f}× → {mean_32:.0f}× RT)",
        xy=(32.9, 106.2), xytext=(42.5, 104.2),
        fontsize=6.5, color=C_TEAL_DK, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=BG_TEAL, edgecolor=C_TEAL, lw=0.68, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=C_TEAL, lw=1.05, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    add_panel_cards(fig, [[axes[0]], [axes[1]], [axes[2]]], accents=[C_TEAL, C_NAVY, C_CORAL])

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.50, 1.125),
        ncol=6, frameon=True, fancybox=True, facecolor=C_CARD_BG, edgecolor=C_CARD_EDGE,
        framealpha=1.0, fontsize=7.0, columnspacing=0.95, handlelength=1.6, borderpad=0.45,
    )
    leg.get_frame().set_linewidth(0.85)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_v4_multi_sr.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_excitation_and_decomp(
    model: HSVCGenerator,
    pipe: HSVCPipeline,
    selected: list,
    device: str,
) -> tuple[dict, dict]:
    """Fig. 2: HSVC-v4 excitation classes, learned 1,104-tap FIR kernel, and real-speech decomp."""
    voc = model.fir_vocoder
    sr = 48000
    n_exc = int(sr * 0.20)
    f0_sr = torch.full((1, n_exc), 150.0, device=device)
    turns = torch.remainder(torch.cumsum(f0_sr.double() / sr, dim=-1), 1.0)
    start_hz = sr / 2.0 - 2000.0
    taper_hz = 1000.0

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    ph_1 = torch.zeros(1, device=device)
    ph_7 = torch.tensor([(2.0 * math.pi * c / (phi ** 2)) % (2.0 * math.pi) for c in range(7)], device=device)
    ph_32 = voc.scatter_phases.to(device)

    torch.manual_seed(42)
    knots = max(2, int(math.ceil(n_exc * SCATTER_DRIFT_HZ / sr)) + 2)
    drift = torch.randn(1, 32, knots, device=device)
    drift = F.interpolate(drift, size=n_exc, mode="linear", align_corners=True)
    ph_32_drift = ph_32.view(1, -1, 1) + 1.0 * drift

    with torch.no_grad():
        p1 = _multiclass_harmonic_pulse(turns, f0_sr, ph_1, start_hz, taper_hz)[0].cpu().numpy()
        p7 = _multiclass_harmonic_pulse(turns, f0_sr, ph_7, start_hz, taper_hz)[0].cpu().numpy()
        p32 = _multiclass_harmonic_pulse(turns, f0_sr, ph_32, start_hz, taper_hz)[0].cpu().numpy()
        p32d = _multiclass_harmonic_pulse(turns, f0_sr, ph_32_drift, start_hz, taper_hz)[0].cpu().numpy()

    cf = {
        "aligned_c1_db": round(crest_db(p1), 2),
        "golden_c7_db": round(crest_db(p7), 2),
        "static_c32_db": round(crest_db(p32), 2),
        "drifting_c32_db": round(crest_db(p32d), 2),
    }
    print("Crest factors (150 Hz, 48 kHz, 1 kHz taper):", cf)

    sid_t = torch.tensor([pipe.resolve_speaker("exp_ex01")], device=device)
    decomp_key, decomp_lbl, _, _, decomp_path = selected[1] if len(selected) > 1 else selected[0]
    wav_in, sr_in = sf.read(decomp_path, dtype="float32")
    if wav_in.ndim > 1:
        wav_in = wav_in.mean(axis=1)
    wav_in = wav_in[: int(sr_in * 2.5)]
    content, f0_np, vuv_np, e_np, hf_np, ap_np, tn_np = pipe.extract_features(wav_in, sr_in, return_v4=True)
    # Free feature extractor VRAM before running generator decomposition on GPU
    if device == "cuda":
        del pipe
        torch.cuda.empty_cache()

    t_d = len(f0_np)
    samples_d = t_d * 480
    c_t = torch.from_numpy(content).unsqueeze(0).to(device)
    f0_t = torch.from_numpy(f0_np).unsqueeze(0).to(device)
    vuv_t = torch.from_numpy(vuv_np).unsqueeze(0).to(device)
    e_t = torch.from_numpy(e_np).unsqueeze(0).to(device)
    hf_t = torch.from_numpy(hf_np).unsqueeze(0).to(device)
    ap_t = torch.from_numpy(ap_np).unsqueeze(0).to(device)
    tn_t = torch.from_numpy(tn_np).unsqueeze(0).to(device)

    with torch.inference_mode():
        z_c = model.encode_content(c_t)
        prosody, g_sil = model.build_prosody_features(f0_t, vuv_t, e_t, hf_t)
        proj_in = model.content_up(z_c) + model.prosody_proj(prosody) + model.v4_prosody_proj(torch.stack([ap_t, tn_t], dim=-1))
        base_feat = model.in_norm(proj_in)
        spk, local_timbre = model.timbre_bank(base_feat, sid_t)
        h = (base_feat + local_timbre).transpose(1, 2)
        for blk in model.enc_blocks:
            h = blk(h, spk)

        hop, margin = voc.control_hop, voc.margin
        steps = samples_d // hop + 2 * margin + 1
        voiced_100 = (f0_t > 1.0).float()
        log_f0_100 = ((torch.log2(f0_t.clamp_min(50.0)) - math.log2(200.0)) / 2.0) * voiced_100
        e_norm_100 = ((e_t + 80.0) / 80.0).clamp(0.0, 1.0)
        cond = torch.stack([log_f0_100, voiced_100, vuv_t.clamp(0.0, 1.0), e_norm_100, ap_t, tn_t], dim=1)
        x_ctrl = voc._to_steps(voc.project(torch.cat([h, cond], dim=1)), steps, mode="cubic")
        for blk in voc.control_blocks:
            x_ctrl = blk(x_ctrl, spk)
        controls = voc.head(voc.control_norm(x_ctrl.transpose(1, 2))).transpose(1, 2).float()
        pulses, noises, _, _ = voc._generate_excitations(f0_t, vuv_t, g_sil, samples_d)

        tract, scatter, turn, noise_raw, mod_raw = controls.split(voc.splits, dim=1)
        ratio, n_hop = voc.noise_ratio, voc.noise_hop
        e_steps = voc._to_steps(e_t.unsqueeze(1), steps, mode="linear")
        v_steps = voc._to_steps(voiced_100.unsqueeze(1), steps, mode="linear")
        e_offset = ((e_steps + 20.0) / 20.0 * math.log(10.0)).clamp(-5.5, 1.5)
        log_pulse = (tract + e_offset - 6.0 * (1.0 - v_steps)).clamp(-14.0, 4.5)
        e_noise_steps = voc._to_steps(e_t.unsqueeze(1), steps * ratio, mode="linear", hop=n_hop)
        e_noise_offset = ((e_noise_steps + 20.0) / 20.0 * math.log(10.0)).clamp(-5.5, 1.5)
        log_noise = (voc._noise_steps(noise_raw) + e_noise_offset).clamp(-14.0, 4.5)

        blocks = slice(margin - 1, steps - margin + 1)
        pulse_kernels = voc._pulse_kernels(log_pulse[..., blocks], scatter[..., blocks], turn[..., blocks])
        modulation = voc._noise_steps(mod_raw).reshape(1, 2 * voc.noise_harmonics, voc.noise_bands, steps * ratio)
        n_blocks = slice(margin * ratio - 1, margin * ratio + samples_d // n_hop + 2)
        f0_nb = voc._to_steps(f0_t.unsqueeze(1), steps * ratio, mode="linear", hop=n_hop)[:, 0, n_blocks]
        v_mask_100 = (f0_t > 50.0).float() * ((vuv_t - 0.15) / 0.25).clamp(0.0, 1.0)
        v_nb = voc._to_steps(v_mask_100.unsqueeze(1), steps * ratio, mode="linear", hop=n_hop)[:, 0, n_blocks]
        noise_kernels = voc._noise_kernels(log_noise[..., n_blocks], modulation[..., n_blocks], f0_nb, v_nb)

        wav_harm = voc._overlap_add(voc._apply_fir(pulses, pulse_kernels, voc.pulse_pre, hop), voc.window, hop, samples_d)
        wav_noise = voc._overlap_add(voc._apply_fir(noises, noise_kernels, voc.noise_taps // 2, n_hop), voc.noise_window, n_hop, samples_d)
        wav_noise = voc._highpass_noise_mono(wav_noise, f0_t, vuv_t)
        audio_core = wav_harm + wav_noise

        log_noise_ctrl = log_noise.reshape(1, voc.noise_bands, steps, ratio).mean(dim=-1)
        env_res = torch.logaddexp(
            torch.einsum("brs,rf->bfs", log_pulse, voc.band_to_res),
            torch.einsum("brs,rf->bfs", log_noise_ctrl, voc.noise_to_res),
        )
        e_ceil = ((e_steps + 16.0) / 20.0 * math.log(10.0)).clamp(-8.0, 1.0)
        log_bound = (env_res + math.log(voc.residual_ceiling)).minimum(e_ceil)
        f0_ctrl = voc._to_steps(f0_t.unsqueeze(1), steps, mode="linear")
        res_hz = voc.res_centers.float().view(1, -1, 1)
        sub_mask = ((0.82 - res_hz / f0_ctrl.clamp_min(100.0)) / 0.18).clamp(0.0, 1.0)
        unv_low = ((160.0 - res_hz) / 60.0).clamp(0.0, 1.0)
        log_bound = (log_bound - 9.0 * v_steps * sub_mask - 6.0 * (1.0 - v_steps) * unv_low).clamp(-14.0, 2.0)
        carriers = voc._carriers(steps)
        analysis = torch.cat((voc._analyze_gabor(noises[:, 0]) / voc.atom_norm, voc._analyze_band_envelopes(audio_core, log_bound, carriers)), dim=1)
        y_res = voc.res_project(x_ctrl) + voc.res_input(analysis.to(x_ctrl.dtype))
        for rblk in voc.res_blocks:
            y_res = rblk(y_res, spk)
        res_raw = voc.res_head(voc.res_norm(y_res.transpose(1, 2))).transpose(1, 2).float()
        wav_res = voc._synthesize_residual(res_raw, log_bound, carriers, samples_d)

        g_zero = ((e_t - (-82.0)) / 6.0).clamp(0.0, 1.0)
        sil_sr = F.interpolate((g_sil.float() * g_zero).unsqueeze(1), size=samples_d, mode="linear", align_corners=False)[0, 0]
        wh_np = (wav_harm[0] * sil_sr).cpu().numpy()
        wn_np = (wav_noise[0] * sil_sr).cpu().numpy()
        wr_np = (wav_res[0] * sil_sr).cpu().numpy()
        wt_np = wh_np + wn_np + wr_np

        best_blk = int(log_pulse[0, :, blocks].mean(dim=0).argmax().item())
        k_mp = pulse_kernels[0, best_blk, 0].cpu().numpy()
        mag_b = torch.exp(torch.einsum("r,rf->f", log_pulse[0, :, blocks][:, best_blk], voc.band_bins))
        ang_b = 0.5 * math.pi * torch.einsum("r,rf->f", torch.sigmoid(scatter[0, :, blocks][:, best_blk]), voc.band_bins)
        ir_zp = torch.fft.irfft(mag_b * torch.cos(ang_b), n=voc.pulse_fft)
        k_zp = (torch.cat((ir_zp[-voc.pulse_pre:], ir_zp[:voc.pulse_taps - voc.pulse_pre])) * voc.pulse_fade).cpu().numpy()

    real_res_ratio = float(np.sqrt(np.mean(wr_np ** 2)) / (np.sqrt(np.mean((wh_np + wn_np) ** 2)) + 1e-12))
    real_noise_ratio = float(np.sqrt(np.mean(wn_np ** 2)) / (np.sqrt(np.mean(wh_np ** 2)) + 1e-12))
    noise_db = 20.0 * np.log10(real_noise_ratio + 1e-9)
    res_db = 20.0 * np.log10(real_res_ratio + 1e-9)
    print(f"Real speech ({decomp_key}) decomp: noise/harm={noise_db:.1f} dB, gabor/core={res_db:.1f} dB")

    # Compute causal post-ring (t >= 0) energy concentration for Panel (b)
    post_energy_pct = float(np.sum(k_mp[voc.pulse_pre:] ** 2) / (np.sum(k_mp ** 2) + 1e-12) * 100.0)
    print(f"Learned FIR post-ring energy (t >= 0): {post_energy_pct:.1f}%")

    # ==================================================================
    # PLOT FIGURE 2: 3 Modern Card-Framed Panels
    # ==================================================================
    fig = plt.figure(figsize=(9.0, 3.30))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.05, 1.15], wspace=0.38)

    # ------------------------------------------------------------------
    # Panel (a): 4-Row Stacked Excitation Sub-tracks (Zero Legend Box!)
    # ------------------------------------------------------------------
    gs_a = gs[0].subgridspec(4, 1, hspace=0.14)
    n_show = int(sr * 0.014)
    t_ms = np.arange(n_show) / sr * 1000.0
    p1_norm = np.max(np.abs(p1[:n_show])) + 1e-9

    exc_rows = [
        (p1[:n_show] / p1_norm, "Aligned ($C{=}1$)", f"CF {cf['aligned_c1_db']:.1f} dB", C_SLATE, BG_SLATE, (-0.28, 1.52)),
        (p7[:n_show] / p1_norm, "v1–v3 Golden ($C{=}7$)", f"CF {cf['golden_c7_db']:.1f} dB", C_NAVY, BG_BLUE, (-0.48, 1.18)),
        (p32[:n_show] / p1_norm, "v4 Static ($C{=}32$)", f"CF {cf['static_c32_db']:.1f} dB (−11.6)", C_TEAL, BG_TEAL, (-0.38, 0.72)),
        (p32d[:n_show] / p1_norm, "v4 8 Hz Drift ($C{=}32$)", f"CF {cf['drifting_c32_db']:.1f} dB", C_CORAL, BG_CORAL, (-0.38, 0.72)),
    ]

    ax_a_list = []
    ax_a_first = None
    for idx, (sig, name, badge, col, bg, ylim) in enumerate(exc_rows):
        ax_i = fig.add_subplot(gs_a[idx], sharex=ax_a_first)
        ax_a_list.append(ax_i)
        if idx == 0:
            ax_a_first = ax_i
        style_axes_clean(ax_i, grid_axis="x")
        ax_i.spines["left"].set_visible(False)
        ax_i.set_yticks([])
        ax_i.axhline(0.0, color=C_SLATE_LT, lw=0.55, zorder=1)
        ax_i.fill_between(t_ms, 0.0, sig, color=col, alpha=0.16, zorder=2)
        ax_i.plot(t_ms, sig, color=col, lw=0.95, zorder=3)
        ax_i.set_xlim(0, 14.0)
        ax_i.set_ylim(*ylim)

        ax_i.text(
            0.015, 0.92, name, transform=ax_i.transAxes,
            ha="left", va="top", fontsize=6.5, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.10", facecolor=C_CARD_BG, edgecolor="none", alpha=0.88),
            zorder=5,
        )
        pill(
            ax_i, 0.985, 0.88, badge, color=col, bg=bg,
            ha="right", va="top", fontsize=6.0, transform=ax_i.transAxes,
        )
        if idx == 0:
            panel_header(ax_i, "a", "150 Hz Excitation Classes", accent=C_NAVY, y=1.243)
        if idx < 3:
            ax_i.spines["bottom"].set_visible(False)
            ax_i.tick_params(bottom=False, labelbottom=False)
        else:
            ax_i.set_xlabel("Time (ms)")
            ax_i.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])

    # ------------------------------------------------------------------
    # Panel (b): Learned 1,104-Tap Near-Min-Phase Harmonic FIR Kernel
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    style_axes_clean(ax_b, grid_axis="both")
    t_ir = (np.arange(len(k_mp)) - voc.pulse_pre) / sr * 1000.0
    norm_ir = max(np.max(np.abs(k_mp)), np.max(np.abs(k_zp)), 1e-8)
    y_mp = k_mp / norm_ir
    y_zp = k_zp / norm_ir

    ax_b.axvspan(-voc.pulse_pre / sr * 1000.0, 0.0, color=C_CORAL, alpha=0.075, zorder=0)
    ax_b.axvline(0.0, color=C_CORAL, lw=0.85, linestyle=":", zorder=2)
    ax_b.axhline(0.0, color=C_SLATE_LT, lw=0.55, zorder=1)
    ax_b.plot(t_ir, y_zp, color=C_SLATE, lw=0.9, alpha=0.72, linestyle="--",
              label="Zero-phase IR", zorder=3)
    ax_b.fill_between(t_ir, 0.0, y_mp, where=(t_ir >= 0), color=C_TEAL, alpha=0.16, zorder=3)
    ax_b.plot(t_ir, y_mp, color=C_TEAL, lw=1.15, label="v4 1,104-tap FIR", zorder=4)

    ax_b.text(
        -2.95, 0.72, "276-tap\npre-ring\n(5.75 ms)",
        ha="center", va="center", fontsize=6.4, color=C_CORAL, fontweight="bold",
        zorder=6,
    )
    pill(
        ax_b, 6.8, 0.44, f"{post_energy_pct:.1f}% energy\nat $t \\geq 0$",
        color=C_TEAL_DK, bg=BG_TEAL, fontsize=6.4,
    )

    ax_b.set_xlim(-5.75, 11.5)
    ax_b.set_ylim(-0.24, 1.08)
    ax_b.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10])
    ax_b.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Impulse Lag (ms)")
    ax_b.set_ylabel("Normalized Amplitude")
    panel_header(ax_b, "b", "Learned 1,104-Tap FIR", accent=C_TEAL, y=1.055)
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.9, handlelength=1.45,
                bbox_to_anchor=(1.01, 1.00), labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel (c): 3-Row Real-Speech Decomposition (Zero Legend Box!)
    # ------------------------------------------------------------------
    gs_c = gs[2].subgridspec(3, 1, hspace=0.18)
    e_frames = np.sqrt(np.mean(wt_np[: (len(wt_np) // 480) * 480].reshape(-1, 480) ** 2, axis=1))
    peak_f = int(np.argmax(e_frames))
    s0 = max(0, (peak_f - 10) * 480)
    s1 = min(len(wt_np), s0 + int(0.30 * sr))
    t_dec = np.arange(s1 - s0) / sr * 1000.0
    scale_w = max(np.max(np.abs(wt_np[s0:s1])), 1e-6)

    wh_seg = wh_np[s0:s1] / scale_w
    wn_seg = wn_np[s0:s1] / scale_w
    wr_seg = 3.0 * wr_np[s0:s1] / scale_w

    decomp_rows = [
        (wh_seg, "Harmonic FIR", "800 Hz core", C_NAVY, BG_BLUE, (-1.05, 1.48)),
        (wn_seg, "Glottal Noise FIR", f"{noise_db:.1f} dB vs. harm", C_TEAL, BG_TEAL, (-0.52, 0.78)),
        (wr_seg, "Gabor Residual (3×)", f"{res_db:.1f} dB vs. core", C_CORAL, BG_CORAL, (-0.28, 0.44)),
    ]

    ax_c_list = []
    ax_c_first = None
    for idx, (sig, name, badge, col, bg, ylim) in enumerate(decomp_rows):
        ax_i = fig.add_subplot(gs_c[idx], sharex=ax_c_first)
        ax_c_list.append(ax_i)
        if idx == 0:
            ax_c_first = ax_i
        style_axes_clean(ax_i, grid_axis="x")
        ax_i.spines["left"].set_visible(False)
        ax_i.set_yticks([])
        ax_i.axhline(0.0, color=C_SLATE_LT, lw=0.55, zorder=1)
        ax_i.fill_between(t_dec, 0.0, sig, color=col, alpha=0.14, zorder=2)
        ax_i.plot(t_dec, sig, color=col, lw=0.72, zorder=3)
        ax_i.set_xlim(0, t_dec[-1])
        ax_i.set_ylim(*ylim)

        ax_i.text(
            0.015, 0.93, name, transform=ax_i.transAxes,
            ha="left", va="top", fontsize=6.5, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.10", facecolor=C_CARD_BG, edgecolor="none", alpha=0.88),
            zorder=5,
        )
        pill(
            ax_i, 0.985, 0.90, badge, color=col, bg=bg,
            ha="right", va="top", fontsize=6.0, transform=ax_i.transAxes,
        )
        if idx == 0:
            panel_header(ax_i, "c", "Waveform Decomposition", accent=C_CORAL, y=1.185)
        if idx < 2:
            ax_i.spines["bottom"].set_visible(False)
            ax_i.tick_params(bottom=False, labelbottom=False)
        else:
            ax_i.set_xlabel("Time (ms) — Real EARS speech")
            ax_i.set_xticks([0, 50, 100, 150, 200, 250, 300])

    add_panel_cards(fig, [ax_a_list, [ax_b], ax_c_list], accents=[C_NAVY, C_TEAL, C_CORAL])

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_v4_excitation_decomp.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    decomp_stats = {
        "subset": decomp_key,
        "noise_to_harm_rms": round(real_noise_ratio, 4),
        "gabor_to_core_rms": round(real_res_ratio, 4),
    }
    return cf, decomp_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebench-sr", action="store_true",
                        help="Re-run GPU multi-SR benchmark instead of using saved v4_figures_data.json")
    parser.add_argument("--multi-sr-only", action="store_true",
                        help="Only regenerate fig_v4_multi_sr.pdf from saved v4_figures_data.json")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT_PATH,
                        help="Path to HSVC-v4 FIR checkpoint (or set HSVC_V4_CKPT)")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH,
                        help="Path to pretraining manifest JSON (or set HSVC_MANIFEST)")
    args = parser.parse_args()

    cache_path = DATA_DIR / "v4_figures_data.json"
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    if args.multi_sr_only or not args.ckpt or not args.manifest:
        plot_fig_v4_multi_sr(cached["v4_multi_sr_6clips"])
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt.get("weight", ckpt))
    mcfg = HSVCConfig(**ckpt["config"])
    model = HSVCGenerator(mcfg).to(device).eval()
    model.load_state_dict(sd, strict=True)

    with open(args.manifest) as f:
        man = json.load(f)
    wanted = [
        ("unseen_vctk", "VCTK (speech)", C_NAVY, "-"),
        ("unseen_ears", "EARS (speech)", C_TEAL, "-"),
        ("unseen_spanish", "Spanish (speech)", C_SLATE, "-"),
        ("unseen_gtsinger", "GTSinger (sing)", C_CORAL, "--"),
        ("unseen_m4singer", "M4Singer (sing)", C_PURPLE, "--"),
        ("unseen_vocalset", "VocalSet (sing)", C_SKY, "--"),
    ]
    selected = []
    for key, label, col, ls in wanted:
        for item in man.get(key, []):
            p = item.get("path", item.get("audio_path", "")) if isinstance(item, dict) else str(item)
            if p and Path(p).exists() and sf.info(p).duration >= 2.5:
                selected.append((key, label, col, ls, p))
                break

    pipe = HSVCPipeline(args.ckpt, device=device)
    cf, decomp_stats = make_fig_excitation_and_decomp(model, pipe, selected, device)

    if args.rebench_sr or "v4_multi_sr_6clips" not in cached:
        target_srs = [32000, 40000, 44100, 48000]
        sid_t = torch.tensor([pipe.resolve_speaker("exp_ex01")], device=device)
        multi_sr_data = {}
        for key, label, col, ls, p in selected:
            wav_r, sr_r = sf.read(p, dtype="float32")
            if wav_r.ndim > 1:
                wav_r = wav_r.mean(axis=1)
            wav_r = wav_r[: int(sr_r * 3.5)]
            model.adapt_sample_rate(48000)
            c_np, f0_np, vuv_np, e_np, hf_np, ap_np, tn_np = pipe.extract_features(wav_r, sr_r, return_v4=True)
            c_t = torch.from_numpy(c_np).unsqueeze(0).to(device)
            f0_t = torch.from_numpy(f0_np).unsqueeze(0).to(device)
            vuv_t = torch.from_numpy(vuv_np).unsqueeze(0).to(device)
            e_t = torch.from_numpy(e_np).unsqueeze(0).to(device)
            hf_t = torch.from_numpy(hf_np).unsqueeze(0).to(device)
            ap_t = torch.from_numpy(ap_np).unsqueeze(0).to(device)
            tn_t = torch.from_numpy(tn_np).unsqueeze(0).to(device)

            with torch.inference_mode():
                torch.manual_seed(77)
                y48 = model(c_t, f0_t, vuv_t, e_t, hf_t, sid_t, aperiodicity=ap_t, tension=tn_t)[0, 0].cpu().numpy()

            clip_res = {}
            for tsr in target_srs:
                model.adapt_sample_rate(tsr)
                with torch.inference_mode():
                    torch.manual_seed(77)
                    _ = model(c_t, f0_t, vuv_t, e_t, hf_t, sid_t, aperiodicity=ap_t, tension=tn_t)
                    torch.cuda.synchronize()
                    ts = []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        torch.manual_seed(77)
                        ysr_t = model(c_t, f0_t, vuv_t, e_t, hf_t, sid_t, aperiodicity=ap_t, tension=tn_t)
                        torch.cuda.synchronize()
                        ts.append(time.perf_counter() - t0)
                    ysr = ysr_t[0, 0].cpu().numpy()

                y48_rs = soxr.resample(y48, 48000, tsr, quality="HQ") if tsr != 48000 else y48
                L = min(len(ysr), len(y48_rs))
                ysr, y48_rs = ysr[:L], y48_rs[:L]
                drms = float(
                    20.0 * np.log10(np.sqrt(np.mean(ysr ** 2)) + 1e-12)
                    - 20.0 * np.log10(np.sqrt(np.mean(y48_rs ** 2)) + 1e-12)
                )
                fw, p_nat = welch(ysr, fs=tsr, nperseg=1024)
                _, p_rs = welch(y48_rs, fs=tsr, nperseg=1024)
                m_w = fw <= 0.45 * tsr
                corr = float(np.corrcoef(10 * np.log10(p_nat[m_w] + 1e-12), 10 * np.log10(p_rs[m_w] + 1e-12))[0, 1])
                dur_s = len(ysr) / float(tsr)
                xrt = float(dur_s / np.median(ts))
                clip_res[str(tsr)] = {
                    "delta_rms_db": round(drms, 3),
                    "psd_corr": round(corr, 4),
                    "speed_xrt": round(xrt, 1),
                }
            multi_sr_data[key] = clip_res
        out_json = {
            "crest_factors_150hz": cf,
            "real_speech_decomp": decomp_stats,
            "v4_multi_sr_6clips": multi_sr_data,
        }
        cache_path.write_text(json.dumps(out_json, indent=2))
    else:
        multi_sr_data = cached["v4_multi_sr_6clips"]

    plot_fig_v4_multi_sr(multi_sr_data)


if __name__ == "__main__":
    main()
