"""Generate publication-grade HSVC-v4 diagnostic and benchmark figures for paper/main.tex.

Produces:
  1. figures/fig_v4_diagnostics.pdf          (Fig. 3: Triton VRAM, 45 Hz HPF shift, HF vs. Comb)
  2. figures/fig_v4_benchmark_robustness.pdf (Fig. 5: vc-benchmark robustness & streaming profile)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from plot_style import (
    BG_BLUE,
    BG_CORAL,
    BG_SLATE,
    BG_TEAL,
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

PAPER_DIR = Path(__file__).resolve().parent
DATA_PATH = PAPER_DIR / "data" / "v4_kernel_and_causality_checks.json"
FIG_DIR = PAPER_DIR / "figures"

apply_paper_style()


def make_fig_v4_diagnostics() -> None:
    """Fig. 3: Isolated Triton FIR VRAM, 45 Hz HPF dumbbell shift, and HF vs. 200 Hz comb."""
    with open(DATA_PATH) as f:
        data = json.load(f)

    fig, axes = plt.subplots(
        1, 3, figsize=(8.9, 3.10),
        gridspec_kw={"width_ratios": [1.08, 1.08, 1.02], "wspace": 0.44},
    )

    # ------------------------------------------------------------------
    # Panel (a): Isolated Triton TimeVaryingFIR VRAM & Speedup (B=8, 0.8s)
    # ------------------------------------------------------------------
    ax = axes[0]
    style_axes_clean(ax, grid_axis="y")
    cats = ["Pulse\nFwd", "Pulse\nF+B", "Noise\nFwd", "Noise\nF+B"]
    ref_vram = [
        data["pulse_B8_0.8s"]["ref_fwd_mib"],
        data["pulse_B8_0.8s"]["ref_fb_mib"],
        data["noise_B8_0.8s"]["ref_fwd_mib"],
        data["noise_B8_0.8s"]["ref_fb_mib"],
    ]
    tri_vram = [
        data["pulse_B8_0.8s"]["tri_fwd_mib"],
        data["pulse_B8_0.8s"]["tri_fb_mib"],
        data["noise_B8_0.8s"]["tri_fwd_mib"],
        data["noise_B8_0.8s"]["tri_fb_mib"],
    ]
    speedups = [
        data["pulse_B8_0.8s"]["fwd_speedup"],
        data["pulse_B8_0.8s"]["fb_speedup"],
        data["noise_B8_0.8s"]["fwd_speedup"],
        data["noise_B8_0.8s"]["fb_speedup"],
    ]
    x = np.arange(len(cats))
    w = 0.36

    ax.bar(x - w / 2, ref_vram, w, label="PyTorch unfold+conv1d",
           color=C_SLATE_LT, edgecolor="white", linewidth=0.7, zorder=3)
    ax.bar(x + w / 2, tri_vram, w, label="Triton TimeVaryingFIR",
           color=C_TEAL, edgecolor="white", linewidth=0.7, zorder=3)

    for xi, rv, tv, spd in zip(x, ref_vram, tri_vram, speedups):
        pct = (1.0 - tv / rv) * 100.0
        # Direct value labels cleanly above each bar
        ax.text(xi - w / 2, rv + 10, f"{rv:.0f}", ha="center", va="bottom",
                fontsize=6.7, color=C_SLATE, fontweight="bold")
        tv_str = f"{tv:.1f}" if tv < 10 else f"{tv:.0f}"
        ax.text(xi + w / 2, tv + 10, tv_str, ha="center", va="bottom",
                fontsize=6.7, color=C_TEAL, fontweight="bold")
        # Clean reduction + speedup pill cleanly separated above bar values
        y_pill = rv + 112
        pill(ax, xi, y_pill, f"−{pct:.1f}%\n{spd:.2f}×",
             color=C_TEAL, bg=BG_TEAL, fontsize=6.3)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel("Peak Add. VRAM (MiB, $\\downarrow$)")
    panel_header(ax, "a", "Triton FIR VRAM (B=8)", accent=C_TEAL)
    ax.set_xlim(-0.58, 3.58)
    ax.set_ylim(0, 745)
    ax.set_yticks([0, 150, 300, 450, 600])
    ax.legend(loc="upper left", frameon=False, fontsize=7.0,
              bbox_to_anchor=(-0.02, 1.01), handlelength=1.1, labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel (b): 45 Hz HPF Control Alignment — Honest Dumbbell Shift Plot
    # ------------------------------------------------------------------
    ax = axes[1]
    style_axes_clean(ax, grid_axis="y")
    metrics = ["Clean\nVC", "VCTK\nClean", "EARS\nWhisp.", "EARS\nSpeech", "Pitch\nF1", "CV\nSim"]
    pre_hpf = [74.0, 63.9, 60.9, 74.5, 71.6, 84.6]
    post_hpf = [75.3, 70.1, 64.6, 77.4, 76.8, 85.9]
    xm = np.arange(len(metrics))

    for xi in xm:
        if xi % 2 == 0:
            ax.axvspan(xi - 0.44, xi + 0.44, color=C_ZEBRA, zorder=0)

    for xi, pre, post in zip(xm, pre_hpf, post_hpf):
        delta = post - pre
        if delta >= 2.2:
            ax.annotate(
                "", xy=(xi, post - 0.85), xytext=(xi, pre + 0.75),
                arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.22",
                                color=C_TEAL, lw=1.7, shrinkA=0, shrinkB=0),
                zorder=3,
            )
        else:
            ax.plot([xi, xi], [pre, post], color=C_TEAL, lw=2.0, zorder=3)
        pill(ax, xi, post + 2.9, f"+{delta:.1f}",
             color=C_CORAL if delta >= 3.5 else C_TEAL_DK,
             bg=BG_CORAL if delta >= 3.5 else BG_TEAL,
             fontsize=6.5)

    ax.scatter(xm, pre_hpf, s=38, facecolor="white", edgecolor=C_SLATE,
               linewidth=1.4, zorder=4, label="Pre-HPF (raw)")
    ax.scatter(xm, post_hpf, s=46, facecolor=C_NAVY, edgecolor="white",
               linewidth=0.75, zorder=5, label="Post-45 Hz HPF")

    ax.set_xticks(xm)
    ax.set_xticklabels(["Clean\nVC", "VCTK\nClean", "EARS\nWhisp.", "EARS\nSpch.", "Pitch\nF1", "CV\nSim"], fontsize=7.0)
    ax.set_ylabel("VC Score / 100× Metric ($\\uparrow$)")
    panel_header(ax, "b", "45 Hz HPF Alignment", accent=C_NAVY)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(58, 93.5)
    ax.set_yticks([60, 65, 70, 75, 80, 85, 90])
    ax.legend(loc="upper left", frameon=False, fontsize=7.0,
              bbox_to_anchor=(-0.02, 1.01), handletextpad=0.3, labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel (c): Neutral 8-20 kHz Band Energy vs. 200 Hz Sweep Comb
    # ------------------------------------------------------------------
    ax = axes[2]
    style_axes_clean(ax, grid_axis="both")

    stft_box = mpatches.FancyBboxPatch(
        (0.26, -25.85), 1.82, 3.75,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor=BG_SLATE, edgecolor=C_GRID, linewidth=0.75, linestyle="--",
        alpha=0.58, zorder=1,
    )
    ax.add_patch(stft_box)
    ax.text(2.04, -22.25, "v1–v3 STFT", fontsize=6.6, color=C_SLATE,
            ha="left", va="top", style="italic", zorder=2)

    # Dotted link between v4.1 (15k) Offline and Stream
    ax.plot([1.24, 1.16], [-19.9, -18.3], color=C_CORAL, lw=1.05, ls=":", alpha=0.85, zorder=2)

    points = [
        ("v1 (100k)", 0.88, -22.6, C_SLATE, "o", 42, -0.02, 0.42, "center", False),
        ("v2 (156k)", 1.41, -25.2, C_SLATE, "s", 40, 0.00, -0.48, "center", False),
        ("v3 (350k)", 1.93, -25.0, C_SLATE, "^", 44, -0.10, 0.45, "center", False),
        ("v3.1 (5k)", 0.41, -24.8, C_NAVY, "D", 44, 0.06, -0.52, "center", False),
        ("v4 (10k)", 0.69, -21.1, C_TEAL, "p", 58, 0.04, -0.52, "center", False),
        ("v4 (40k)", 1.82, -20.9, C_TEAL_DK, "v", 54, -0.02, -0.52, "center", False),
        ("v4.1 (15k)", 1.24, -19.9, C_CORAL, "*", 145, -0.05, -0.52, "center", True),
        ("v4.1 Stream", 1.16, -18.3, C_CORAL, "P", 66, -0.05, 0.44, "center", True),
    ]
    for name, comb, hf, col, mk, ms, dx, dy, ha, bold in points:
        ax.scatter(comb, hf, s=ms, color=col, marker=mk, edgecolor="white",
                   linewidth=0.75, zorder=5)
        ax.text(
            comb + dx, hf + dy, name,
            fontsize=6.7 if bold else 6.4,
            color=col, ha=ha, va="center",
            fontweight="bold" if bold else "normal",
            bbox=dict(boxstyle="round,pad=0.09", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=6,
        )

    ax.set_xlabel("200 Hz Comb (dB, lower $\\rightarrow$)")
    ax.set_ylabel("8–20 kHz Band Energy (dB)")
    panel_header(ax, "c", "HF Energy vs. 200 Hz Comb", accent=C_CORAL)
    ax.set_xlim(0.14, 2.24)
    ax.set_ylim(-26.3, -17.3)
    ax.set_yticks([-26, -24, -22, -20, -18])
    ax.invert_xaxis()

    add_panel_cards(fig, [[axes[0]], [axes[1]], [axes[2]]], accents=[C_TEAL, C_NAVY, C_CORAL])

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_v4_diagnostics.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_v4_benchmark_robustness() -> None:
    """Fig. 5: Convergence (RC.1 vs Path A), 5-condition robustness, and VRAM/latency footprint."""
    fig, axes = plt.subplots(
        1, 3, figsize=(9.3, 3.22),
        gridspec_kw={"width_ratios": [1.02, 1.24, 1.02], "wspace": 0.42},
    )

    # ------------------------------------------------------------------
    # Panel (a): Pretraining Convergence (v4 RC.1 10k-40k vs v4 Final Path A 5k-20k)
    # ------------------------------------------------------------------
    ax = axes[0]
    style_axes_clean(ax, grid_axis="y")

    ax.axhline(70.0, color=C_NAVY, lw=1.0, ls=":", alpha=0.80, zorder=1)
    ax.text(39.5, 70.18, "v3.1 (70.0)", fontsize=6.2, color=C_NAVY, ha="right", va="bottom")
    ax.axhline(69.5, color=C_SLATE, lw=0.9, ls="--", alpha=0.70, zorder=1)
    ax.text(39.5, 69.08, "v3 350k (69.5)", fontsize=6.2, color=C_SLATE, ha="right", va="top")

    steps_pa = [5, 10, 15, 20]
    vc_pa = [69.7, 69.5, 69.9, 69.6]
    steps_rc1 = [10, 20, 30, 40]
    vc_rc1 = [65.9, 67.0, 67.3, 66.7]

    ax.plot(steps_pa, vc_pa, color=C_CORAL, marker="*", markersize=8.0,
            markeredgecolor="white", markeredgewidth=0.55, lw=1.75,
            label="v4.1 (Spec2D+SAN)", zorder=5)
    ax.plot(steps_rc1, vc_rc1, color=C_TEAL, marker="o", markersize=5.0,
            markeredgecolor="white", markeredgewidth=0.55, lw=1.50, ls="--",
            label="v4 (LinearFIR)", zorder=4)

    ax.annotate(
        "v4.1 Peak 15k:\n69.9 (+2.6–3.2\nvs. v4)",
        xy=(15.0, 69.9), xytext=(27.5, 68.1),
        fontsize=6.3, color=C_CORAL, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_CORAL, edgecolor=C_CORAL, lw=0.65, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.20", color=C_CORAL, lw=0.95, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )

    ax.set_xticks([5, 10, 15, 20, 30, 40])
    ax.set_xticklabels(["5k", "10k", "15k", "20k", "30k", "40k"], fontsize=7.0)
    ax.set_xlabel("Training Steps (bs=48)")
    ax.set_ylabel("Overall VC Score ($\\uparrow$)")
    panel_header(ax, "a", "Pretraining Convergence", accent=C_CORAL)
    ax.set_xlim(2.5, 42.5)
    ax.set_ylim(65.0, 71.1)
    ax.set_yticks([65, 66, 67, 68, 69, 70, 71])
    ax.legend(loc="lower right", frameon=False, fontsize=6.5, handlelength=1.6, labelspacing=0.22)

    # ------------------------------------------------------------------
    # Panel (b): Clean vs. Degraded Robustness (5 conditions, 95% CIs)
    # ------------------------------------------------------------------
    ax = axes[1]
    style_axes_clean(ax, grid_axis="y")

    conds = ["Clean", "Quiet\n(−12 dB)", "Mic\nBand", "Noise\n(15 dB)", "Room\nReverb"]
    x = np.arange(len(conds))

    series = [
        ("v1 (100k)", [80.2, 78.2, 73.3, 68.0, 54.4], [1.5, 2.0, 1.8, 1.8, 1.5], C_SLATE, "s", "-", 1.00),
        ("v3 (350k)", [78.4, 77.4, 73.1, 66.1, 52.6], [1.7, 1.8, 1.7, 1.9, 1.6], C_GOLD, "^", ":", 1.05),
        ("v4 (30k FIR)", [76.6, 75.1, 73.0, 62.1, 49.5], [1.8, 1.8, 1.7, 1.8, 1.6], C_PURPLE, "o", "--", 1.25),
        ("v4.1 (15k CVec)", [78.8, 77.6, 73.6, 66.6, 52.6], [1.8, 1.9, 1.7, 1.8, 1.6], C_CORAL, "D", "-", 1.55),
        ("V5† (Suite 1, 18c)", [75.7, 75.1, 71.4, 65.5, 51.0], [2.9, 2.9, 2.7, 3.1, 2.8], C_TEAL, "*", "-.", 1.55),
    ]

    offsets = np.linspace(-0.16, 0.16, len(series))
    for off, (label, vals, cis, col, mk, ls, lw) in zip(offsets, series):
        ms = 7.6 if mk == "*" else 4.2
        ax.errorbar(
            x + off, vals, yerr=cis,
            label=label, color=col, marker=mk, markersize=ms,
            markeredgecolor="white", markeredgewidth=0.5,
            linestyle=ls, linewidth=lw, elinewidth=0.75, capsize=1.7,
            alpha=0.98 if ("V5" in label or "v4.1" in label) else 0.78,
            zorder=7 if "V5" in label else (6 if "v4.1" in label else 3),
        )

    ax.annotate(
        "Spec2D+SAN (v4.1) closes\nFIR noise (+4.5) & reverb\n(+3.1) gaps on 54-clip set",
        xy=(3.12, 66.6), xytext=(3.18, 80.5),
        fontsize=6.0, color=C_TEAL_DK, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_TEAL, edgecolor=C_TEAL, lw=0.65, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.20", color=C_TEAL, lw=0.95, connectionstyle="arc3,rad=0.14"),
        zorder=8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=7.0)
    ax.set_ylabel("Mean VC Score (95% CI, $\\uparrow$)")
    panel_header(ax, "b", "5-Condition Robustness", accent=C_NAVY)
    ax.set_xlim(-0.48, 4.50)
    ax.set_ylim(43.5, 87.2)
    ax.set_yticks([45, 55, 65, 75, 85])
    ax.legend(loc="lower left", frameon=False, fontsize=6.0, ncol=1,
              handlelength=1.5, labelspacing=0.16)

    # ------------------------------------------------------------------
    # Panel (c): Offline vs. 80 ms Streaming VRAM & Latency
    # ------------------------------------------------------------------
    ax = axes[2]
    style_axes_clean(ax, grid_axis="x")

    gens = ["v3\n(350k)", "v3.1\n(5k)", "v4\n(40k)", "v4.1\n(15k)", "V5\n(330k)"]
    vram_off = [1693, 1639, 3308, 1631, 1643]
    vram_str = [1036, 1000, 992, 979, 186]
    lat_str = [9.8, 9.8, 13.6, 10.2, 9.9]
    y = np.arange(len(gens))
    h = 0.34

    for yi in y:
        if yi % 2 == 0:
            ax.axhspan(yi - 0.45, yi + 0.45, color=C_ZEBRA, zorder=0)

    off_cols = [C_SLATE_LT, C_SLATE_LT, C_SLATE_LT, C_SLATE_LT, C_NAVY]
    ax.barh(y - h / 2, vram_off, height=h, color=off_cols, edgecolor="white",
            linewidth=0.6, label="Offline (10s)", zorder=3)
    bar_cols = [C_SLATE, C_SLATE, C_PURPLE, C_CORAL, C_TEAL]
    ax.barh(y + h / 2, vram_str, height=h, color=bar_cols, edgecolor="white",
            linewidth=0.6, label="Stream (80 ms)", zorder=3)

    for yi, vo, vs, lat in zip(y, vram_off, vram_str, lat_str):
        is_v5 = (yi == 4)
        ax.text(vo + 70, yi - h / 2, f"{vo:,}", va="center", ha="left",
                fontsize=6.2, color=C_NAVY if is_v5 else C_SLATE,
                fontweight="bold" if is_v5 else "normal")
        suf = "*" if is_v5 else ""
        ax.text(vs + 70, yi + h / 2, f"{vs:,}{suf} ({lat:.1f}ms)", va="center", ha="left",
                fontsize=6.2, color=C_TEAL_DK if is_v5 else (C_CORAL if yi == 3 else C_SLATE),
                fontweight="bold" if is_v5 else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(gens, fontsize=7.0)
    ax.set_ylim(4.60, -1.05)
    ax.set_xlabel("Peak VRAM (MB, $\\downarrow$; *V5 gen-only)")
    panel_header(ax, "c", "Offline vs. Stream VRAM", accent=C_TEAL)
    ax.set_xlim(0, 4450)
    ax.set_xticks([0, 1000, 2000, 3000, 4000])
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.4,
              handlelength=1.0, columnspacing=0.8, bbox_to_anchor=(-0.03, 1.02))

    add_panel_cards(fig, [[axes[0]], [axes[1]], [axes[2]]], accents=[C_CORAL, C_NAVY, C_TEAL])

    out = FIG_DIR / "fig_v4_benchmark_robustness.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    make_fig_v4_diagnostics()
    make_fig_v4_benchmark_robustness()


if __name__ == "__main__":
    main()
