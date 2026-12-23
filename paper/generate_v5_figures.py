#!/usr/bin/env python3
"""Generate publication-grade V5 Master SOTA Pareto & Acoustic Cleanliness figure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/pascal/.cache/Applio/hsvc-polish-20261212/HSVC/paper")
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plot_style import (
    C_CORAL,
    C_GOLD,
    C_NAVY,
    C_PURPLE,
    C_SLATE,
    C_SLATE_LT,
    C_TEAL,
    add_panel_cards,
    apply_paper_style,
    panel_header,
    style_axes_clean,
)


def main():
    ext = json.loads((DATA / "sota_14ext_benchmark.json").read_text())
    os_v5 = json.loads((DATA / "hsvc_v5_oneshot_benchmark.json").read_text())
    v5_full = json.loads((DATA / "p225_hsvc_v5_full.json").read_text())
    v5_scr = json.loads(Path("/home/pascal/.cache/Applio/p225-rc1-20261213/state/p225_hsvc_v5_330k_screen.json").read_text())
    shiro = json.loads(Path("/home/pascal/.cache/Applio/p225-rc1-20261213/state/p225_shiro_screen.json").read_text())

    points = []
    label_map = {
        "openvoice_v2": ("OpenVoice v2", "ext_speech"),
        "freevc24": ("FreeVC-24", "ext_speech"),
        "knn_vc": ("kNN-VC", "ext_speech"),
        "linearvc": ("LinearVC", "ext_speech"),
        "facodec_v2": ("FACodec v2", "ext_speech"),
        "vec2wav2": ("vec2wav 2.0", "ext_speech"),
        "meanvc2_1nfe": ("MeanVC2 (1-NFE)", "ext_stream"),
        "meanvc2_3nfe": ("MeanVC2 (3-NFE)", "ext_stream"),
        "freesvc": ("FreeSVC", "ext_svc"),
        "hierspeechpp_48k": ("HierSpeech++ 48k", "ext_svc"),
        "chatterbox_s3gen": ("Chatterbox S3Gen", "ext_speech"),
        "seed_vc_speech": ("Seed-VC Speech", "ext_speech"),
        "seed_vc_singing": ("Seed-VC Singing", "ext_svc"),
        "yingmusic_svc": ("YingMusic-SVC", "ext_svc"),
    }
    for k, (lbl, grp) in label_map.items():
        d = ext[k]
        s, m = d["stress"], d["metrics"]
        points.append((lbl, s["offline_x_rt"], m["singers"]["f1"], m["en"]["wer"], s["silence_floor_dbfs"], s["comb_200hz_db"], s["native_sr"], grp))

    points.append(("RVC v2 (48k FT)", 10.3, 0.908, 9.70, -52.8, 5.34, 48000, "ft_base"))
    points.append((
        "ShiroRVC Nagi2 (44k FT)",
        shiro["speed_stress"]["shiro_nagi2_ir75"]["offline_x_rt_e2e"],
        shiro["screen"]["shiro_nagi2_ir75"]["singers_36"]["f1"],
        shiro["screen"]["shiro_nagi2_ir75"]["en_52"]["wer"],
        -240.0,
        shiro["speed_stress"]["shiro_nagi2_ir75"]["comb_200hz_db"],
        44100,
        "ft_base",
    ))
    points.append((
        "HSVC V5 (48k FT, ir=0.3)",
        v5_full["stress_rtx3060ti"]["offline_x_rt_e2e"],
        v5_scr["v5_330k_100e_ir30"]["singers_36"]["f1"],
        v5_scr["v5_330k_100e_ir30"]["en_52"]["wer"],
        v5_full["stress_rtx3060ti"]["silence_floor_dbfs"],
        v5_full["stress_rtx3060ti"]["comb_200hz_db"],
        48000,
        "hsvc_v5",
    ))
    points.append((
        "HSVC V5 One-Shot (48k)",
        os_v5["stress"]["offline_x_rt"],
        os_v5["metrics"]["singers"]["f1"],
        os_v5["metrics"]["en"]["wer"],
        os_v5["stress"]["silence_floor_dbfs"],
        os_v5["stress"]["comb_200hz_db"],
        48000,
        "hsvc_v5_os",
    ))

    apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=300)
    plt.subplots_adjust(wspace=0.22, bottom=0.19)

    styles = {
        "hsvc_v5": dict(color=C_TEAL, marker="*", s=200, zorder=10, edgecolors="white", linewidths=0.7, label="HSVC V5 (48 kHz, Causal 80 ms)"),
        "hsvc_v5_os": dict(color=C_NAVY, marker="D", s=74, zorder=9, edgecolors="white", linewidths=0.7, label="HSVC V5 One-Shot (48 kHz, Causal)"),
        "ft_base": dict(color=C_CORAL, marker="s", s=54, zorder=7, edgecolors="white", linewidths=0.5, label="Fine-Tuned Baselines (RVC v2, ShiroRVC)"),
        "ext_svc": dict(color=C_PURPLE, marker="^", s=58, zorder=6, edgecolors="white", linewidths=0.5, label="External Pitch/SVC Zero-Shot"),
        "ext_stream": dict(color="#C2185B", marker="P", s=58, zorder=6, edgecolors="white", linewidths=0.5, label="External Causal Streaming (16 kHz)"),
        "ext_speech": dict(color=C_SLATE_LT, marker="o", s=42, zorder=5, alpha=0.88, edgecolors="white", linewidths=0.4, label="External Non-F0 Speech VC (16-24 kHz)"),
    }

    seen = set()
    for lbl, xrt, sg_f1, en_wer, sil, comb, sr, grp in points:
        st = dict(styles[grp])
        if grp in seen:
            st.pop("label", None)
        else:
            seen.add(grp)
        ax1.scatter(xrt, sg_f1, **st)
        sil_plot = -125.0 if sil <= -120.0 else sil
        ax2.scatter(sil_plot, comb, **st)

    def clean_lbl(lbl: str) -> str:
        return (
            lbl.replace(" (48k FT, ir=0.3)", " FT")
            .replace(" (48k)", "")
            .replace(" (44k FT)", "")
            .replace(" (48k FT)", "")
        )

    # Panel (a): collision-free annotations
    ann_a = {
        "HSVC V5 (48k FT, ir=0.3)": (0, -16, "center", "bold", C_TEAL, False),
        "HSVC V5 One-Shot (48k)": (0, 9, "center", "bold", C_NAVY, False),
        "ShiroRVC Nagi2 (44k FT)": (-6, 7, "right", "normal", "#B45309", False),
        "RVC v2 (48k FT)": (7, -10, "left", "normal", "#B45309", False),
        "YingMusic-SVC": (6, 5, "left", "normal", C_PURPLE, False),
        "Seed-VC Singing": (6, -10, "left", "normal", C_PURPLE, False),
        "FreeSVC": (-6, -12, "right", "normal", C_PURPLE, False),
        "HierSpeech++ 48k": (6, 2, "left", "normal", C_PURPLE, False),
        "FACodec v2": (6, 2, "left", "normal", C_SLATE, False),
        "MeanVC2 (1-NFE)": (6, 7, "left", "normal", "#9D174D", False),
        "OpenVoice v2": (-4, 9, "right", "normal", C_SLATE, False),
        "Seed-VC Speech": (6, -10, "left", "normal", C_SLATE, False),
    }
    for lbl, xrt, sg_f1, en_wer, sil, comb, sr, grp in points:
        if lbl in ann_a:
            dx, dy, ha, fw, col, use_arrow = ann_a[lbl]
            kw = dict(arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.6)) if use_arrow else {}
            ax1.annotate(clean_lbl(lbl), (xrt, sg_f1), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.2, fontweight=fw, color=col, **kw)

    style_axes_clean(ax1, grid_axis="both")
    ax1.set_xscale("log")
    ax1.set_xlim(1.8, 240)
    ax1.set_ylim(-0.07, 1.07)
    ax1.set_xlabel("End-to-End Inference Speed (x Real-Time, log scale, RTX 3060 Ti)", fontsize=8.0)
    ax1.set_ylabel("Singing Pitch Continuity F1@50c", fontsize=8.0)
    panel_header(ax1, "A", "Speed vs. Singing Pitch Fidelity (18 Systems)", accent=C_TEAL, y=1.03, fontsize=9.0)

    # Panel (b): collision-free annotations with subtle leader lines in right cluster
    ann_b = {
        "HSVC V5 (48k FT, ir=0.3)": (8, 2, "left", "bold", C_TEAL, False),
        "HSVC V5 One-Shot (48k)": (8, -2, "left", "bold", C_NAVY, False),
        "ShiroRVC Nagi2 (44k FT)": (8, -2, "left", "normal", "#B45309", False),
        "FreeSVC": (6, 3, "left", "normal", C_PURPLE, False),
        "FACodec v2": (6, -9, "left", "normal", C_SLATE, False),
        "HierSpeech++ 48k": (-7, -2, "right", "normal", C_PURPLE, False),
        "RVC v2 (48k FT)": (-14, 15, "right", "normal", "#B45309", True),
        "Seed-VC Singing": (-14, 6, "right", "normal", C_PURPLE, True),
        "MeanVC2 (1-NFE)": (-8, -11, "right", "normal", "#9D174D", True),
        "YingMusic-SVC": (-8, -16, "right", "normal", C_PURPLE, True),
        "Seed-VC Speech": (-2, 16, "right", "normal", C_SLATE, True),
        "vec2wav 2.0": (-2, -16, "center", "normal", C_SLATE, True),
    }
    for lbl, xrt, sg_f1, en_wer, sil, comb, sr, grp in points:
        if lbl in ann_b:
            dx, dy, ha, fw, col, use_arrow = ann_b[lbl]
            sil_plot = -125.0 if sil <= -120.0 else sil
            kw = dict(arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.65, shrinkA=0, shrinkB=2)) if use_arrow else {}
            ax2.annotate(clean_lbl(lbl), (sil_plot, comb), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.1, fontweight=fw, color=col, **kw)

    style_axes_clean(ax2, grid_axis="both")
    ax2.axvline(-115, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax2.text(-124.5, 9.0, "Exact Digital Zero\n(-240 dBFS)", fontsize=6.8, color=C_TEAL, fontweight="bold", ha="left", va="top")
    ax2.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax2.set_xlim(-132, -18)
    ax2.set_ylim(-2.6, 9.6)
    ax2.set_xticks([-125, -100, -80, -60, -40, -25])
    ax2.set_xticklabels(["-240*", "-100", "-80", "-60", "-40", "-25"])
    ax2.set_xlabel("2 s Digital Silence Floor (dBFS, lower/left = cleaner)", fontsize=8.0)
    ax2.set_ylabel("200 Hz STFT Comb Prominence (dB, lower = cleaner)", fontsize=8.0)
    panel_header(ax2, "B", "Silence Cleanliness vs. 200 Hz Comb Artifacts", accent=C_NAVY, y=1.03, fontsize=9.0)

    handles, labels = ax1.get_legend_handles_labels()
    add_panel_cards(fig, [[ax1], [ax2]], accents=[C_TEAL, C_NAVY], pad_top=0.026, pad_bottom=0.022)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.04))

    out_pdf = FIGS / "fig_sota_pareto.pdf"
    out_png = FIGS / "fig_sota_pareto.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.06)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
