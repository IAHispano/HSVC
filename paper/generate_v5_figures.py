#!/usr/bin/env python3
"""Generate publication-grade V5 Master SOTA Pareto & Acoustic Cleanliness figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/pascal/.cache/Applio/hsvc-polish-20261212/HSVC/paper")
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def main():
    ext = json.loads((DATA / "sota_14ext_benchmark.json").read_text())
    os_v5 = json.loads((DATA / "hsvc_v5_oneshot_benchmark.json").read_text())
    v5_full = json.loads((DATA / "p225_hsvc_v5_full.json").read_text())
    v5_scr = json.loads(Path("/home/pascal/.cache/Applio/p225-rc1-20261213/state/p225_hsvc_v5_330k_screen.json").read_text())
    shiro = json.loads(Path("/home/pascal/.cache/Applio/p225-rc1-20261213/state/p225_shiro_screen.json").read_text())

    # Assemble 18-system dataset: (label, x_rt, sg_f1, en_wer, sil_dbfs, comb_db, sr, group)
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

    # Add RVC v2, ShiroRVC Nagi2, HSVC V5 FT, HSVC V5 One-Shot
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

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

    styles = {
        "hsvc_v5": dict(color="#0E8A7D", marker="*", s=210, zorder=10, edgecolors="black", linewidths=0.8, label="HSVC V5 (48 kHz, Causal 80 ms)"),
        "hsvc_v5_os": dict(color="#1B4F72", marker="D", s=85, zorder=9, edgecolors="black", linewidths=0.8, label="HSVC V5 One-Shot (48 kHz, Causal)"),
        "ft_base": dict(color="#D95F02", marker="s", s=58, zorder=7, edgecolors="black", linewidths=0.6, label="Fine-Tuned Baselines (RVC v2, ShiroRVC)"),
        "ext_svc": dict(color="#7570B3", marker="^", s=62, zorder=6, edgecolors="black", linewidths=0.5, label="External Pitch/SVC Zero-Shot"),
        "ext_stream": dict(color="#E7298A", marker="P", s=62, zorder=6, edgecolors="black", linewidths=0.5, label="External Causal Streaming (16 kHz)"),
        "ext_speech": dict(color="#64748B", marker="o", s=44, zorder=5, alpha=0.82, edgecolors="black", linewidths=0.4, label="External Non-F0 Speech VC (16-24 kHz)"),
    }

    seen = set()
    for lbl, xrt, sg_f1, en_wer, sil, comb, sr, grp in points:
        st = dict(styles[grp])
        if grp in seen:
            st.pop("label", None)
        else:
            seen.add(grp)
        ax1.scatter(xrt, sg_f1, **st)
        # Clamp silence floor display at -120 dBFS for visual clarity with annotation for -240 dBFS
        sil_plot = -125.0 if sil <= -120.0 else sil
        ax2.scatter(sil_plot, comb, **st)

    def clean_lbl(lbl: str) -> str:
        return (
            lbl.replace(" (48k FT, ir=0.3)", " FT")
            .replace(" (48k)", "")
            .replace(" (44k FT)", "")
            .replace(" (48k FT)", "")
        )

    # Clean non-overlapping annotations on Panel (a)
    ann_a = {
        "HSVC V5 (48k FT, ir=0.3)": (0, -17, "center", "bold", "#0E8A7D"),
        "HSVC V5 One-Shot (48k)": (0, 10, "center", "bold", "#1B4F72"),
        "ShiroRVC Nagi2 (44k FT)": (-6, 7, "right", "normal", "#B45309"),
        "RVC v2 (48k FT)": (7, -11, "left", "normal", "#B45309"),
        "YingMusic-SVC": (6, 5, "left", "normal", "#5B21B6"),
        "Seed-VC Singing": (6, -10, "left", "normal", "#5B21B6"),
        "FreeSVC": (-6, -12, "right", "normal", "#5B21B6"),
        "HierSpeech++ 48k": (6, 2, "left", "normal", "#5B21B6"),
        "FACodec v2": (6, 2, "left", "normal", "#475569"),
        "MeanVC2 (1-NFE)": (6, 5, "left", "normal", "#BE185D"),
        "OpenVoice v2": (-4, 8, "right", "normal", "#475569"),
        "Seed-VC Speech": (6, -9, "left", "normal", "#475569"),
    }
    for lbl, xrt, sg_f1, en_wer, sil, comb, sr, grp in points:
        if lbl in ann_a:
            dx, dy, ha, fw, col = ann_a[lbl]
            ax1.annotate(clean_lbl(lbl), (xrt, sg_f1), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.3, fontweight=fw, color=col)

    ax1.set_xscale("log")
    ax1.set_xlim(1.8, 230)
    ax1.set_ylim(-0.06, 1.07)
    ax1.set_xlabel("End-to-End Inference Speed (× Real-Time, log scale, RTX 3060 Ti) →")
    ax1.set_ylabel("Singing Pitch Continuity F1@50c (↑)")
    ax1.set_title("(a) Speed vs. Singing Pitch Fidelity (18 Systems)", fontsize=9.5, fontweight="bold", pad=6)

    # Panel (b): Silence floor vs 200 Hz comb prominence
    ann_b = {
        "HSVC V5 (48k FT, ir=0.3)": (8, 2, "left", "bold", "#0E8A7D"),
        "HSVC V5 One-Shot (48k)": (8, -2, "left", "bold", "#1B4F72"),
        "ShiroRVC Nagi2 (44k FT)": (8, -2, "left", "normal", "#B45309"),
        "FreeSVC": (6, 3, "left", "normal", "#5B21B6"),
        "FACodec v2": (6, -9, "left", "normal", "#475569"),
        "HierSpeech++ 48k": (-7, -2, "right", "normal", "#5B21B6"),
        "Seed-VC Speech": (0, 8, "center", "normal", "#475569"),
        "Seed-VC Singing": (-7, 4, "right", "normal", "#5B21B6"),
        "YingMusic-SVC": (7, -3, "left", "normal", "#5B21B6"),
        "RVC v2 (48k FT)": (-7, 5, "right", "normal", "#B45309"),
        "MeanVC2 (1-NFE)": (-6, -12, "right", "normal", "#BE185D"),
        "vec2wav 2.0": (0, -12, "center", "normal", "#475569"),
    }
    for lbl, xrt, sg_f1, en_wer, sil, comb, sr, grp in points:
        if lbl in ann_b:
            dx, dy, ha, fw, col = ann_b[lbl]
            sil_plot = -125.0 if sil <= -120.0 else sil
            ax2.annotate(clean_lbl(lbl), (sil_plot, comb), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.3, fontweight=fw, color=col)

    ax2.axvline(-115, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax2.text(-124.5, 8.9, "Exact Digital Zero\n(−240 dBFS)", fontsize=6.8, color="#0E8A7D", fontweight="bold", ha="left", va="top")
    ax2.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax2.set_xlim(-132, -20)
    ax2.set_ylim(-2.6, 9.5)
    ax2.set_xticks([-125, -100, -80, -60, -40, -25])
    ax2.set_xticklabels(["−240*", "−100", "−80", "−60", "−40", "−25"])
    ax2.set_xlabel("2 s Digital Silence Floor (dBFS, lower/left = cleaner) ←")
    ax2.set_ylabel("200 Hz STFT Comb Prominence (dB, ↓ cleaner)")
    ax2.set_title("(b) Silence Cleanliness vs. 200 Hz Comb Artifacts", fontsize=9.5, fontweight="bold", pad=6)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])

    out_pdf = FIGS / "fig_sota_pareto.pdf"
    out_png = FIGS / "fig_sota_pareto.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
