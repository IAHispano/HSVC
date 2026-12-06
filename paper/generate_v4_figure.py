"""Generate HSVC-v4 architectural diagnostics & kernel figure for paper/main.tex."""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_DIR = Path(__file__).resolve().parent
DATA_PATH = PAPER_DIR / "data" / "v4_kernel_and_causality_checks.json"
OUT_PDF = PAPER_DIR / "figures" / "fig_v4_diagnostics.pdf"

# Unified publication color palette matching paper/main.tex
BLUE = "#1B4F72"
TEAL = "#0E8A7D"
ORANGE = "#D95F02"
SLATE = "#334155"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})


def main():
    with open(DATA_PATH) as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), constrained_layout=True)

    # Panel (a): Triton TimeVaryingFIR VRAM & Speedup (B=8, 0.8s, RTX 3060 Ti)
    ax = axes[0]
    cats = ["Pulse Fwd\n(2ch, 1104t)", "Pulse F+B\n(2ch, 1104t)", "Noise Fwd\n(13ch, 280t)", "Noise F+B\n(13ch, 280t)"]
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
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, ref_vram, w, label="PyTorch unfold+conv1d", color=SLATE, alpha=0.78)
    b2 = ax.bar(x + w / 2, tri_vram, w, label="Triton TimeVaryingFIR", color=TEAL)
    ax.set_ylabel("Peak Add. VRAM (MiB, $\\downarrow$)")
    ax.set_title("(a) Triton FIR Kernel VRAM (B=8, 0.8s)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylim(0, 640)
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")

    annotations = [
        f"-95.6%\n({data['pulse_B8_0.8s']['fwd_speedup']:.2f}x)",
        f"-68.2%\n({data['pulse_B8_0.8s']['fb_speedup']:.2f}x)",
        f"-98.8%\n({data['noise_B8_0.8s']['fwd_speedup']:.2f}x)",
        f"-73.5%\n({data['noise_B8_0.8s']['fb_speedup']:.2f}x)",
    ]
    for xi, r_v, t_v, ann in zip(x, ref_vram, tri_vram, annotations):
        ax.text(xi + w / 2 + 0.04, t_v + 16, ann, ha="center", va="bottom", fontsize=6.6, color=BLUE, fontweight="bold")

    # Panel (b): 45 Hz HPF Inference Alignment Impact on HSVC-v4 RC.1 (10k)
    ax = axes[1]
    metrics = ["Clean VC", "VCTK\n(Clean)", "EARS\nWhisper", "EARS\nSpeech", "Pitch F1\n(x100)", "CV Sim\n(x100)"]
    pre_hpf = [74.0, 63.9, 60.9, 74.5, 71.6, 84.6]
    post_hpf = [75.3, 70.1, 64.6, 77.4, 76.8, 85.9]
    x = np.arange(len(metrics))
    ax.bar(x - w / 2, pre_hpf, w, label="Pre-HPF (raw control)", color="#94A3B8")
    ax.bar(x + w / 2, post_hpf, w, label="Post-45 Hz HPF (f2c4196)", color=BLUE)
    ax.set_ylabel("Score / Scaled Metric ($\\uparrow$)")
    ax.set_title("(b) 45 Hz HPF Control Alignment (v4 10k)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.3)
    ax.set_ylim(55, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower right")
    for xi, pre, post in zip(x, pre_hpf, post_hpf):
        ax.text(xi + w / 2, post + 0.6, f"+{post - pre:.1f}", ha="center", va="bottom", fontsize=7.0, color=ORANGE, fontweight="bold")

    # Panel (c): Spectral Air vs 200 Hz Comb Prominence across HSVC Generations
    ax = axes[2]
    models = [
        ("v1 (100k)", 0.88, -22.6, SLATE, "o", (0.0, 0.22), "center"),
        ("v2 (156k)", 1.41, -25.2, "#64748B", "s", (0.0, -0.45), "center"),
        ("v3 (350k)", 1.93, -25.0, "#475569", "^", (0.0, 0.28), "center"),
        ("v3.1 (5k)", 0.41, -24.8, BLUE, "D", (0.0, -0.45), "center"),
        ("v4 RC.1 (10k)", 0.69, -21.1, TEAL, "*", (0.0, -0.52), "center"),
        ("v4 RC.1 Stream", 1.22, -20.9, ORANGE, "P", (0.05, 0.22), "right"),
    ]
    for name, comb, hf, col, mk, (dx, dy), ha in models:
        ms = 135 if mk == "*" else 68
        ax.scatter(comb, hf, s=ms, color=col, marker=mk, edgecolor="white", linewidth=0.7, zorder=4)
        ax.text(comb + dx, hf + dy, name, fontsize=7.3, color=col, ha=ha, fontweight="bold" if "v4" in name else "normal")

    ax.set_xlabel("200 Hz Sweep Comb Prominence (dB, $\\downarrow$ lower)")
    ax.set_ylabel("HF 8-20 kHz Band Energy (dB)")
    ax.set_title("(c) 8-20 kHz Energy vs. 200 Hz Comb")
    ax.set_xlim(0.15, 2.25)
    ax.set_ylim(-26.1, -20.1)
    ax.invert_xaxis()
    ax.grid(True, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
