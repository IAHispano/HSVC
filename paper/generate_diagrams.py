"""Generate modern pure-vector PDF architecture & training diagrams for HSVC.

Produces:
  1. figures/fig_hsvc_ecosystem_overview.pdf (Fig. 1: Unified 2x2 HSVC V5 Ecosystem — VC + HSTTS, FT + One-Shot)
  2. figures/fig_hsvc_architecture.pdf       (Fig. 2: Final HSVC Causal Spec2D Generator Architecture)
  3. figures/fig_hsvc_training_san.pdf       (Fig. 3: Spectral/Contrast Supervision & 12-Head SAN)

All block rows share exact mathematical centerlines so horizontal/vertical connectors,
ports, and arrowheads are centered to sub-pixel precision.
"""

from __future__ import annotations

import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER_DIR))

from diagram_kit import (
    CORAL,
    CORAL_BORDER,
    CORAL_DARK,
    CORAL_SOFT,
    CORAL_TINT,
    FONT_SANS,
    INK,
    NAVY,
    NAVY_BORDER,
    NAVY_SOFT,
    NAVY_TINT,
    SLATE,
    SLATE_BG,
    SLATE_LIGHT,
    SLATE_MID,
    SVGCanvas,
    TEAL,
    TEAL_BORDER,
    TEAL_DARK,
    TEAL_SOFT,
    TEAL_TINT,
    TEXT_MUTED,
    WHITE,
    rich_svg_text,
)

FIG_DIR = PAPER_DIR / "figures"


# ===========================================================================
# FIGURE 1: Final HSVC Generator Architecture (Causal Spec2D + Soft Limiter)
# ===========================================================================
def make_fig_architecture() -> None:
    W, H = 1188.0, 452.0
    cv = SVGCanvas(W, H, bg=WHITE)

    R1_CY = 96.0
    R2_CY = 208.0
    R3_CY = 334.0

    def c_y(cy: float, h: float) -> float:
        return cy - h / 2.0

    # 3 Strictly Disjoint Stage Zones
    cv.zone_rect(
        186, 12, 206, 372,
        title="I. Conditioning",
        subtitle="100 Hz aligned",
        fill=SLATE_BG, stroke=SLATE_LIGHT, pill_bg=SLATE,
    )

    cv.zone_rect(
        426, 12, 224, 248,
        title="II. Causal 1D Backbone",
        fill=NAVY_TINT, stroke="#BFD7EE", pill_bg=NAVY,
    )

    z3_path = (
        "M 438 278 L 668 278 Q 680 278 680 266 "
        "L 680 24 Q 680 12 692 12 "
        "L 1164 12 Q 1176 12 1176 24 "
        "L 1176 428 Q 1176 440 1164 440 "
        "L 438 440 Q 426 440 426 428 "
        "L 426 290 Q 426 278 438 278 Z"
    )
    cv.zone_path(
        z3_path,
        pill_x=438, pill_y=408,
        title="III. Causal Spec2D Harmonic–Spectral Vocoder",
        subtitle="21.80M Total · Per-Frame CausalFreqGN · Multi-SR 16–48 kHz · ≤50 ms Total Horizon",
        fill=TEAL_TINT, stroke="#7BD4C7", pill_bg=TEAL, dashed=True,
    )

    # Compact Legend Strip inside Top-Right of Stage III
    lx, ly = 706, 27
    legend_items = [
        (0,   SLATE,     "arrow-slate", "",    "Latent / Control"),
        (134, CORAL,     "arrow-coral", "5,3", "Speaker FiLM *g*_{s}"),
        (280, TEAL_DARK, "arrow-teal",  "",    "Harmonic / STFT DSP"),
    ]
    for dx, col, mk, dash, lbl in legend_items:
        x0 = lx + dx
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        cv.add(
            "overlays",
            f'<line x1="{x0}" y1="{ly}" x2="{x0 + 20}" y2="{ly}" stroke="{col}" '
            f'stroke-width="1.8" stroke-linecap="round"{dash_attr} marker-end="url(#{mk})"/>',
        )
        cv.add(
            "overlays",
            f'<text x="{x0 + 26}" y="{ly + 3.4}" font-family="{FONT_SANS}" '
            f'font-size="8.9" font-weight="600" fill="{col}">{rich_svg_text(lbl)}</text>',
        )

    # Column 1: External Inputs
    cv.card(
        14, c_y(R1_CY, 74), 144, 74,
        title="Spin-v2 / SSL",
        lines=[
            ("*C* ∈ ℝ^{T×768}", TEXT_MUTED, 9.5, "600"),
            ("50→100 Hz embeddings", SLATE_MID, 8.7, "500"),
        ],
        accent=SLATE, fill_grad="grad-white", border="#94A3B8", rx=14,
    )
    cv.card(
        14, c_y(R2_CY, 74), 144, 74,
        title="Target Speaker *s*",
        lines=[
            ("Learned ID or Ref", CORAL_DARK, 9.3, "600"),
            ("597-spk / one-shot", SLATE_MID, 8.8, "500"),
        ],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER, rx=14,
    )
    cv.card(
        14, c_y(R3_CY, 74), 144, 74,
        title="Calibrated Controls",
        lines=[
            ("*f*_{0}, *v*, *E*, *E*_{hf}", TEXT_MUTED, 9.5, "600"),
            ("Active-RMS + 45 Hz HPF", SLATE_MID, 8.6, "500"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7", rx=14,
    )

    # Column 2: Stage I Conditioning
    cv.card(
        200, c_y(R1_CY, 74), 178, 74,
        title="GRL Bottleneck",
        lines=[
            ("768 → 256 → 384", INK, 9.7, "600"),
            ("Shared w/ HSTTS", SLATE_MID, 8.9, "500"),
        ],
        accent=NAVY, fill_grad="grad-white", border="#B6CCE0",
    )
    cv.card(
        200, c_y(R2_CY, 74), 178, 74,
        title="Neural Timbre Bank",
        lines=[
            ("*g*_{s} + 16 Prototypes", INK, 9.6, "600"),
            ("4-Head Cross-Attn", CORAL_DARK, 8.9, "600"),
        ],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER,
    )
    cv.card(
        200, c_y(R3_CY, 74), 178, 74,
        title="19-d Prosody Frontend",
        lines=[
            ("Fourier *f*_{0}, Δ*f*_{0}, *v*", INK, 9.5, "600"),
            ("Energy + >3 kHz HF Cue", TEAL_DARK, 8.9, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#94D3C8",
    )

    # Column 3: Stage II Backbone + Stage III Bandlimited Source
    cv.card(
        442, c_y(R1_CY, 78), 192, 78,
        title="100 Hz ConvNeXt",
        lines=[
            ("8 Blocks (*k*=7, FiLM)", INK, 9.5, "600"),
            ("20 ms Right Lookahead", NAVY, 9.0, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9",
        chip=("100 Hz", WHITE, NAVY),
    )
    cv.card(
        442, c_y(R2_CY, 78), 192, 78,
        title="200 Hz Sub-Frame 1D",
        lines=[
            ("Linear 2× + 4 Blocks (*k*=5)", INK, 9.3, "600"),
            ("5 ms Lookahead + 1D Head", NAVY, 8.8, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9",
        chip=("200 Hz", WHITE, NAVY),
    )
    cv.card(
        442, c_y(R3_CY, 78), 192, 78,
        title="Bandlimited Source",
        lines=[
            ("Aligned + 7-Class Golden", INK, 9.4, "600"),
            ("+ 3-Ch Glottal Noise", TEAL_DARK, 9.0, "600"),
        ],
        accent=TEAL, fill_grad="grad-teal", border="#5CC6B8",
        chip=("O(*C*)", TEAL_SOFT, TEAL_DARK),
    )

    # Column 4: Stage III Spectral Refinement, Complex Filtering & iSTFT
    cv.card(
        704, c_y(R1_CY, 78), 220, 78,
        title="Causal Spec2D Refiner",
        lines=[
            ("4 FreqCoord Blocks (128 Mel)", INK, 9.3, "500"),
            ("CausalFreqGN · 5 ms Lookahead", TEAL_DARK, 9.0, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9",
        chip=("200 Hz", WHITE, NAVY),
    )
    cv.card(
        704, c_y(R2_CY, 78), 220, 78,
        title="256-Band Complex Filter",
        lines=[
            ("Harmonic Min-Phase *W*_{min} + Δ*φ*", INK, 9.1, "500"),
            ("3-Ch Complex Noise (No spec_res)", TEAL_DARK, 8.9, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#5CC6B8",
        chip=("2048-pt", TEAL_SOFT, TEAL_DARK),
    )
    cv.card(
        704, c_y(R3_CY, 78), 220, 78,
        title="Source STFT & Half-Hop iSTFT",
        lines=[
            ("20 ms Hann · 5 ms Hop · ½-Hop Harm.", INK, 9.0, "500"),
            ("Zero Transposed Convs (Multi-SR)", TEAL_DARK, 8.9, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#5CC6B8",
        chip=("STFT", TEAL_SOFT, TEAL_DARK),
    )

    # Column 5: Soft Limiter & Silence Gate Card centered on R2_CY
    ox, ow, oh = 984.0, 174.0, 186.0
    oy = c_y(R2_CY, oh)
    cv.add(
        "cards",
        f'<rect x="{ox + 1.0}" y="{oy + 2.6}" width="{ow}" height="{oh}" rx="10" fill="#0F172A" opacity="0.05"/>',
    )
    cv.add(
        "cards",
        f'<rect x="{ox}" y="{oy}" width="{ow}" height="{oh}" rx="10" '
        f'fill="url(#grad-out)" stroke="{NAVY}" stroke-width="1.5"/>',
    )
    cv.add(
        "cards",
        f'<rect x="{ox + 10}" y="{oy + 1.5}" width="{ow - 20}" height="3.2" rx="1.6" fill="{NAVY}"/>',
    )
    cx_out = ox + ow / 2.0
    cv.add(
        "cards",
        f'<text x="{cx_out}" y="{oy + 25}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="11.1" font-weight="700" fill="{INK}">Soft Limiter &amp; Gate</text>',
    )
    cv.add(
        "cards",
        f'<text x="{cx_out}" y="{oy + 41}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="9.0" font-weight="600" fill="{NAVY}">Exact Linear ≤ ±0.85</text>',
    )
    cv.add(
        "cards",
        f'<text x="{cx_out}" y="{oy + 55}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="8.9" font-weight="600" fill="{TEAL_DARK}">−240 dBFS Silence Floor</text>',
    )

    gx, gy = cx_out, oy + 116.0
    gw, gh = 128.0, 56.0
    cv.add(
        "cards",
        f'<rect x="{gx - gw/2:.1f}" y="{gy - gh/2:.1f}" width="{gw}" height="{gh}" '
        f'rx="6" fill="{WHITE}" stroke="#CBD5E1" stroke-width="0.9"/>',
    )
    cv.add(
        "cards",
        f'<rect x="{gx - 32:.1f}" y="{gy - 22:.1f}" width="64" height="44" '
        f'fill="{TEAL_SOFT}" opacity="0.95"/>',
    )
    cv.add(
        "cards",
        f'<line x1="{gx - 54}" y1="{gy}" x2="{gx + 54}" y2="{gy}" stroke="#CBD5E1" stroke-width="0.8"/>'
        f'<line x1="{gx}" y1="{gy - 22}" x2="{gx}" y2="{gy + 22}" stroke="#CBD5E1" stroke-width="0.8"/>'
        f'<line x1="{gx - 32}" y1="{gy - 22}" x2="{gx - 32}" y2="{gy + 22}" stroke="#7BD4C7" stroke-width="0.85" stroke-dasharray="2.5,2"/>'
        f'<line x1="{gx + 32}" y1="{gy - 22}" x2="{gx + 32}" y2="{gy + 22}" stroke="#7BD4C7" stroke-width="0.85" stroke-dasharray="2.5,2"/>',
    )
    cv.add(
        "cards",
        f'<path d="M {gx - 52:.1f} {gy + 20:.1f} C {gx - 44:.1f} {gy + 19.5:.1f}, {gx - 38:.1f} {gy + 18.0:.1f}, {gx - 32:.1f} {gy + 15.5:.1f}" '
        f'fill="none" stroke="{NAVY}" stroke-width="1.7" stroke-linecap="round"/>'
        f'<line x1="{gx - 32:.1f}" y1="{gy + 15.5:.1f}" x2="{gx + 32:.1f}" y2="{gy - 15.5:.1f}" '
        f'stroke="{TEAL_DARK}" stroke-width="2.1" stroke-linecap="round"/>'
        f'<path d="M {gx + 32:.1f} {gy - 15.5:.1f} C {gx + 38:.1f} {gy - 18.0:.1f}, {gx + 44:.1f} {gy - 19.5:.1f}, {gx + 52:.1f} {gy - 20:.1f}" '
        f'fill="none" stroke="{NAVY}" stroke-width="1.7" stroke-linecap="round"/>',
    )
    cv.add(
        "cards",
        f'<text x="{gx}" y="{gy - 30.0}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="8.0" font-weight="700" fill="{TEAL_DARK}">±0.85 linear pass-through</text>',
    )
    cv.pill_badge(
        cx_out, oy + 156, "48 kHz Audio Out",
        bg=NAVY, fg=WHITE, font_size=8.9, height=19.0, anchor="middle", layer="cards",
    )

    # Connections
    cv.bezier((158, R1_CY), (198, R1_CY), color=SLATE, marker="arrow-slate", start_port=True)
    cv.bezier((158, R2_CY), (198, R2_CY), color=CORAL, marker="arrow-coral", dashed="5,3", start_port=True)
    cv.bezier((158, R3_CY), (198, R3_CY), color=TEAL_DARK, marker="arrow-teal", start_port=True)

    cv.bezier((378, R1_CY - 12), (440, R1_CY - 12), color=SLATE, marker="arrow-slate", start_port=True)
    cv.bezier((378, R3_CY + 10), (440, R3_CY + 10), color=TEAL_DARK, marker="arrow-teal", start_port=True)
    cv.wire_tag(409, R3_CY + 25, "*f*_{0}, *v*, *g*_{sil}", fg=TEAL_DARK, bg=WHITE, font_size=8.2)

    cv.bezier(
        (378, R3_CY - 16), (440, R1_CY + 16),
        color=SLATE, marker="arrow-slate", width=1.55, tension=0.55,
        start_port=True, layer="wires_back",
    )

    # Speaker FiLM g_s -> 100 Hz ConvNeXt, 200 Hz Sub-Frame 1D, and Causal Spec2D Refiner
    cv.bezier(
        (378, R2_CY - 14), (440, R1_CY + 2),
        color=CORAL, marker="arrow-coral", dashed="5,3", width=1.65,
        tension=0.48, start_port=True,
    )
    cv.bezier(
        (378, R2_CY), (440, R2_CY),
        color=CORAL, marker="arrow-coral", dashed="5,3", width=1.65,
        start_port=True,
    )
    cv.ortho_rounded(
        [(378, R2_CY + 14), (404, R2_CY + 14), (404, 268), (664, 268), (664, R1_CY - 16), (702, R1_CY - 16)],
        color=CORAL, marker="arrow-coral", dashed="5,3", width=1.65,
        radius=9.0, start_port=True,
    )
    cv.wire_tag(538, 268, "Speaker FiLM *g*_{s}", fg=CORAL_DARK, bg=WHITE, border=CORAL_BORDER, font_size=8.4)

    # Stage II vertical connection (100 Hz -> 200 Hz)
    cv.ortho_rounded(
        [(538, R1_CY + 39), (538, R2_CY - 41)],
        color=NAVY, marker="arrow-navy", width=1.9, start_port=True, halo=False,
    )

    # 200 Hz Sub-Frame 1D -> Causal Spec2D (upper) & 256-Band Complex Filter (direct 1D head)
    cv.bezier((634, R2_CY - 12), (702, R1_CY + 10), color=SLATE, marker="arrow-slate", width=1.75, tension=0.50, start_port=True)
    cv.bezier((634, R2_CY + 4),  (702, R2_CY + 4),  color=SLATE, marker="arrow-slate", width=1.75, start_port=True)
    cv.wire_tag(668, R2_CY + 18, "1D Head", fg=SLATE, bg=TEAL_TINT, font_size=7.9)

    # Bandlimited Source -> Source STFT (dead level!)
    cv.bezier((634, R3_CY), (702, R3_CY), color=TEAL_DARK, marker="arrow-teal", width=1.85, start_port=True, halo_color=TEAL_TINT)

    # Vertical connections inside Column 4:
    # Causal Spec2D -> 256-Band Complex Filter (downward center x = 814)
    cv.ortho_rounded(
        [(814, R1_CY + 39), (814, R2_CY - 41)],
        color=NAVY, marker="arrow-navy", width=1.85, start_port=True, halo=False,
    )
    cv.wire_tag(862, 152, "2D Residual", fg=NAVY, bg=TEAL_TINT, font_size=8.0)

    # Bidirectional STFT <-> Filter: Source STFT feeds magnitude to Spec2D (left rail) & complex bins to Filter (up x=784), Filter returns filtered STFT to iSTFT (down x=844)
    cv.ortho_rounded(
        [(784, R3_CY - 39), (784, R2_CY + 41)],
        color=TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True, halo=False,
    )
    cv.ortho_rounded(
        [(844, R2_CY + 39), (844, R3_CY - 41)],
        color=TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True, halo=False,
    )
    cv.wire_tag(744, 272, "Src STFT", fg=TEAL_DARK, bg=TEAL_TINT, font_size=7.9)
    cv.wire_tag(890, 272, "Filtered STFT", fg=TEAL_DARK, bg=TEAL_TINT, font_size=7.9)

    # Source STFT -> Soft Limiter & Gate (clean right curve from iSTFT -> Limiter!)
    cv.ortho_rounded(
        [(924, R3_CY), (954, R3_CY), (954, R2_CY), (982, R2_CY)],
        color=NAVY, marker="arrow-navy", width=2.05, radius=10.0, start_port=True, halo_color=TEAL_TINT,
    )
    cv.wire_tag(954, 276, "iSTFT", fg=NAVY, bg=TEAL_TINT, border="#8FB6D9", font_size=8.2)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_hsvc_architecture.pdf"
    cv.save_pdf(out)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 2: Training Supervision & 5.06M 12-Head SAN Discriminator
# ===========================================================================
def make_fig_training_san() -> None:
    W, H = 1188.0, 468.0
    cv = SVGCanvas(W, H, bg=WHITE)

    SA_R1_CY = 88.0
    SA_R2_CY = 162.0
    SA_MID_CY = 125.0
    SB_MID_CY = 338.0

    def c_y(cy: float, h: float) -> float:
        return cy - h / 2.0

    # Two Clean Horizontal Zones
    cv.zone_rect(
        204, 10, 970, 210,
        title="A. Multi-Resolution Spectral, Harmonic-Contrast & Disentanglement Supervision",
        subtitle="Zero Inference Overhead",
        fill=TEAL_TINT, stroke="#7BD4C7", pill_bg=TEAL, dashed=True,
    )
    cv.zone_rect(
        204, 232, 970, 196,
        title="B. 5.06M 12-Head MultiDomainSANDiscriminator",
        subtitle="Parallel 4-Domain Branches · 54% Smaller than v3 LS-GAN · 93% Smaller than RVC v2",
        fill=NAVY_TINT, stroke="#BFD7EE", pill_bg=NAVY, dashed=False,
    )

    # Column 1: Training Signals
    cv.card(
        14, c_y(SA_MID_CY - 16, 68), 152, 68,
        title="Reference Audio *y*",
        lines=[
            ("48 kHz · 800 ms crop", TEXT_MUTED, 9.2, "500"),
            ("45 Hz HPF target", SLATE_MID, 8.6, "500"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7", rx=13,
    )
    cv.card(
        14, c_y(226.0, 68), 152, 68,
        title="Generator Output *ŷ*",
        lines=[
            ("Causal Spec2D iSTFT", NAVY, 9.0, "600"),
            ("Linear ≤ ±0.85 limiter", SLATE_MID, 8.6, "500"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9", rx=13,
    )
    cv.card(
        14, c_y(354.0, 76), 152, 76,
        title="Cross-Speaker Swap",
        lines=[
            ("Shifted / Unshifted *ŷ*_{sw}", CORAL_DARK, 9.0, "600"),
            ("SpecAug Critic + CVec Hinge", SLATE_MID, 8.4, "500"),
        ],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER, rx=13,
    )

    # Stage A: 4 clean supervision cards -> Generator Loss Summary
    cv.card(
        232, c_y(SA_R1_CY, 56), 312, 56,
        title="4-Scale Mel + STFT + Delta",
        lines=[("512–4096 FFT (≥4 kHz ×1.35) + RMS + Silence (35)", TEXT_MUTED, 8.7, "500")],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7",
        chip=("Recon", TEAL_SOFT, TEAL_DARK), title_size=10.4,
    )
    cv.card(
        232, c_y(SA_R2_CY, 56), 312, 56,
        title="GRL Adversary + Speaker Critic",
        lines=[("Utterance GRL on *z*_{c} + EMA Cosine Centroids", TEXT_MUTED, 8.7, "500")],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER,
        chip=("Identity", CORAL_SOFT, CORAL_DARK), title_size=10.4,
    )

    cv.card(
        594, c_y(SA_R1_CY, 56), 314, 56,
        title="HarmonicPeakValley + Swap HNR",
        lines=[("12 bands (0–22.8 kHz) contrast + swap_contrast (10)", TEXT_MUTED, 8.7, "500")],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7",
        chip=("w = 5/10", TEAL_SOFT, TEAL_DARK), title_size=10.4,
    )
    cv.card(
        594, c_y(SA_R2_CY, 56), 314, 56,
        title="SubbandEnv + Phonetic Anchor",
        lines=[("3–16 kHz Hilbert env + Decoupled CVec 0.88 (w=10)", TEXT_MUTED, 8.5, "500")],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7",
        chip=("HF + Lex", TEAL_SOFT, TEAL_DARK), title_size=10.4,
    )

    cv.card(
        962, c_y(SA_MID_CY, 134), 198, 134,
        title="Generator Objective",
        lines=[
            ("4-Scale Mel (25) + Mag/SC", INK, 9.1, "600"),
            ("Delta + RMS + Silence (35)", TEXT_MUTED, 8.9, "500"),
            ("+ Peak-Valley & Env Losses", TEAL_DARK, 8.9, "700"),
            ("+ GRL + Swap + BigVSAN", SLATE_MID, 8.8, "500"),
        ],
        accent=SLATE, fill_grad="grad-slate", border="#94A3B8",
    )

    # Stage B: 4 Parallel Domain Rows centered on SB_MID_CY = 338.0
    d_rows = [
        ("5× Waveform MPD",     "*p* ∈ {2, 3, 5, 7, 11}",            "4.21 M", 267.0),
        ("3× Compressed MRD",   "*N*_{FFT} ∈ {576, 1152, 2304}",     "230 k",  304.0),
        ("3× HF Phase (>500)",  "Mag + Δ_{t}, Δ_{f} phasors",        "230 k",  341.0),
        ("1× Hilbert Envelope", "3–24 kHz power envelopes",          "389 k",  378.0),
    ]
    d_nodes = []
    for title, mid, badge, ry in d_rows:
        d_nodes.append(
            cv.row_card(
                258, ry, 404, 31,
                left_bold=title, middle_text=mid, right_badge=badge,
                accent=NAVY, border="#B6CCE0", badge_bg=NAVY_SOFT, badge_fg=NAVY,
            )
        )

    cv.card(
        732, c_y(SB_MID_CY, 98), 184, 98,
        title="12× SANConv2d",
        lines=[
            ("Unit-Sphere Dir. *ŵ*", INK, 9.3, "600"),
            ("Scale *s* ∈ [10^{−4}, 4.0]", TEXT_MUTED, 8.7, "500"),
            ("Split Logits (*f*_{m}, *d*_{m})", NAVY, 9.0, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9",
        chip=("5.06 M", WHITE, NAVY),
    )

    cv.card(
        962, c_y(SB_MID_CY, 98), 198, 98,
        title="BigVSAN + Rel. FM",
        lines=[
            ("4.0 *L*_{gen}^{SAN} + 3.0 *L*_{fm}^{rel}", INK, 9.2, "600"),
            ("Normalized softplus^{2} D loss", TEXT_MUTED, 8.7, "500"),
            ("+ Detached Swap-D (0.30)", CORAL_DARK, 9.0, "700"),
        ],
        accent=NAVY, fill_grad="grad-out", border=NAVY,
    )

    # Connections — Stage A
    cv.ortho_rounded(
        [(166, SA_MID_CY - 16), (192, SA_MID_CY - 16), (192, SA_R1_CY - 8), (230, SA_R1_CY - 8)],
        color=TEAL_DARK, marker="arrow-teal", width=1.7, radius=8, start_port=True,
    )
    cv.ortho_rounded(
        [(166, 226), (186, 226), (186, SA_R1_CY + 10), (230, SA_R1_CY + 10)],
        color=SLATE, marker="arrow-slate", width=1.7, radius=8, start_port=True,
    )
    cv.ortho_rounded(
        [(186, SA_R2_CY), (230, SA_R2_CY)],
        color=CORAL, marker="arrow-coral", width=1.6, radius=6,
    )
    cv.junction(186, SA_R2_CY, color=CORAL, r=3.0)
    cv.junction(186, 226, color=SLATE, r=3.2)

    # Straight center links between left & right supervision pairs -> Generator Objective
    cv.bezier((544, SA_R1_CY), (592, SA_R1_CY), color=TEAL_DARK, marker="arrow-teal", width=1.65, start_port=True)
    cv.bezier((544, SA_R2_CY), (592, SA_R2_CY), color=TEAL_DARK, marker="arrow-teal", width=1.65, start_port=True)
    cv.bezier((908, SA_R1_CY), (960, 102), color=TEAL_DARK, marker="arrow-teal", width=1.7, tension=0.48, start_port=True, halo_color=TEAL_TINT)
    cv.bezier((908, SA_R2_CY), (960, 148), color=TEAL_DARK, marker="arrow-teal", width=1.7, tension=0.48, start_port=True, halo_color=TEAL_TINT)

    # Stage B: 4-way fan into Parallel Discriminator Branches
    cv.ortho_rounded([(186, 226), (186, SB_MID_CY), (214, SB_MID_CY)], color=NAVY, marker="", width=1.8, radius=8, halo=False)
    cv.junction(214, SB_MID_CY, color=NAVY, r=3.3)
    for dn in d_nodes:
        cv.bezier(
            (214, SB_MID_CY), (dn["left"][0] - 2.0, dn["left"][1]),
            color=NAVY, marker="arrow-navy", width=1.65, tension=0.52,
            start_port=False, halo_color=NAVY_TINT,
        )

    target_ys = [SB_MID_CY - 30, SB_MID_CY - 10, SB_MID_CY + 10, SB_MID_CY + 30]
    for dn, ty in zip(d_nodes, target_ys):
        cv.bezier(
            dn["right"], (730, ty),
            color=NAVY, marker="arrow-navy", width=1.65, tension=0.50,
            start_port=True, halo_color=NAVY_TINT,
        )

    cv.bezier((916, SB_MID_CY), (960, SB_MID_CY), color=NAVY, marker="arrow-navy", width=2.0, start_port=True, halo=False)

    # Bottom Dashed Coral Swap Path
    cv.ortho_rounded(
        [(90, 392), (90, 446), (1061, 446), (1061, SB_MID_CY + 51)],
        color=CORAL, marker="arrow-coral", dashed="5,3", width=1.7,
        radius=10, start_port=True, halo=False,
    )
    cv.wire_tag(
        578, 446,
        "Detached Cross-Speaker Swap Path  (0.30 *L*_{D,swap} + 5-Band Tilt + Sub-*f*_{0} Guards)",
        fg=CORAL_DARK, bg=WHITE, border=CORAL_BORDER, font_size=8.8,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_hsvc_training_san.pdf"
    cv.save_pdf(out)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 1: Unified 2x2 HSVC V5 Ecosystem Overview (VC + HSTTS, FT + One-Shot)
# ===========================================================================
def make_fig_ecosystem_overview() -> None:
    W, H = 1220.0, 566.0
    cv = SVGCanvas(W, H, bg=WHITE)

    # Top title pill & wire legend strip (y = 10..33)
    cv.pill_badge(
        14, 10,
        "HSVC V5 Unified 2×2 Architecture",
        subtitle="VC + Multilingual TTS · Fine-Tuned + One-Shot · One Shared Frozen 48 kHz Generator",
        bg=NAVY, fg=WHITE, font_size=9.8, height=22.0, layer="overlays",
    )
    lx, ly = 656.0, 21.0
    legend_items = [
        (0,   NAVY,      "arrow-navy",  "",    "Shared Latent *z*_{c} + Prosody"),
        (178, CORAL,     "arrow-coral", "",    "Fine-Tuned / Base Timbre"),
        (332, CORAL_DARK,"arrow-coral", "5,3", "Zero-Shot RefEnc Sidecar"),
    ]
    for dx, col, mk, dash, lbl in legend_items:
        x0 = lx + dx
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        cv.add(
            "overlays",
            f'<line x1="{x0}" y1="{ly}" x2="{x0 + 18}" y2="{ly}" stroke="{col}" '
            f'stroke-width="1.8" stroke-linecap="round"{dash_attr} marker-end="url(#{mk})"/>',
        )
        cv.add(
            "overlays",
            f'<text x="{x0 + 23}" y="{ly + 3.4}" font-family="{FONT_SANS}" '
            f'font-size="8.6" font-weight="600" fill="{col}">{rich_svg_text(lbl)}</text>',
        )

    # ------------------------------------------------------------------
    # ZONE A (Top-Left): Voice-to-Voice (VC) Frontend
    # ------------------------------------------------------------------
    cv.zone_rect(
        14, 42, 366, 188,
        title="A. Voice Conversion (VC) Frontend",
        subtitle="100 Hz",
        fill=NAVY_TINT, stroke="#BFD7EE", pill_bg=NAVY,
    )
    vc_in = cv.card(
        26, 82, 108, 134,
        title="Source Audio",
        lines=[
            ("16–48 kHz", INK, 9.2, "600"),
            ("Speech & Singing", TEXT_MUTED, 8.6, "500"),
            ("45 Hz HPF +", SLATE_MID, 8.3, "500"),
            ("Auto-SR Detect", TEAL_DARK, 8.4, "600"),
        ],
        accent=SLATE, fill_grad="grad-white", border="#94A3B8", rx=12, title_size=10.5,
    )
    vc_ssl = cv.card(
        160, 82, 206, 60,
        title="SpIn v2 (94.6M) + GRL",
        lines=[
            ("768→256-d *z*_{c} · 451× RT", INK, 8.9, "600"),
            ("Optional FAISS (*ir*=0.30)", SLATE_MID, 8.3, "500"),
        ],
        accent=NAVY, fill_grad="grad-white", border="#8FB6D9", title_size=10.3,
        chip=("50→100 Hz", NAVY_SOFT, NAVY),
    )
    vc_f0 = cv.card(
        160, 156, 206, 60,
        title="Hybrid *f*_{0} & Energy",
        lines=[
            ("RMVPE + SwiftF0 (0.794 F1)", INK, 8.9, "600"),
            ("Active-RMS *f*_{0}, *v*, *E*, *E*_{hf}", TEAL_DARK, 8.4, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7", title_size=10.3,
    )

    # ------------------------------------------------------------------
    # ZONE B (Bottom-Left): Multilingual HSTTS Flow-Matching Frontend
    # ------------------------------------------------------------------
    cv.zone_rect(
        14, 244, 366, 208,
        title="B. HSTTS Flow-Matching Frontend",
        subtitle="30.64M · 9 Langs",
        fill=SLATE_BG, stroke=SLATE_LIGHT, pill_bg=SLATE,
    )
    tts_in = cv.card(
        26, 286, 108, 152,
        title="Input Text",
        lines=[
            ("9 Languages", INK, 9.2, "600"),
            ("eSpeak-IPA", TEXT_MUTED, 8.7, "500"),
            ("Phonemizer", TEXT_MUTED, 8.7, "500"),
            ("+ Speaker / Ref", CORAL_DARK, 8.4, "600"),
            ("Prompt Style", CORAL_DARK, 8.4, "600"),
        ],
        accent=SLATE, fill_grad="grad-white", border="#94A3B8", rx=12, title_size=10.5,
    )
    tts_mas = cv.card(
        160, 286, 206, 66,
        title="Text Enc + MAS Duration",
        lines=[
            ("Monotonic Alignment Search", INK, 8.9, "600"),
            ("Trained Spk / StylePrompt", CORAL_DARK, 8.4, "600"),
        ],
        accent=NAVY, fill_grad="grad-white", border="#B6CCE0", title_size=10.2,
        chip=("50 Hz", SLATE_BG, SLATE),
    )
    tts_cfm = cv.card(
        160, 368, 206, 70,
        title="OT-CFM Velocity Decoder",
        lines=[
            ("8–16 Euler Steps (CFG 1.5)", INK, 8.9, "600"),
            ("Predicts 256-d *z*_{c} + 4 Prosody", NAVY, 8.5, "600"),
            ("+ Optional <1 MB Style LoRA", SLATE_MID, 8.2, "500"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9", title_size=10.2,
        chip=("260-d", WHITE, NAVY),
    )

    # ------------------------------------------------------------------
    # CENTER HUB: Shared Latent Interface (Top) + Dual Conditioning (Bottom)
    # ------------------------------------------------------------------
    shared_hub = cv.card(
        412, 54, 274, 126,
        title="Shared Disentangled Interface",
        lines=[
            ("Content Latent: *z*_{c} ∈ ℝ^{T×256}", NAVY, 9.4, "700"),
            ("Prosody: [*f*_{0}, *v*, *E*, *E*_{hf}] → 19-d Frontend", TEAL_DARK, 8.9, "600"),
            ("VC: direct 100 Hz  |  HSTTS: 2× (50→100 Hz)", TEXT_MUTED, 8.4, "500"),
            ("Zero separate vocoder · Shared frozen decoder", SLATE_MID, 8.3, "600"),
        ],
        accent=NAVY, accent_side="top", fill_grad="grad-out", border=NAVY, rx=10,
        title_size=11.0, chip=("Unified", WHITE, NAVY),
    )

    cv.zone_rect(
        412, 198, 274, 254,
        title="C. Dual Conditioning Modes",
        subtitle="FT vs. One-Shot",
        fill=CORAL_TINT, stroke=CORAL_BORDER, pill_bg=CORAL,
    )
    cond_ft = cv.card(
        426, 243, 246, 88,
        title="Mode 1: Base / Fine-Tuned",
        lines=[
            ("597-Spk Pretrain or 13-min FT", INK, 9.0, "600"),
            ("Domain-Invariant Aug + Auto-SR", TEXT_MUTED, 8.5, "500"),
            ("Direct (*g*_{s}, *V*_{s}) Slot Lookup", CORAL_DARK, 8.7, "600"),
        ],
        accent=CORAL, fill_grad="grad-white", border=CORAL_BORDER, title_size=10.4,
        chip=("13 min FT", CORAL_SOFT, CORAL_DARK),
    )
    cond_os = cv.card(
        426, 348, 246, 90,
        title="Mode 2: Zero-Shot / One-Shot",
        lines=[
            ("3–10 s Ref → HSVCReferenceEncoder", INK, 8.8, "600"),
            ("2.64M Sidecar (+ StylePrompt TTS)", TEXT_MUTED, 8.5, "500"),
            ("Predicts (*ĝ*, *V̂*) · Cached 0-ms RT", CORAL_DARK, 8.7, "600"),
        ],
        accent=CORAL_DARK, fill_grad="grad-coral", border=CORAL, title_size=10.3,
        chip=("5.06 MiB", WHITE, CORAL_DARK),
    )

    # ------------------------------------------------------------------
    # ZONE D (Right): One Shared Frozen 48 kHz Causal Generator
    # ------------------------------------------------------------------
    cv.zone_rect(
        720, 42, 486, 410,
        title="D. Shared Frozen HSVC V5 Generator",
        subtitle="21.80M · 41.7 MiB FP16 · 48 kHz",
        fill=TEAL_TINT, stroke="#7BD4C7", pill_bg=TEAL, dashed=True,
    )
    g_bank = cv.card(
        736, 84, 212, 78,
        title="NeuralTimbreBank",
        lines=[
            ("*g*_{s} + 16 Timbre Prototypes *V*_{s}", INK, 8.9, "600"),
            ("4-Head Cross-Attn (FT & 1-Shot)", CORAL_DARK, 8.5, "600"),
        ],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER, title_size=10.4,
    )
    g_bb = cv.card(
        974, 84, 216, 78,
        title="Causal ConvNeXt–FiLM",
        lines=[
            ("8×100 Hz + 4×200 Hz Blocks", INK, 8.9, "600"),
            ("25 ms Lookahead · 1D Mel Prior", NAVY, 8.5, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9", title_size=10.4,
        chip=("100→200 Hz", WHITE, NAVY),
    )
    g_src = cv.card(
        736, 184, 212, 80,
        title="Bandlimited Source",
        lines=[
            ("Aligned + 7-Class Golden Harm.", INK, 8.8, "600"),
            ("+ 3-Ch Glottal Noise (*f*_{0}, *v*, *E*)", TEAL_DARK, 8.5, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#5CC6B8", title_size=10.4,
        chip=("O(*C*)", TEAL_SOFT, TEAL_DARK),
    )
    g_spec = cv.card(
        974, 184, 216, 80,
        title="Causal Spec2D + Min-Phase",
        lines=[
            ("CausalFreqGN (0.00 leak >50 ms)", TEAL_DARK, 8.7, "600"),
            ("256-Band Complex *W*_{min} + Δ*φ*", INK, 8.7, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9", title_size=10.2,
        chip=("≤50 ms", WHITE, NAVY),
    )
    g_istft = cv.card(
        736, 286, 212, 80,
        title="Half-Hop Polar iSTFT",
        lines=[
            ("20 ms Hann · 5 ms Hop · −1.79 dB Comb", INK, 8.5, "600"),
            ("Prefix-Sliced Multi-SR (16–48 kHz)", TEAL_DARK, 8.5, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#5CC6B8", title_size=10.3,
        chip=("Multi-SR", TEAL_SOFT, TEAL_DARK),
    )
    g_out = cv.card(
        974, 286, 216, 80,
        title="Soft Limiter & Silence Gate",
        lines=[
            ("Linear ≤±0.85 (−151.5 dB IMD)", NAVY, 8.7, "700"),
            ("−240.0 dBFS Silence · 48 kHz WAV", TEAL_DARK, 8.6, "600"),
        ],
        accent=NAVY, accent_side="top", fill_grad="grad-out", border=NAVY, title_size=10.2,
        chip=("48 kHz Out", WHITE, NAVY),
    )

    # Bottom runtime guarantee strip inside Zone D (y = 386..436)
    strip_y = 386.0
    cv.add(
        "cards",
        f'<rect x="736" y="{strip_y}" width="454" height="50" rx="8" '
        f'fill="{WHITE}" stroke="#7BD4C7" stroke-width="1.1"/>',
    )
    for div_x in (906, 1054):
        cv.add(
            "cards",
            f'<line x1="{div_x}" y1="{strip_y + 9}" x2="{div_x}" y2="{strip_y + 41}" '
            f'stroke="#E2E8F0" stroke-width="1.0"/>',
        )
    guarantees = [
        (748, "Offline Throughput", "79–133× RT (VC) · 18–22× (TTS)", NAVY),
        (916, "Live 80 ms Streaming", "9.9 ms p50 · 186 MB Gen VRAM", TEAL_DARK),
        (1064, "Causality & Cleanliness", "0.00 Leak >50 ms · −240 dBFS", CORAL_DARK),
    ]
    for gx, gtitle, gsub, gcol in guarantees:
        cv.add(
            "cards",
            f'<text x="{gx}" y="{strip_y + 19}" font-family="{FONT_SANS}" '
            f'font-size="8.8" font-weight="700" fill="{gcol}">{rich_svg_text(gtitle)}</text>',
        )
        cv.add(
            "cards",
            f'<text x="{gx}" y="{strip_y + 36}" font-family="{FONT_SANS}" '
            f'font-size="8.0" font-weight="600" fill="{TEXT_MUTED}">{rich_svg_text(gsub)}</text>',
        )

    # ------------------------------------------------------------------
    # BOTTOM STRIP (y = 468..552): 2x2 Unified Ecosystem Matrix (4 Cards)
    # ------------------------------------------------------------------
    modes = [
        ("1A. Fine-Tuned VC", "SpIn v2 + 13-min FT + Auto-SR", "14.99% ES WER · 0.944 Sg F1 · 41–79× RT", NAVY, "#8FB6D9", "grad-navy"),
        ("1B. One-Shot VC & Vocal-Color", "SpIn v2 + 5.06 MiB RefEncoder", "7.56% EN / 13.58% ES · 0.958 Sg F1 · 73.9×", CORAL, CORAL_BORDER, "grad-coral"),
        ("2A. Native-Voice HSTTS", "30.64M OT-CFM + Frozen FT/Base V5", "0.899 WavLM-SV · 10.1% EN WER · 21.7× RT", TEAL, "#5CC6B8", "grad-teal"),
        ("2B. One-Shot Zero-Shot HSTTS", "HSTTS + StylePrompt + Same RefEnc", "7.75% EN WER (2.79% CER) · 17.8× RT", SLATE, "#94A3B8", "grad-white"),
    ]
    mw = 286.0
    mgap = 16.0
    for idx, (mtitle, msub, mstat, macc, mbdr, mgrad) in enumerate(modes):
        mx = 14.0 + idx * (mw + mgap)
        cv.card(
            mx, 470, mw, 80,
            title=mtitle,
            lines=[
                (msub, TEXT_MUTED, 8.7, "500"),
                (mstat, macc if macc != SLATE else INK, 8.6, "700"),
            ],
            accent=macc, fill_grad=mgrad, border=mbdr, rx=8.5, title_size=10.3,
        )

    # ------------------------------------------------------------------
    # WIRES: Clean Orthogonal & Bezier Routing (Zero Collisions)
    # ------------------------------------------------------------------
    # Zone A internal
    cv.bezier((vc_in["right"][0], 112), vc_ssl["left"], color=NAVY, marker="arrow-navy", width=1.65, halo_color=NAVY_TINT)
    cv.bezier((vc_in["right"][0], 186), vc_f0["left"], color=TEAL_DARK, marker="arrow-teal", width=1.65, halo_color=NAVY_TINT)

    # Zone B internal
    cv.bezier((tts_in["right"][0], 319), tts_mas["left"], color=SLATE, marker="arrow-slate", width=1.65, halo_color=SLATE_BG)
    cv.ortho_rounded([tts_mas["bottom"], tts_cfm["top"]], color=NAVY, marker="arrow-navy", width=1.65, start_port=True, halo=False)

    # Zone A -> Shared Hub
    cv.bezier(vc_ssl["right"], (shared_hub["left"][0], 96), color=NAVY, marker="arrow-navy", width=1.8)
    cv.bezier(vc_f0["right"], (shared_hub["left"][0], 130), color=TEAL_DARK, marker="arrow-teal", width=1.7)

    # Zone B -> Shared Hub (routed cleanly up the corridor x = 394)
    cv.ortho_rounded(
        [tts_cfm["right"], (394, tts_cfm["right"][1]), (394, 156), (shared_hub["left"][0], 156)],
        color=NAVY, marker="arrow-navy", width=1.8, radius=9, start_port=True,
    )

    # Mode 2 (RefEnc) dashed feedback to HSTTS StylePrompt (routed cleanly along y=455? No, horizontal at y=354->319!)
    cv.ortho_rounded(
        [(cond_os["left"][0], 362), (402, 362), (402, 319), tts_mas["right"]],
        color=CORAL_DARK, marker="arrow-coral", dashed="4,3", width=1.55, radius=8, start_port=True,
    )

    # Shared Hub -> Zone D (NeuralTimbreBank & Bandlimited Source) — 3 distinct vertical lanes (696, 704, 712)
    cv.bezier((shared_hub["right"][0], 102), (g_bank["left"][0], 106), color=NAVY, marker="arrow-navy", width=1.85)
    cv.ortho_rounded(
        [(shared_hub["right"][0], 148), (696, 148), (696, 224), g_src["left"]],
        color=TEAL_DARK, marker="arrow-teal", width=1.75, radius=7, start_port=True,
    )

    # Mode 1 & Mode 2 -> NeuralTimbreBank inside Zone D
    cv.ortho_rounded(
        [cond_ft["right"], (704, cond_ft["right"][1]), (704, 130), (g_bank["left"][0], 130)],
        color=CORAL, marker="arrow-coral", width=1.8, radius=7, start_port=True,
    )
    cv.ortho_rounded(
        [cond_os["right"], (712, cond_os["right"][1]), (712, 148), (g_bank["left"][0], 148)],
        color=CORAL_DARK, marker="arrow-coral", dashed="5,3", width=1.75, radius=7, start_port=True,
    )

    # Zone D internal pipeline (crisp grid connections)
    cv.bezier(g_bank["right"], g_bb["left"], color=NAVY, marker="arrow-navy", width=1.75, halo_color=TEAL_TINT)
    cv.ortho_rounded([g_bb["bottom"], g_spec["top"]], color=NAVY, marker="arrow-navy", width=1.75, start_port=True, halo=False)
    cv.bezier(g_src["right"], g_spec["left"], color=TEAL_DARK, marker="arrow-teal", width=1.75, halo_color=TEAL_TINT)
    cv.ortho_rounded([g_src["bottom"], g_istft["top"]], color=TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True, halo=False)
    # Spec2D -> iSTFT (cleanly left of Multi-SR chip)
    cv.ortho_rounded(
        [(g_spec["bottom"][0] - 28, g_spec["bottom"][1]), (g_spec["bottom"][0] - 28, 275), (g_istft["top"][0] + 22, 275), (g_istft["top"][0] + 22, g_istft["top"][1])],
        color=NAVY, marker="arrow-navy", width=1.65, radius=6, start_port=True, halo_color=TEAL_TINT,
    )
    cv.bezier(g_istft["right"], g_out["left"], color=TEAL_DARK, marker="arrow-teal", width=1.9, halo_color=TEAL_TINT)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_hsvc_ecosystem_overview.pdf"
    cv.save_pdf(out)
    print(f"Saved {out}")


def main() -> None:
    make_fig_ecosystem_overview()
    make_fig_architecture()
    make_fig_training_san()


if __name__ == "__main__":
    main()
