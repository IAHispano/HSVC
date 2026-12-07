"""Generate modern pure-vector PDF architecture & training diagrams for HSVC-v4.

Produces:
  1. figures/fig_v4_architecture.pdf  (Fig. 1: HSVC-v4 Generator Architecture)
  2. figures/fig_v4_training_san.pdf  (Fig. 3: Training-Only Glottal Supervision & 12-Head SAN)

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
# FIGURE 1: HSVC-v4 Generator Architecture (Exact Centerline Grid)
# ===========================================================================
def make_fig_architecture() -> None:
    W, H = 1188.0, 452.0
    cv = SVGCanvas(W, H, bg=WHITE)

    # Exact shared vertical row centerlines across all 5 columns!
    R1_CY = 96.0
    R2_CY = 208.0
    R3_CY = 334.0

    # Helper to center a card vertically on cy
    def c_y(cy: float, h: float) -> float:
        return cy - h / 2.0

    # ------------------------------------------------------------------
    # 3 Strictly Disjoint Stage Zones
    # ------------------------------------------------------------------
    cv.zone_rect(
        186, 12, 206, 372,
        title="I. Conditioning",
        subtitle="45 Hz-aligned",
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
        title="III. LinearFIRVocoder",
        subtitle="6.89M · Triton Fused FIR · Multi-SR 32–48 kHz · 53.5 ms Gen. Reach",
        fill=TEAL_TINT, stroke="#7BD4C7", pill_bg=TEAL, dashed=True,
    )

    # ------------------------------------------------------------------
    # Compact Legend Strip inside Top-Right of Stage III
    # ------------------------------------------------------------------
    lx, ly = 698, 27
    legend_items = [
        (0,   SLATE,     "arrow-slate", "",    "Latent / Control"),
        (118, CORAL,     "arrow-coral", "5,3", "Speaker FiLM *g*_{s}"),
        (246, TEAL_DARK, "arrow-teal",  "",    "Time-Domain DSP"),
        (372, TEAL_DARK, "arrow-teal",  "2,3", "Env. Bound"),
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

    # ------------------------------------------------------------------
    # Column 1: External Inputs (Exact Centerlines R1, R2, R3)
    # ------------------------------------------------------------------
    n_cv = cv.card(
        14, c_y(R1_CY, 74), 144, 74,
        title="ContentVec",
        lines=[
            ("*C* ∈ ℝ^{T×768}", TEXT_MUTED, 9.5, "600"),
            ("100 Hz embeddings", SLATE_MID, 8.8, "500"),
        ],
        accent=SLATE, fill_grad="grad-white", border="#94A3B8", rx=14,
    )
    n_spk = cv.card(
        14, c_y(R2_CY, 74), 144, 74,
        title="Target Speaker *s*",
        lines=[
            ("Learned ID or Ref", CORAL_DARK, 9.3, "600"),
            ("597-spk / zero-shot", SLATE_MID, 8.8, "500"),
        ],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER, rx=14,
    )
    n_pros = cv.card(
        14, c_y(R3_CY, 74), 144, 74,
        title="45 Hz HPF Controls",
        lines=[
            ("*f*_{0}, *v*, *E*, *E*_{hf}, *a*, *η*", TEXT_MUTED, 9.5, "600"),
            ("100 Hz prosody + glottal", SLATE_MID, 8.7, "500"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7", rx=14,
    )

    # ------------------------------------------------------------------
    # Column 2: Stage I Conditioning (Exact Centerlines R1, R2, R3)
    # ------------------------------------------------------------------
    n_bneck = cv.card(
        200, c_y(R1_CY, 74), 178, 74,
        title="GRL Bottleneck",
        lines=[
            ("768 → 256 → 384", INK, 9.7, "600"),
            ("Shared w/ HSTTS", SLATE_MID, 8.9, "500"),
        ],
        accent=NAVY, fill_grad="grad-white", border="#B6CCE0",
    )
    n_tbank = cv.card(
        200, c_y(R2_CY, 74), 178, 74,
        title="Timbre Bank",
        lines=[
            ("*g*_{s} + 16 Prototypes", INK, 9.6, "600"),
            ("4-Head Cross-Attn", CORAL_DARK, 8.9, "600"),
        ],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER,
    )
    n_pfront = cv.card(
        200, c_y(R3_CY, 74), 178, 74,
        title="19-d + 2-d Glottal",
        lines=[
            ("Fourier *F*_{0}, *E*, *a*, *η*", INK, 9.6, "600"),
            ("Zero-Init Glottal Proj.", TEAL_DARK, 8.9, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#94D3C8",
    )

    # ------------------------------------------------------------------
    # Column 3: Stage II Backbone + Stage III Bandlimited Source
    # ------------------------------------------------------------------
    n_enc = cv.card(
        442, c_y(R1_CY, 78), 192, 78,
        title="100 Hz ConvNeXt",
        lines=[
            ("8 Blocks (*k*=7, FiLM)", INK, 9.5, "600"),
            ("20 ms Right Context", NAVY, 9.0, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9",
        chip=("100 Hz", WHITE, NAVY),
    )
    n_ctrl = cv.card(
        442, c_y(R2_CY, 78), 192, 78,
        title="800 Hz Ctrl Refiner",
        lines=[
            ("Catmull–Rom + 4 Blocks", INK, 9.4, "600"),
            ("1.25 ms Lookahead · No 2D GN", NAVY, 8.8, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9",
        chip=("800 Hz", WHITE, NAVY),
    )
    n_exc = cv.card(
        442, c_y(R3_CY, 78), 192, 78,
        title="Bandlimited Source",
        lines=[
            ("Aligned + 32-Class Drift", INK, 9.4, "600"),
            ("+ 6-Harm. Glottal Noise", TEAL_DARK, 9.0, "600"),
        ],
        accent=TEAL, fill_grad="grad-teal", border="#5CC6B8",
        chip=("O(*C*)", TEAL_SOFT, TEAL_DARK),
    )

    # ------------------------------------------------------------------
    # Column 4: Stage III Parallel Synthesis Banks (Exact R1, R2, R3!)
    # ------------------------------------------------------------------
    n_pfir = cv.card(
        708, c_y(R1_CY, 78), 212, 78,
        title="Harmonic FIR Bank",
        lines=[
            ("102 Bands → Min-Phase + Turn", INK, 9.3, "500"),
            ("1,104-Tap Triton FIR (2 ch)", TEAL_DARK, 9.1, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#5CC6B8",
        chip=("800 Hz", TEAL_SOFT, TEAL_DARK),
    )
    n_nfir = cv.card(
        708, c_y(R2_CY, 78), 212, 78,
        title="Glottal Noise FIR Bank",
        lines=[
            ("58 Bands → 280-Tap Triton FIR", INK, 9.3, "500"),
            ("13 ch → −65 dB Sub-*f*_{0} HP", TEAL_DARK, 9.1, "600"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#5CC6B8",
        chip=("1,600 Hz", TEAL_SOFT, TEAL_DARK),
    )
    n_gabor = cv.card(
        708, c_y(R3_CY, 78), 212, 78,
        title="Gabor-Atom Residual",
        lines=[
            ("5 Blocks (320-d) → 104 Bands", INK, 9.3, "500"),
            ("Bounded ≤ 0.75×(P+N), Detrend", TEAL_DARK, 8.9, "600"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9",
        chip=("800 Hz", WHITE, NAVY),
    )

    # ------------------------------------------------------------------
    # Column 5: Centered Linear Sum Node (+) & Soft Limiter Card
    # ------------------------------------------------------------------
    sum_cx, sum_cy = 974.0, R2_CY
    cv.add(
        "cards",
        f'<circle cx="{sum_cx + 0.8}" cy="{sum_cy + 2.0}" r="16.5" fill="#0F172A" opacity="0.06"/>',
    )
    cv.add(
        "cards",
        f'<circle cx="{sum_cx}" cy="{sum_cy}" r="16.5" fill="{WHITE}" '
        f'stroke="{TEAL_DARK}" stroke-width="2.0"/>',
    )
    # Mathematically centered "+" cross (pure vector lines = pixel-perfect centering!)
    cv.add(
        "cards",
        f'<line x1="{sum_cx - 6.0}" y1="{sum_cy}" x2="{sum_cx + 6.0}" y2="{sum_cy}" '
        f'stroke="{TEAL_DARK}" stroke-width="2.3" stroke-linecap="round"/>'
        f'<line x1="{sum_cx}" y1="{sum_cy - 6.0}" x2="{sum_cx}" y2="{sum_cy + 6.0}" '
        f'stroke="{TEAL_DARK}" stroke-width="2.3" stroke-linecap="round"/>',
    )

    # Soft Limiter & Gate Card centered exactly on R2_CY
    ox, ow, oh = 1014.0, 148.0, 174.0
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
        f'font-size="8.9" font-weight="600" fill="{TEAL_DARK}">Digital Zero &lt; −82 dB</text>',
    )

    gx, gy = cx_out, oy + 112.0
    gw, gh = 112.0, 56.0
    cv.add(
        "cards",
        f'<rect x="{gx - gw/2:.1f}" y="{gy - gh/2:.1f}" width="{gw}" height="{gh}" '
        f'rx="6" fill="{WHITE}" stroke="#CBD5E1" stroke-width="0.9"/>',
    )
    cv.add(
        "cards",
        f'<rect x="{gx - 28:.1f}" y="{gy - 22:.1f}" width="56" height="44" '
        f'fill="{TEAL_SOFT}" opacity="0.95"/>',
    )
    cv.add(
        "cards",
        f'<line x1="{gx - 48}" y1="{gy}" x2="{gx + 48}" y2="{gy}" stroke="#CBD5E1" stroke-width="0.8"/>'
        f'<line x1="{gx}" y1="{gy - 22}" x2="{gx}" y2="{gy + 22}" stroke="#CBD5E1" stroke-width="0.8"/>'
        f'<line x1="{gx - 28}" y1="{gy - 22}" x2="{gx - 28}" y2="{gy + 22}" stroke="#7BD4C7" stroke-width="0.85" stroke-dasharray="2.5,2"/>'
        f'<line x1="{gx + 28}" y1="{gy - 22}" x2="{gx + 28}" y2="{gy + 22}" stroke="#7BD4C7" stroke-width="0.85" stroke-dasharray="2.5,2"/>',
    )
    cv.add(
        "cards",
        f'<path d="M {gx - 46:.1f} {gy + 20:.1f} C {gx - 38:.1f} {gy + 19.5:.1f}, {gx - 33:.1f} {gy + 18.0:.1f}, {gx - 28:.1f} {gy + 15.5:.1f}" '
        f'fill="none" stroke="{NAVY}" stroke-width="1.7" stroke-linecap="round"/>'
        f'<line x1="{gx - 28:.1f}" y1="{gy + 15.5:.1f}" x2="{gx + 28:.1f}" y2="{gy - 15.5:.1f}" '
        f'stroke="{TEAL_DARK}" stroke-width="2.1" stroke-linecap="round"/>'
        f'<path d="M {gx + 28:.1f} {gy - 15.5:.1f} C {gx + 33:.1f} {gy - 18.0:.1f}, {gx + 38:.1f} {gy - 19.5:.1f}, {gx + 46:.1f} {gy - 20:.1f}" '
        f'fill="none" stroke="{NAVY}" stroke-width="1.7" stroke-linecap="round"/>',
    )
    cv.add(
        "cards",
        f'<text x="{gx}" y="{gy - 30.0}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="8.0" font-weight="700" fill="{TEAL_DARK}">±0.85 linear pass-through</text>',
    )
    cv.pill_badge(
        cx_out, oy + 148, "48 kHz Audio Out",
        bg=NAVY, fg=WHITE, font_size=8.7, height=18.5, anchor="middle", layer="cards",
    )

    # ==================================================================
    # PIXEL-CENTERED CONNECTIONS
    # ==================================================================
    # 1. Inputs -> Stage I (dead-level centerlines!)
    cv.bezier((158, R1_CY), (198, R1_CY), color=SLATE, marker="arrow-slate", start_port=True)
    cv.bezier((158, R2_CY), (198, R2_CY), color=CORAL, marker="arrow-coral", dashed="5,3", start_port=True)
    cv.bezier((158, R3_CY), (198, R3_CY), color=TEAL_DARK, marker="arrow-teal", start_port=True)

    # 2. Stage I -> Stage II & Bandlimited Source (dead-level primary paths!)
    cv.bezier((378, R1_CY - 12), (440, R1_CY - 12), color=SLATE, marker="arrow-slate", start_port=True)
    cv.bezier((378, R3_CY + 10), (440, R3_CY + 10), color=TEAL_DARK, marker="arrow-teal", start_port=True)
    cv.wire_tag(409, R3_CY + 25, "*f*_{0}, *v*, *g*_{sil}", fg=TEAL_DARK, bg=WHITE, font_size=8.2)

    # 19-d + 2-d Glottal -> ConvNeXt & Ctrl Refiner (background smooth S-curves into symmetric lower ports)
    cv.bezier(
        (378, R3_CY - 12), (440, R2_CY + 16),
        color=SLATE, marker="arrow-slate", width=1.6, tension=0.52,
        start_port=True, layer="wires_back",
    )
    cv.bezier(
        (378, R3_CY - 20), (440, R1_CY + 16),
        color=SLATE, marker="arrow-slate", width=1.5, tension=0.56,
        start_port=False, layer="wires_back",
    )

    # Timbre Bank -> Speaker FiLM g_s (dead-level center arrow to Ctrl Refiner + smooth upper curve + clean corridor to Gabor!)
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
        [(378, R2_CY + 14), (404, R2_CY + 14), (404, 269), (660, 269), (660, R3_CY - 16), (706, R3_CY - 16)],
        color=CORAL, marker="arrow-coral", dashed="5,3", width=1.65,
        radius=9.0, start_port=True,
    )
    cv.wire_tag(538, 269, "Speaker FiLM *g*_{s}", fg=CORAL_DARK, bg=WHITE, border=CORAL_BORDER, font_size=8.4)

    # 3. Stage II internal: dead-centered vertical arrow (x = 442 + 192/2 = 538.0)
    cv.ortho_rounded(
        [(538, R1_CY + 39), (538, R2_CY - 41)],
        color=NAVY, marker="arrow-navy", width=1.9, start_port=True, halo=False,
    )

    # 4. Stage II -> Stage III: SYMMETRICAL 3-WAY BEZIER FAN from 800 Hz Ctrl Refiner (dead-level center!)
    cv.bezier((634, R2_CY - 12), (706, R1_CY - 12), color=SLATE, marker="arrow-slate", width=1.75, tension=0.50, start_port=True)
    cv.bezier((634, R2_CY),      (706, R2_CY),      color=SLATE, marker="arrow-slate", width=1.75, start_port=True)
    cv.bezier((634, R2_CY + 12), (706, R3_CY),      color=SLATE, marker="arrow-slate", width=1.75, tension=0.50, start_port=True)

    # 5. Bandlimited Source -> 3 Synthesis Banks (sweeping teal DSP curves into exact symmetric lower ports!)
    cv.bezier(
        (634, R3_CY - 14), (706, R1_CY + 14),
        color=TEAL_DARK, marker="arrow-teal", width=1.75, tension=0.52,
        start_port=True, halo_color=TEAL_TINT,
    )
    cv.bezier(
        (634, R3_CY), (706, R2_CY + 16),
        color=TEAL_DARK, marker="arrow-teal", width=1.75, tension=0.50,
        start_port=True, halo_color=TEAL_TINT,
    )
    cv.bezier(
        (634, R3_CY + 16), (706, R3_CY + 16),
        color=TEAL_DARK, marker="arrow-teal", width=1.75,
        start_port=True, halo_color=TEAL_TINT,
    )

    # 6. 3 Synthesis Banks -> Linear Sum Node (+) with DEAD-PERPENDICULAR arrowheads!
    cv.bezier(
        (920, R1_CY), (sum_cx, sum_cy - 18.5),
        color=TEAL_DARK, marker="arrow-teal", width=1.85,
        c0=(974, R1_CY), c1=(974, sum_cy - 54), start_port=True, halo_color=TEAL_TINT,
    )
    cv.bezier(
        (920, R2_CY), (sum_cx - 18.5, sum_cy),
        color=TEAL_DARK, marker="arrow-teal", width=1.85,
        start_port=True, halo_color=TEAL_TINT,
    )
    cv.bezier(
        (920, R3_CY), (sum_cx, sum_cy + 18.5),
        color=TEAL_DARK, marker="arrow-teal", width=1.85,
        c0=(974, R3_CY), c1=(974, sum_cy + 54), start_port=True, halo_color=TEAL_TINT,
    )

    cv.wire_tag(954, R1_CY - 14, "wav_{harm}",  fg=TEAL_DARK, bg=TEAL_TINT, font_size=8.4)
    cv.wire_tag(954, R2_CY - 16, "wav_{noise}", fg=TEAL_DARK, bg=TEAL_TINT, font_size=8.4)
    cv.wire_tag(954, R3_CY + 15, "wav_{res}",   fg=TEAL_DARK, bg=TEAL_TINT, font_size=8.4)

    # Sum (+) -> Soft Limiter & Gate (dead-level center!)
    cv.bezier(
        (sum_cx + 16.5, sum_cy), (ox - 2.0, sum_cy),
        color=NAVY, marker="arrow-navy", width=2.1, start_port=False, halo=False,
    )

    # 7. Dotted Envelope Bound feedback (Harmonic + Noise -> Gabor Residual top port)
    cv.ortho_rounded(
        [(920, R1_CY + 18), (934, R1_CY + 18), (934, 269), (828, 269), (828, R3_CY - 41)],
        color=TEAL_DARK, marker="arrow-teal", dashed="2.5,3", width=1.55,
        radius=9.0, start_port=True, halo_color=TEAL_TINT,
    )
    cv.ortho_rounded(
        [(920, R2_CY + 18), (934, R2_CY + 18)],
        color=TEAL_DARK, marker="", dashed="2.5,3", width=1.55,
        start_port=True, halo=False,
    )
    cv.junction(934, R2_CY + 18, color=TEAL_DARK, r=3.0)
    cv.wire_tag(884, 269, "Env. Bound", fg=TEAL_DARK, bg=TEAL_TINT, border="#7BD4C7", font_size=8.3)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_v4_architecture.pdf"
    cv.save_pdf(out)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 3: Training-Only Glottal Supervision & 12-Head SAN Discriminator
# ===========================================================================
def make_fig_training_san() -> None:
    W, H = 1188.0, 468.0
    cv = SVGCanvas(W, H, bg=WHITE)

    # Exact mathematical centerlines
    SA_R1_CY = 88.0     # PhaseAlignedSpec & HarmonicPeakValley
    SA_R2_CY = 162.0    # GlottalCycleEnv & SubbandEnvelope
    SA_MID_CY = 125.0   # Phase Lock & Generator Loss L_G,self center
    SB_MID_CY = 338.0   # 4 Discriminator rows + 12x SANConv2d + BigVSAN center!

    def c_y(cy: float, h: float) -> float:
        return cy - h / 2.0

    # ------------------------------------------------------------------
    # Two Clean Horizontal Zones (Stage A Top, Stage B Bottom)
    # ------------------------------------------------------------------
    cv.zone_rect(
        204, 10, 970, 210,
        title="A. Training-Only Phase-Locked Glottal Supervision",
        subtitle="Zero Inference Operations",
        fill=TEAL_TINT, stroke="#7BD4C7", pill_bg=TEAL, dashed=True,
    )
    cv.zone_rect(
        204, 232, 970, 196,
        title="B. 5.06M 12-Head MultiDomainSANDiscriminator",
        subtitle="Parallel 4-Domain Branches · 54% Smaller than v3 LS-GAN",
        fill=NAVY_TINT, stroke="#BFD7EE", pill_bg=NAVY, dashed=False,
    )

    # ------------------------------------------------------------------
    # Column 1: Training Signals (aligned directly to Phase Lock upper port!)
    # ------------------------------------------------------------------
    n_ref = cv.card(
        14, c_y(SA_MID_CY - 16, 68), 152, 68,
        title="Reference Audio *y*",
        lines=[
            ("48 kHz · 800 ms crop", TEXT_MUTED, 9.2, "500"),
            ("Ground-truth target", SLATE_MID, 8.6, "500"),
        ],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7", rx=13,
    )
    n_gen = cv.card(
        14, c_y(226.0, 68), 152, 68,
        title="Generator Output *ŷ*",
        lines=[
            ("wav_{harm} + noise + res", NAVY, 9.0, "600"),
            ("Differentiable FIR path", SLATE_MID, 8.6, "500"),
        ],
        accent=NAVY, fill_grad="grad-navy", border="#8FB6D9", rx=13,
    )
    n_swap = cv.card(
        14, c_y(354.0, 76), 152, 76,
        title="Cross-Speaker Swap",
        lines=[
            ("Every 2nd step (>4k)", CORAL_DARK, 9.0, "600"),
            ("SpecAug Critic + CV Hinge", SLATE_MID, 8.5, "500"),
        ],
        accent=CORAL, fill_grad="grad-coral", border=CORAL_BORDER, rx=13,
    )

    # ------------------------------------------------------------------
    # Stage A: Phase Lock + 4 Glottal Losses + Generator Loss Summary
    # ------------------------------------------------------------------
    n_plock = cv.card(
        226, c_y(SA_MID_CY, 94), 174, 94,
        title="Phase Lock (I/Q)",
        lines=[
            ("*z* = *w*_{40ms} ∗ (*y* · *e*^{−j2πτ})", INK, 9.1, "600"),
            ("*τ*_{align}[*n*] ∈ [0, 1)", TEAL_DARK, 9.3, "700"),
            ("Locks *f*_{0} phase strictly", SLATE_MID, 8.5, "500"),
        ],
        accent=TEAL, fill_grad="grad-teal", border="#5CC6B8",
    )

    n_l1 = cv.card(
        444, c_y(SA_R1_CY, 54), 212, 54,
        title="PhaseAlignedSpec",
        lines=[("Complex STFT ≤ 2.8 kHz, *p*=0.3", TEXT_MUTED, 8.9, "500")],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7",
        chip=("w = 200", TEAL_SOFT, TEAL_DARK), title_size=10.6,
    )
    n_l2 = cv.card(
        444, c_y(SA_R2_CY, 54), 212, 54,
        title="GlottalCycleEnv",
        lines=[("6 Fourier harm. along *τ*_{align}", TEXT_MUTED, 8.9, "500")],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7",
        chip=("w = 30", TEAL_SOFT, TEAL_DARK), title_size=10.6,
    )

    n_l3 = cv.card(
        704, c_y(SA_R1_CY, 54), 212, 54,
        title="HarmonicPeakValley",
        lines=[("12 bands (0–22.8 kHz) contrast", TEXT_MUTED, 8.9, "500")],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7",
        chip=("w = 10", TEAL_SOFT, TEAL_DARK), title_size=10.6,
    )
    n_l4 = cv.card(
        704, c_y(SA_R2_CY, 54), 212, 54,
        title="SubbandEnvelope",
        lines=[("0–1.5 kHz Hilbert (3–16 kHz)", TEXT_MUTED, 8.9, "500")],
        accent=TEAL, fill_grad="grad-white", border="#7BD4C7",
        chip=("w = 1", TEAL_SOFT, TEAL_DARK), title_size=10.6,
    )

    n_lg = cv.card(
        962, c_y(SA_MID_CY, 134), 198, 134,
        title="Generator Loss *L*_{G,self}",
        lines=[
            ("4-Scale Mel (32) + Mag/SC", INK, 9.1, "600"),
            ("Delta + RMS + Silence (35)", TEXT_MUTED, 8.9, "500"),
            ("+ 4 Glottal Losses", TEAL_DARK, 9.0, "700"),
            ("+ Sub-*f*_{0} + GRL + Spk", SLATE_MID, 8.8, "500"),
        ],
        accent=SLATE, fill_grad="grad-slate", border="#94A3B8",
    )

    # ------------------------------------------------------------------
    # Stage B: 4 Parallel Domain Rows centered EXACTLY on SB_MID_CY = 338.0
    # Centers: 282.5, 319.5, 356.5, 393.5 -> exact midpoint = 338.0!
    # ------------------------------------------------------------------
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

    n_san = cv.card(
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

    n_sanloss = cv.card(
        962, c_y(SB_MID_CY, 98), 198, 98,
        title="BigVSAN + Rel. FM",
        lines=[
            ("4.0 *L*_{gen}^{SAN} + 3.0 *L*_{fm}^{rel}", INK, 9.2, "600"),
            ("Normalized softplus^{2} D loss", TEXT_MUTED, 8.7, "500"),
            ("+ Detached Swap-D (0.30)", CORAL_DARK, 9.0, "700"),
        ],
        accent=NAVY, fill_grad="grad-out", border=NAVY,
    )

    # ==================================================================
    # PIXEL-CENTERED CONNECTIONS (Zero Double-Stacked Rails!)
    # ==================================================================
    # Reference y -> Phase Lock (DEAD STRAIGHT HORIZONTAL!)
    cv.bezier((166, SA_MID_CY - 16), (224, SA_MID_CY - 16), color=TEAL_DARK, marker="arrow-teal", width=1.75, start_port=True)

    # Generator ŷ -> Phase Lock lower port + Stage A bypass + Stage B 4-way prism
    cv.ortho_rounded(
        [(166, 226), (186, 226), (186, SA_MID_CY + 16), (224, SA_MID_CY + 16)],
        color=SLATE, marker="arrow-slate", width=1.75, radius=8, start_port=True,
    )
    cv.junction(186, 226, color=SLATE, r=3.2)

    # Phase Lock -> 2 Phase-Locked Losses (exact symmetrical Bezier fan!)
    cv.bezier((400, SA_MID_CY - 12), (442, SA_R1_CY), color=TEAL_DARK, marker="arrow-teal", width=1.75, tension=0.48, start_port=True, halo_color=TEAL_TINT)
    cv.bezier((400, SA_MID_CY + 12), (442, SA_R2_CY), color=TEAL_DARK, marker="arrow-teal", width=1.75, tension=0.48, start_port=True, halo_color=TEAL_TINT)

    # SINGLE clean bottom rail in Stage A (y = 205) for (y, ŷ) -> HarmonicPeakValley & SubbandEnvelope
    cv.ortho_rounded(
        [(186, 205), (810, 205), (810, SA_R2_CY + 29)],
        color=TEAL_DARK, marker="arrow-teal", width=1.55, radius=8, halo=False,
    )
    cv.junction(186, 205, color=TEAL_DARK, r=3.0)
    cv.ortho_rounded(
        [(682, 205), (682, SA_R1_CY), (702, SA_R1_CY)],
        color=TEAL_DARK, marker="arrow-teal", width=1.55, radius=8, halo_color=TEAL_TINT,
    )
    cv.junction(682, 205, color=TEAL_DARK, r=3.0)

    # Clean non-overlapping collector paths -> Generator Loss L_G,self (evenly spaced ports: 82, 108, 134, 160!)
    # l1 hops cleanly along TOP rail (y = 42)
    cv.ortho_rounded(
        [(656, SA_R1_CY), (670, SA_R1_CY), (670, 42), (934, 42), (934, 83), (960, 83)],
        color=TEAL_DARK, marker="arrow-teal", width=1.55, radius=8, start_port=True, halo_color=TEAL_TINT,
    )
    # l2 glides cleanly through the OPEN CENTER CORRIDOR (y = 125) between l3 and l4 -> ZERO bottom crowding!
    cv.ortho_rounded(
        [(656, SA_R2_CY), (670, SA_R2_CY), (670, SA_MID_CY), (960, SA_MID_CY)],
        color=TEAL_DARK, marker="arrow-teal", width=1.55, radius=8, start_port=True, halo_color=TEAL_TINT,
    )
    # l3 & l4 smooth Bezier curves into symmetrical upper/lower ports!
    cv.bezier((916, SA_R1_CY), (960, 104), color=TEAL_DARK, marker="arrow-teal", width=1.65, tension=0.48, start_port=True, halo_color=TEAL_TINT)
    cv.bezier((916, SA_R2_CY), (960, 148), color=TEAL_DARK, marker="arrow-teal", width=1.65, tension=0.48, start_port=True, halo_color=TEAL_TINT)

    # Stage B: Exact-centered 4-way optical prism Bezier fan into 4 Parallel Discriminator Branches!
    cv.ortho_rounded([(186, 226), (186, SB_MID_CY), (214, SB_MID_CY)], color=NAVY, marker="", width=1.8, radius=8, halo=False)
    cv.junction(214, SB_MID_CY, color=NAVY, r=3.3)
    for dn in d_nodes:
        cv.bezier(
            (214, SB_MID_CY), (dn["left"][0] - 2.0, dn["left"][1]),
            color=NAVY, marker="arrow-navy", width=1.65, tension=0.52,
            start_port=False, halo_color=NAVY_TINT,
        )

    # 4 Parallel Discriminator Branches -> Symmetrically spaced ports across 12× SANConv2d (308, 328, 348, 368)!
    target_ys = [SB_MID_CY - 30, SB_MID_CY - 10, SB_MID_CY + 10, SB_MID_CY + 30]
    for dn, ty in zip(d_nodes, target_ys):
        cv.bezier(
            dn["right"], (730, ty),
            color=NAVY, marker="arrow-navy", width=1.65, tension=0.50,
            start_port=True, halo_color=NAVY_TINT,
        )

    # 12× SANConv2d -> BigVSAN + Rel. FM (dead-level center!)
    cv.bezier((916, SB_MID_CY), (960, SB_MID_CY), color=NAVY, marker="arrow-navy", width=2.0, start_port=True, halo=False)

    # Bottom Dashed Coral Swap Path -> Dead-center bottom port of BigVSAN + Rel. FM!
    cv.ortho_rounded(
        [(90, 392), (90, 446), (1061, 446), (1061, SB_MID_CY + 51)],
        color=CORAL, marker="arrow-coral", dashed="5,3", width=1.7,
        radius=10, start_port=True, halo=False,
    )
    cv.wire_tag(
        578, 446,
        "Detached Cross-Speaker Swap Path  (0.30 *L*_{D,swap} + 5-Band Tilt Guards)",
        fg=CORAL_DARK, bg=WHITE, border=CORAL_BORDER, font_size=8.8,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_v4_training_san.pdf"
    cv.save_pdf(out)
    print(f"Saved {out}")


def main() -> None:
    make_fig_architecture()
    make_fig_training_san()


if __name__ == "__main__":
    main()
