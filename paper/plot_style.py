"""Unified modern publication visual style for all HSVC paper figures.

Synced 1:1 with diagram_kit.py (Inter typography, Okabe-Ito-aligned Navy/Teal/Coral
palette, subtle rounded panel cards with pure-vector elevation, pill panel letters,
and native sizing for arxiv.sty's 6.5 in textwidth).
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Colorblind-safe publication palette (synced with diagram_kit.py & main.tex)
# ---------------------------------------------------------------------------
C_NAVY = "#1B4F72"        # Primary HSVC / Speech / Harmonic / Post-HPF
C_TEAL = "#0E8A7D"        # HSVC-v4 / Triton / Causal / Balanced / Gain
C_TEAL_DK = "#0B6E64"     # Deep teal for high-contrast text/arrows
C_CORAL = "#D95F02"       # Accent / Singing / Drift / Stream / Contrast
C_SKY = "#2E86C1"         # Secondary blue
C_PURPLE = "#7C3AED"      # Muted royal violet
C_GOLD = "#C88A14"        # Rich ochre
C_SLATE = "#475569"       # Neutral baseline / Zero-phase / Reference
C_SLATE_LT = "#94A3B8"    # Muted reference / Pre-HPF dot / Hairline
C_INK = "#0F172A"         # Crisp near-black text
C_SPINE = "#334155"       # Dark slate axes spines
C_GRID = "#E2E8F0"        # Subtle hairline grid
C_ZEBRA = "#F4F8FC"       # Soft cool alternating tint
C_CARD_BG = "#FAFBFD"     # Subtle modern card surface
C_CARD_EDGE = "#D8E2EE"   # Crisp hairline card border

# Soft pastel badge fills
BG_TEAL = "#ECFDF5"
BG_BLUE = "#EFF6FF"
BG_CORAL = "#FFF7ED"
BG_SLATE = "#F1F5F9"


def apply_paper_style() -> None:
    """Apply consistent Inter / modern publication rcParams across all data plots."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.7,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.titlepad": 9.0,
        "axes.titlecolor": C_INK,
        "axes.labelsize": 8.3,
        "axes.labelweight": "normal",
        "axes.labelcolor": C_INK,
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": C_GRID,
        "grid.alpha": 0.85,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.15,
        "figure.facecolor": "white",
        "axes.facecolor": "none",
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def pill(
    ax,
    x: float,
    y: float,
    text: str,
    color: str = C_TEAL_DK,
    bg: str = BG_TEAL,
    ha: str = "center",
    va: str = "center",
    fontsize: float = 7.0,
    transform=None,
    bold: bool = True,
    alpha: float = 0.97,
    zorder: int = 10,
):
    """Render a crisp rounded callout pill badge matching diagram_kit.py."""
    kw = dict(
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        fontweight="bold" if bold else "normal",
        bbox=dict(
            boxstyle="round,pad=0.25,rounding_size=0.38",
            facecolor=bg,
            edgecolor=color,
            linewidth=0.7,
            alpha=alpha,
        ),
        zorder=zorder,
    )
    if transform is not None:
        kw["transform"] = transform
    return ax.text(x, y, text, **kw)


def panel_header(
    ax,
    letter: str,
    title: str,
    accent: str = C_NAVY,
    y: float = 1.07,
    x_offset: float = 0.0,
    fontsize: float = 9.0,
) -> None:
    """Clean bold Inter panel title; centered to exact card bounds inside add_panel_cards."""
    txt = ax.text(
        0.5, y, title,
        transform=ax.transAxes,
        ha="center", va="bottom",
        fontsize=fontsize, fontweight="bold", color=C_INK,
        zorder=12,
    )
    ax._card_title = txt


def style_axes_clean(ax, grid_axis: str = "both") -> None:
    """Apply despined axes with selective subtle hairlines on transparent card backdrop."""
    ax.set_facecolor("none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.set_axisbelow(True)
    if grid_axis == "none":
        ax.grid(False)
    elif grid_axis == "x":
        ax.grid(axis="x", visible=True, color=C_GRID, linewidth=0.6, linestyle="-")
        ax.grid(axis="y", visible=False)
    elif grid_axis == "y":
        ax.grid(axis="y", visible=True, color=C_GRID, linewidth=0.6, linestyle="-")
        ax.grid(axis="x", visible=False)
    else:
        ax.grid(axis="both", visible=True, color=C_GRID, linewidth=0.6, linestyle="-")


def add_panel_cards(
    fig,
    groups: list[list],
    accents: list[str] | None = None,
    pad_left: float = 0.011,
    pad_right: float = 0.013,
    pad_bottom: float = 0.024,
    pad_top: float = 0.024,
    min_gap: float = 0.014,
) -> None:
    """Wrap each panel (or subgridspec group of axes) in an aligned modern rounded card.

    All cards in the row share identical top/bottom bounds for crisp grid alignment,
    and horizontal borders are auto-clamped so neighboring cards never touch.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()

    raw_boxes: list[list[float]] = []
    for ax_list in groups:
        if not isinstance(ax_list, (list, tuple)):
            ax_list = [ax_list]
        x0s, y0s, x1s, y1s = [], [], [], []
        for ax in ax_list:
            bb = ax.get_tightbbox(renderer)
            p0 = inv.transform((bb.x0, bb.y0))
            p1 = inv.transform((bb.x1, bb.y1))
            x0s.append(p0[0])
            y0s.append(p0[1])
            x1s.append(p1[0])
            y1s.append(p1[1])
        raw_boxes.append([
            min(x0s) - pad_left,
            min(y0s) - pad_bottom,
            max(x1s) + pad_right,
            max(y1s) + pad_top,
        ])

    # Unify top & bottom card edges across all panels in the row
    global_y0 = min(b[1] for b in raw_boxes)
    global_y1 = max(b[3] for b in raw_boxes)
    for b in raw_boxes:
        b[1] = global_y0
        b[3] = global_y1

    # Ensure crisp gutter between adjacent cards
    for i in range(len(raw_boxes) - 1):
        right_edge = raw_boxes[i][2]
        next_left = raw_boxes[i + 1][0]
        if next_left - right_edge < min_gap:
            mid = 0.5 * (right_edge + next_left)
            raw_boxes[i][2] = mid - min_gap / 2.0
            raw_boxes[i + 1][0] = mid + min_gap / 2.0

    # Center each panel's title dead-on the exact horizontal center of its card!
    for idx, (ax_list, (x0, y0, x1, y1)) in enumerate(zip(groups, raw_boxes)):
        if not isinstance(ax_list, (list, tuple)):
            ax_list = [ax_list]
        card_cx = 0.5 * (x0 + x1)
        for ax in ax_list:
            txt = getattr(ax, "_card_title", None)
            if txt is not None:
                # Preserve exact vertical figure y of the title, move x to exact card center
                disp = txt.get_transform().transform(txt.get_position())
                fig_xy = inv.transform(disp)
                txt.set_transform(fig.transFigure)
                txt.set_position((card_cx, fig_xy[1]))
                txt.set_ha("center")

    for idx, (x0, y0, x1, y1) in enumerate(raw_boxes):
        w = x1 - x0
        h = y1 - y0

        # Pure-vector soft card shadow
        shadow = mpatches.FancyBboxPatch(
            (x0 + 0.0018, y0 - 0.006), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            transform=fig.transFigure,
            facecolor="#0F172A", edgecolor="none", alpha=0.036,
            zorder=-20, clip_on=False,
        )
        fig.patches.append(shadow)

        # Card body
        card = mpatches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            transform=fig.transFigure,
            facecolor=C_CARD_BG, edgecolor=C_CARD_EDGE, linewidth=0.95,
            zorder=-19, clip_on=False,
        )
        fig.patches.append(card)

        # Crisp top semantic accent hairline inside card
        accent = accents[idx] if accents and idx < len(accents) else C_NAVY
        bar = mpatches.FancyBboxPatch(
            (x0 + 0.012, y1 - 0.0068), max(0.01, w - 0.024), 0.0060,
            boxstyle="round,pad=0.0,rounding_size=0.0025",
            transform=fig.transFigure,
            facecolor=accent, edgecolor="none", alpha=0.88,
            zorder=-18, clip_on=False,
        )
        fig.patches.append(bar)
