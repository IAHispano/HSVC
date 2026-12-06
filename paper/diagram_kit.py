"""Modern programmatic SVG -> pure-vector PDF diagram toolkit for HSVC paper figures.

Uses Inter / GeistMono typography, pure-vector layered card elevation, exact Pango
text-width-calibrated pills, rich math sub/superscripts and italics, smooth cubic
Bezier connections with white-halo crossing separation, and crisp port sockets.
Compiles SVG to pure resolution-independent PDF via rsvg-convert.
"""

from __future__ import annotations

import html
import math
import re
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# Unified Modern Palette (synced with plot_style.py & main.tex)
# ---------------------------------------------------------------------------
INK = "#0F172A"
TEXT_MUTED = "#475569"
TEXT_SUB = "#64748B"

NAVY = "#1B4F72"
NAVY_SOFT = "#EFF6FF"
NAVY_TINT = "#F4F8FC"
NAVY_BORDER = "#93C5FD"

TEAL = "#0E8A7D"
TEAL_DARK = "#0B6E64"
TEAL_SOFT = "#ECFDF5"
TEAL_TINT = "#F2FBF9"
TEAL_BORDER = "#5EEAD4"

CORAL = "#D95F02"
CORAL_DARK = "#B44B00"
CORAL_SOFT = "#FFF7ED"
CORAL_TINT = "#FFFBF5"
CORAL_BORDER = "#FDBA74"

SLATE = "#334155"
SLATE_MID = "#64748B"
SLATE_LIGHT = "#CBD5E1"
SLATE_BG = "#F8FAFC"
WHITE = "#FFFFFF"

FONT_SANS = "Inter, DejaVu Sans, sans-serif"
FONT_MONO = "GeistMono NF, DejaVu Sans Mono, monospace"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def rich_svg_text(text: str) -> str:
    """Convert _{sub}, ^{sup}, and *italic* markup into crisp Pango/Cairo SVG tspans."""
    pattern = re.compile(r"([_^])\{([^}]+)\}|\*([^*]+)\*")
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            out.append(esc(text[pos : m.start()]))
        if m.group(1) == "_":
            inner = esc(m.group(2))
            out.append(
                f'<tspan dy="2.5" font-size="73%">{inner}</tspan>'
                f'<tspan dy="-2.5" font-size="100%">&#8203;</tspan>'
            )
        elif m.group(1) == "^":
            inner = esc(m.group(2))
            out.append(
                f'<tspan dy="-3.1" font-size="73%">{inner}</tspan>'
                f'<tspan dy="3.1" font-size="100%">&#8203;</tspan>'
            )
        else:
            inner = esc(m.group(3))
            out.append(f'<tspan font-style="italic">{inner}</tspan>')
        pos = m.end()
    if pos < len(text):
        out.append(esc(text[pos:]))
    return "".join(out)


def measure_text_px(text: str, font_size: float, bold: bool = False) -> float:
    """Calibrated visual width estimator for Inter at given font_size."""
    # Strip markup to get visual glyphs and sub/sup scaling
    sub_scale = 0.72
    total = 0.0
    pattern = re.compile(r"([_^])\{([^}]+)\}|\*([^*]+)\*")
    pos = 0

    def _w(s: str, scale: float) -> float:
        acc = 0.0
        for ch in s:
            if ch in "ilI1.,|:;'!·[]()":
                acc += 0.29
            elif ch in "fjtfr ":
                acc += 0.36
            elif ch in "mwMW@":
                acc += 0.80
            elif ch.isupper():
                acc += 0.72
            else:
                acc += 0.56
        return acc * font_size * scale * (1.04 if bold else 1.00)

    for m in pattern.finditer(text):
        if m.start() > pos:
            total += _w(text[pos : m.start()], 1.0)
        if m.group(1):
            total += _w(m.group(2), sub_scale)
        else:
            total += _w(m.group(3), 1.0)
        pos = m.end()
    if pos < len(text):
        total += _w(text[pos:], 1.0)
    return total


class SVGCanvas:
    """Clean layered SVG builder producing pure-vector PDFs via rsvg-convert."""

    def __init__(self, width: float, height: float, bg: str = WHITE):
        self.w = width
        self.h = height
        self.bg = bg
        self.defs: list[str] = []
        self.layers: dict[str, list[str]] = {
            "zones": [],
            "wires_back": [],
            "wires": [],
            "cards": [],
            "ports": [],
            "overlays": [],
        }
        self._init_defs()

    def _init_defs(self) -> None:
        # Symmetrical tapered arrowheads centered precisely on refY=5.0
        markers = [
            ("arrow-slate", SLATE),
            ("arrow-navy", NAVY),
            ("arrow-teal", TEAL_DARK),
            ("arrow-coral", CORAL),
            ("arrow-muted", SLATE_MID),
        ]
        for mid, col in markers:
            self.defs.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5.0" '
                f'markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">'
                f'<path d="M 0.8 1.5 L 9.2 5.0 L 0.8 8.5 Q 2.7 5.0 0.8 1.5 Z" fill="{col}"/>'
                f"</marker>"
            )

        grads = [
            ("grad-white", "#FFFFFF", "#FBFDFF"),
            ("grad-navy", "#F7FAFE", "#EDF4FB"),
            ("grad-teal", "#F4FCF9", "#E9F8F3"),
            ("grad-coral", "#FFFBF5", "#FFF3E4"),
            ("grad-out", "#F0F7FC", "#E3EFF8"),
            ("grad-slate", "#FFFFFF", "#F8FAFC"),
        ]
        for gid, c0, c1 in grads:
            self.defs.append(
                f'<linearGradient id="{gid}" x1="0%" y1="0%" x2="0%" y2="100%">'
                f'<stop offset="0%" stop-color="{c0}"/>'
                f'<stop offset="100%" stop-color="{c1}"/>'
                f"</linearGradient>"
            )

    def add(self, layer: str, elem: str) -> None:
        self.layers[layer].append(elem)

    # ------------------------------------------------------------------
    # Containers & Stage Zones
    # ------------------------------------------------------------------
    def zone_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        fill: str = SLATE_BG,
        stroke: str = SLATE_LIGHT,
        pill_bg: str = SLATE,
        dashed: bool = False,
        title_pos: str = "top",
    ) -> None:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.add(
            "zones",
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash}/>',
        )
        px = x + 12
        py = y + 10 if title_pos == "top" else y + h - 31
        self.pill_badge(
            px, py, title, bg=pill_bg, fg=WHITE,
            subtitle=subtitle, anchor="start", layer="zones",
        )

    def zone_path(
        self,
        d: str,
        pill_x: float,
        pill_y: float,
        title: str,
        subtitle: str = "",
        fill: str = TEAL_TINT,
        stroke: str = "#7BD4C7",
        pill_bg: str = TEAL,
        dashed: bool = True,
    ) -> None:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.add(
            "zones",
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="1.25"{dash}/>',
        )
        self.pill_badge(
            pill_x, pill_y, title, bg=pill_bg, fg=WHITE,
            subtitle=subtitle, anchor="start", layer="zones",
        )

    def pill_badge(
        self,
        x: float,
        y: float,
        text: str,
        bg: str = NAVY,
        fg: str = WHITE,
        stroke: str = "none",
        font_size: float = 10.0,
        height: float = 21.0,
        subtitle: str = "",
        anchor: str = "start",
        layer: str = "overlays",
    ) -> None:
        pad_x = 10.0
        w_title = measure_text_px(text, font_size, bold=True)
        est_w = w_title + 2 * pad_x
        if subtitle:
            w_sub = measure_text_px(subtitle, font_size - 1.1, bold=False)
            est_w += 18.0 + w_sub
        rx = x if anchor == "start" else (x - est_w if anchor == "end" else x - est_w / 2.0)
        stroke_attr = f' stroke="{stroke}" stroke-width="0.9"' if stroke != "none" else ""
        self.add(
            layer,
            f'<rect x="{rx:.1f}" y="{y:.1f}" width="{est_w:.1f}" height="{height:.1f}" '
            f'rx="6" fill="{bg}"{stroke_attr}/>',
        )
        tx = rx + pad_x
        ty = y + height * 0.68
        if subtitle:
            self.add(
                layer,
                f'<text x="{tx:.1f}" y="{ty:.1f}" font-family="{FONT_SANS}" '
                f'font-size="{font_size:.1f}" font-weight="700" fill="{fg}">'
                f"{rich_svg_text(text)}"
                f'<tspan dx="6" font-weight="400" opacity="0.58" font-size="{font_size - 0.8:.1f}">|</tspan>'
                f'<tspan dx="6" font-weight="500" opacity="0.92" '
                f'font-size="{font_size - 1.1:.1f}">{rich_svg_text(subtitle)}</tspan></text>',
            )
        else:
            tx_c = rx + est_w / 2.0
            self.add(
                layer,
                f'<text x="{tx_c:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
                f'font-size="{font_size:.1f}" font-weight="700" fill="{fg}">'
                f"{rich_svg_text(text)}</text>",
            )

    # ------------------------------------------------------------------
    # Modern Elevated Cards
    # ------------------------------------------------------------------
    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[tuple[str, str, float, str]] | None = None,
        accent: str = NAVY,
        fill_grad: str = "grad-white",
        border: str = "#CBD5E1",
        rx: float = 8.5,
        chip: tuple[str, str, str] | None = None,
        accent_side: str = "left",
        center: bool = True,
        title_size: float = 11.2,
        title_color: str = INK,
    ) -> dict[str, tuple[float, float]]:
        # Pure-vector 2-layer soft shadow
        self.add(
            "cards",
            f'<rect x="{x + 1.0:.1f}" y="{y + 2.5:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="#0F172A" opacity="0.042"/>',
        )
        self.add(
            "cards",
            f'<rect x="{x + 0.4:.1f}" y="{y + 1.2:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="#0F172A" opacity="0.058"/>',
        )
        self.add(
            "cards",
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="url(#{fill_grad})" stroke="{border}" stroke-width="1.25"/>',
        )
        if accent and accent_side == "left":
            self.add(
                "cards",
                f'<rect x="{x + 1.5:.1f}" y="{y + 6.5:.1f}" width="3.3" '
                f'height="{max(4.0, h - 13.0):.1f}" rx="1.65" fill="{accent}"/>',
            )
        elif accent and accent_side == "top":
            self.add(
                "cards",
                f'<rect x="{x + 7.5:.1f}" y="{y + 1.5:.1f}" width="{max(4.0, w - 15.0):.1f}" '
                f'height="3.2" rx="1.6" fill="{accent}"/>',
            )

        sub_lines = lines or []
        line_h = 13.6
        total_h = title_size + len(sub_lines) * line_h
        y0 = y + (h - total_h) / 2.0 + title_size * 0.86
        if chip:
            y0 += 2.2

        tx = x + w / 2.0 + (2.0 if accent_side == "left" and accent else 0.0) if center else (x + 13.0)
        ta = "middle" if center else "start"

        self.add(
            "cards",
            f'<text x="{tx:.1f}" y="{y0:.1f}" text-anchor="{ta}" '
            f'font-family="{FONT_SANS}" font-size="{title_size:.1f}" font-weight="700" '
            f'fill="{title_color}">{rich_svg_text(title)}</text>',
        )
        for i, (txt, col, fsz, weight) in enumerate(sub_lines):
            ly = y0 + (i + 1) * line_h
            self.add(
                "cards",
                f'<text x="{tx:.1f}" y="{ly:.1f}" text-anchor="{ta}" '
                f'font-family="{FONT_SANS}" font-size="{fsz:.1f}" font-weight="{weight}" '
                f'fill="{col}">{rich_svg_text(txt)}</text>',
            )

        if chip:
            ctext, cbg, cfg = chip
            cw = measure_text_px(ctext, 8.6, bold=True) + 12.0
            ch = 15.5
            cx = x + w - cw - 6.0
            cy = y - ch * 0.48
            self.add(
                "overlays",
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
                f'rx="4.5" fill="{cbg}" stroke="{cfg}" stroke-width="0.85"/>',
            )
            self.add(
                "overlays",
                f'<text x="{cx + cw / 2.0:.1f}" y="{cy + 10.9:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="8.6" font-weight="700" '
                f'fill="{cfg}">{rich_svg_text(ctext)}</text>',
            )

        return {
            "left": (x, y + h / 2.0),
            "right": (x + w, y + h / 2.0),
            "top": (x + w / 2.0, y),
            "bottom": (x + w / 2.0, y + h),
            "center": (x + w / 2.0, y + h / 2.0),
            "box": (x, y, w, h),
        }

    def row_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        left_bold: str,
        middle_text: str,
        right_badge: str,
        accent: str = NAVY,
        border: str = "#BFDBFE",
        badge_bg: str = NAVY_SOFT,
        badge_fg: str = NAVY,
    ) -> dict[str, tuple[float, float]]:
        self.add(
            "cards",
            f'<rect x="{x + 0.8:.1f}" y="{y + 2.0:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="7" fill="#0F172A" opacity="0.042"/>',
        )
        self.add(
            "cards",
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="7" fill="url(#grad-white)" stroke="{border}" stroke-width="1.15"/>',
        )
        self.add(
            "cards",
            f'<rect x="{x + 1.4:.1f}" y="{y + 5.0:.1f}" width="3.2" '
            f'height="{h - 10.0:.1f}" rx="1.6" fill="{accent}"/>',
        )
        cy = y + h * 0.63
        self.add(
            "cards",
            f'<text x="{x + 13:.1f}" y="{cy:.1f}" font-family="{FONT_SANS}" '
            f'font-size="10.6" font-weight="700" fill="{INK}">{rich_svg_text(left_bold)}</text>',
        )
        self.add(
            "cards",
            f'<text x="{x + 150:.1f}" y="{cy:.1f}" font-family="{FONT_SANS}" '
            f'font-size="9.5" font-weight="500" fill="{TEXT_MUTED}">{rich_svg_text(middle_text)}</text>',
        )
        bw = measure_text_px(right_badge, 8.9, bold=True) + 14.0
        bh = 18.0
        bx = x + w - bw - 8.0
        by = y + (h - bh) / 2.0
        self.add(
            "cards",
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="5" fill="{badge_bg}"/>',
        )
        self.add(
            "cards",
            f'<text x="{bx + bw / 2.0:.1f}" y="{by + 12.3:.1f}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="8.9" font-weight="700" '
            f'fill="{badge_fg}">{rich_svg_text(right_badge)}</text>',
        )
        return {
            "left": (x, y + h / 2.0),
            "right": (x + w, y + h / 2.0),
            "top": (x + w / 2.0, y),
            "bottom": (x + w / 2.0, y + h),
        }

    # ------------------------------------------------------------------
    # Modern Smooth Connectors with White Halo Crossing Separation
    # ------------------------------------------------------------------
    def port(self, x: float, y: float, color: str = SLATE, r: float = 3.0) -> None:
        self.add(
            "ports",
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{WHITE}" '
            f'stroke="{color}" stroke-width="1.6"/>',
        )

    def junction(self, x: float, y: float, color: str = SLATE, r: float = 3.2) -> None:
        self.add(
            "ports",
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{color}" '
            f'stroke="{WHITE}" stroke-width="1.2"/>',
        )

    def bezier(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        color: str = SLATE,
        marker: str = "arrow-slate",
        width: float = 1.75,
        dashed: str = "",
        tension: float = 0.48,
        halo: bool = True,
        halo_color: str = WHITE,
        start_port: bool = True,
        layer: str = "wires",
        c0: tuple[float, float] | None = None,
        c1: tuple[float, float] | None = None,
    ) -> None:
        x0, y0 = p0
        x1, y1 = p1
        if c0 is None or c1 is None:
            dx = (x1 - x0) * tension
            if abs(dx) < 22:
                dx = math.copysign(22, x1 - x0) if x1 != x0 else 22
            c0 = (x0 + dx, y0)
            c1 = (x1 - dx, y1)
        d = f"M {x0:.1f} {y0:.1f} C {c0[0]:.1f} {c0[1]:.1f}, {c1[0]:.1f} {c1[1]:.1f}, {x1:.1f} {y1:.1f}"
        self._stroke_path(d, color, marker, width, dashed, halo, halo_color, layer)
        if start_port:
            self.port(x0, y0, color=color, r=2.9)

    def ortho_rounded(
        self,
        pts: list[tuple[float, float]],
        color: str = SLATE,
        marker: str = "arrow-slate",
        width: float = 1.75,
        radius: float = 10.0,
        dashed: str = "",
        halo: bool = True,
        halo_color: str = WHITE,
        start_port: bool = False,
        layer: str = "wires",
    ) -> None:
        assert len(pts) >= 2
        segs = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for i in range(1, len(pts) - 1):
            px, py = pts[i - 1]
            cx, cy = pts[i]
            nx, ny = pts[i + 1]
            v1x, v1y = cx - px, cy - py
            v2x, v2y = nx - cx, ny - cy
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            r = min(radius, l1 / 2.2, l2 / 2.2)
            if r > 0.5 and l1 > 0 and l2 > 0:
                ax, ay = cx - v1x / l1 * r, cy - v1y / l1 * r
                bx, by = cx + v2x / l2 * r, cy + v2y / l2 * r
                segs.append(f"L {ax:.1f} {ay:.1f} Q {cx:.1f} {cy:.1f} {bx:.1f} {by:.1f}")
            else:
                segs.append(f"L {cx:.1f} {cy:.1f}")
        segs.append(f"L {pts[-1][0]:.1f} {pts[-1][1]:.1f}")
        d = " ".join(segs)
        self._stroke_path(d, color, marker, width, dashed, halo, halo_color, layer)
        if start_port:
            self.port(pts[0][0], pts[0][1], color=color, r=2.9)

    def _stroke_path(
        self,
        d: str,
        color: str,
        marker: str,
        width: float,
        dashed: str,
        halo: bool,
        halo_color: str,
        layer: str,
    ) -> None:
        if halo:
            self.add(
                layer,
                f'<path d="{d}" fill="none" stroke="{halo_color}" '
                f'stroke-width="{width + 3.4:.2f}" stroke-linecap="round" '
                f'stroke-linejoin="round" opacity="0.93"/>',
            )
        dash_attr = f' stroke-dasharray="{dashed}"' if dashed else ""
        mk_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            layer,
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash_attr}{mk_attr}/>',
        )

    def wire_tag(
        self,
        x: float,
        y: float,
        text: str,
        fg: str = SLATE,
        bg: str = WHITE,
        border: str = "none",
        font_size: float = 8.7,
        bold: bool = True,
    ) -> None:
        tw = measure_text_px(text, font_size, bold=bold) + 12.0
        th = 16.5
        b_attr = f' stroke="{border}" stroke-width="0.75"' if border != "none" else ""
        self.add(
            "overlays",
            f'<rect x="{x - tw / 2.0:.1f}" y="{y - th / 2.0:.1f}" width="{tw:.1f}" height="{th:.1f}" '
            f'rx="4.5" fill="{bg}"{b_attr}/>',
        )
        fw = "700" if bold else "500"
        self.add(
            "overlays",
            f'<text x="{x:.1f}" y="{y + 3.1:.1f}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="{font_size:.1f}" font-weight="{fw}" '
            f'fill="{fg}">{rich_svg_text(text)}</text>',
        )

    def render_svg(self) -> str:
        body_parts = []
        for lname in ("zones", "wires_back", "wires", "cards", "ports", "overlays"):
            if self.layers[lname]:
                body_parts.append(
                    f'  <g id="{lname}">\n    ' + "\n    ".join(self.layers[lname]) + "\n  </g>"
                )
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n'
            f'  <defs>\n    ' + "\n    ".join(self.defs) + "\n  </defs>\n"
            f'  <rect width="100%" height="100%" fill="{self.bg}"/>\n'
            + "\n".join(body_parts)
            + "\n</svg>\n"
        )

    def save_pdf(self, pdf_path: Path, svg_path: Path | None = None) -> None:
        svg_text = self.render_svg()
        tmp_svg = svg_path or pdf_path.with_suffix(".svg")
        tmp_svg.write_text(svg_text, encoding="utf-8")
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(tmp_svg)],
            check=True,
        )
        if svg_path is None:
            tmp_svg.unlink(missing_ok=True)
