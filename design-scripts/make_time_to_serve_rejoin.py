# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone slide: overall recovery time including rank/node rejoin pauses.

Leaves deck.pptx, wideep-ft-final.pptx, talk.py, and figs/time_to_serve.py untouched.

Usage: PYTHONPATH=/tmp/pptx_env /usr/bin/python3.12 -W ignore make_time_to_serve_rejoin.py
"""
from pathlib import Path
import struct
import sys
import types

try:
    import pymupdf  # noqa: F401
except ModuleNotFoundError:
    _fitz = types.ModuleType("pymupdf")
    _fitz.Pixmap = lambda p: types.SimpleNamespace(
        width=struct.unpack(">II", open(p, "rb").read(24)[16:24])[0],
        height=struct.unpack(">II", open(p, "rb").read(24)[16:24])[1],
    )
    sys.modules["pymupdf"] = _fitz

try:
    import resvg_py  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resvg_py"] = types.ModuleType("resvg_py")

SLIDES_DIR = Path(__file__).resolve().parent
DESIGN_DIR = SLIDES_DIR.parent
sys.path.insert(0, str(SLIDES_DIR))
sys.path.insert(0, str(DESIGN_DIR))

from PIL import Image, ImageDraw, ImageFont
from pptx.util import Inches

import build
from svg_charts import (
    AXIS,
    GRAY_RAMP,
    GREEN,
    GRID,
    INK,
    L,
    MODEL_SHORT,
    MODELS,
    MUTED,
    N_BAR,
    TICK,
    W,
    WHITE,
    ZERO,
    final_first_token,
    rejoin_phases,
    replacement_parts,
    restart_parts,
)

OUT_DIR = DESIGN_DIR.parent / "slides"
OUT_PPTX = OUT_DIR / "time_to_serve_with_rejoin.pptx"
OUT_PNG = OUT_DIR / "time_to_serve_with_rejoin.png"
FIG_PNG = build.CACHE / "time_to_serve_with_rejoin_fig.png"

FONT_DIR = SLIDES_DIR / "fonts"
F_REG = str(FONT_DIR / "NVIDIASans-Regular.ttf")
F_MED = str(FONT_DIR / "NVIDIASans-Medium.ttf")
F_BOLD = str(FONT_DIR / "NVIDIASans-Bold.ttf")
F_MONO = str(FONT_DIR / "RobotoMono-Regular.ttf")

HEAD, KEY, LABEL = 20.0, 20.0, 18.0
TICKS = (0, 2, 4, 6)
SLIVER = 4.5
ROWS = (
    ("crash", "Rank crash"),
    ("node", "Node-process loss"),
    ("rejoin_crash", "Rank rejoin"),
    ("rejoin_node", "Node rejoin"),
    ("replacement", "Replacement startup"),
    ("restart", "Full restart"),
)

NOTES = [
    "Headline recovery times on 16 GB200 GPUs (EPLB off, 32 req/GPU): failover serves the next token in 1.6 to 3.0 seconds for both a rank crash and a node-process loss.",
    "Bringing a replacement back pauses serving for only 0.3 to 0.6 seconds at the step boundary (up to 1.4 s with online EPLB, shown next).",
    "Replacement startup takes ~4 minutes, completely off the serving path while survivors keep serving.",
    "With fault tolerance off, a full restart takes ~4 minutes with the entire deployment down.",
    build.EXTRA,
    "Sources (all verified, EPLB off, 32 req/GPU, n=3): failover_phases_final.csv (R1 2.2/3.0 s; M3.1 1.6/1.8 s), rejoin_phases_final_cells.csv (R1 0.31/0.63 s; M3.1 0.52/0.64 s), replacement_startup_phases.csv (R1 4.4 min; M3.1 3.8 min), r1/m31_local_restart_phases.csv (R1 4.0 min; M3.1 3.9 min).",
    "Replacement startup skips pass-1 warmup/CUDA-graph capture (~63 s saved on R1), but single-rank checkpoint prefetch from Lustre currently takes longer than 4-rank parallel prefetch on an idle node.",
]


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def draw_rounded_right_bar(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    w: float,
    h: float,
    rx: float,
    fill: str,
    outline: str | None = None,
    sw: float = 0.0,
) -> None:
    """Draw a horizontal bar with flat left edge and rounded right corners."""
    x1 = x0 + w
    y1 = y0 + h
    r = min(rx, w / 2.0, h / 2.0)
    fill_c = hex_rgb(fill)
    if r <= 1.0:
        draw.rectangle([x0, y0, x1, y1], fill=fill_c)
    else:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=fill_c)
        # Flatten the left edge
        draw.rectangle([x0, y0, x0 + r, y1], fill=fill_c)
    if outline and sw > 0:
        out_c = hex_rgb(outline)
        # Draw border with flat left edge
        draw.rounded_rectangle([x0, y0, x1, y1], radius=r, outline=out_c, width=max(1, round(sw)))
        # Clean flat left cap
        draw.rectangle([x0, y0, x0 + r, y1], fill=fill_c)
        draw.line([x0, y0, x0 + r, y0], fill=out_c, width=max(1, round(sw)))
        draw.line([x0, y1, x0 + r, y1], fill=out_c, width=max(1, round(sw)))
        draw.line([x0, y0, x0, y1], fill=out_c, width=max(1, round(sw)))


def draw_text_halo(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
    anchor: str = "lm",
    halo_px: int = 0,
) -> None:
    if halo_px > 0:
        draw.text(
            pos,
            text,
            font=font,
            fill=hex_rgb(fill),
            anchor=anchor,
            stroke_width=halo_px,
            stroke_fill=hex_rgb(WHITE),
        )
    else:
        draw.text(pos, text, font=font, fill=hex_rgb(fill), anchor=anchor)


def render_chart_png(out_path: Path, scale: float = 4.0) -> tuple[int, int]:
    """Render the 6-row chart at `scale` x supersampling with real NVIDIA Sans."""
    bar_h, pitch, group_gap = 34.0, 48.0, 26.0
    head_y = 24.0
    y0 = 78.0
    ys = (
        y0,
        y0 + pitch,
        y0 + 2 * pitch + group_gap,
        y0 + 3 * pitch + group_gap,
        y0 + 4 * pitch + 2 * group_gap,
        y0 + 5 * pitch + 2 * group_gap,
    )
    y_top = ys[0] - bar_h / 2 - 8.0
    y_axis = ys[-1] + bar_h / 2 + 12.0
    H_SVG = int(y_axis + 68)

    # Measure max row label width with actual NVIDIA Sans Regular
    f_label = ImageFont.truetype(F_REG, round(LABEL * scale))
    f_head = ImageFont.truetype(F_MED, round(HEAD * scale))
    f_key = ImageFont.truetype(F_BOLD, round(KEY * scale))
    f_val_med = ImageFont.truetype(F_MED, round(LABEL * scale))
    f_tick = ImageFont.truetype(F_MONO, round(16.0 * scale))

    max_lab_w = max(f_label.getlength(lab) / scale for _, lab in ROWS)
    x_first = L + max_lab_w + 26.0
    span, panel_gap = 216.0, 50.0
    # Ensure right-side label fits inside W
    W_SVG = max(W, int(x_first + 2 * span + panel_gap + 42))
    panels = [(model, x_first + i * (span + panel_gap)) for i, (model, _, _) in enumerate(MODELS)]

    img = Image.new("RGB", (round(W_SVG * scale), round(H_SVG * scale)), hex_rgb(WHITE))
    draw = ImageDraw.Draw(img)
    S = lambda v: v * scale

    # Left row labels
    for (kind, lab), yy in zip(ROWS, ys):
        col = MUTED if kind == "replacement" else INK
        draw.text((S(L), S(yy)), lab, font=f_label, fill=hex_rgb(col), anchor="lm")

    # Subtle group separators in the label margin / across panels? Keep pure Apple-clean like original: whitespace only!
    for model, x0 in panels:
        x1 = x0 + span
        sc = lambda m, x0=x0: x0 + span * m / TICKS[-1]

        draw.text((S(x0), S(head_y)), MODEL_SHORT[model], font=f_head, fill=hex_rgb(INK), anchor="lm")

        # Vertical grid lines
        for t in TICKS[1:]:
            draw.line([S(sc(t)), S(y_top), S(sc(t)), S(y_axis)], fill=hex_rgb(GRID), width=max(1, round(S(1.0))))

        secs = dict(final_first_token(model))
        secs["rejoin_crash"] = rejoin_phases(model, "crash", "none")[1]
        secs["rejoin_node"] = rejoin_phases(model, "node", "none")[1]
        rep_fill, rep_stroke = GRAY_RAMP[0] if isinstance(GRAY_RAMP[0], tuple) else (GRAY_RAMP[0], "#A1A1AA")
        rst_fill, rst_stroke = N_BAR if isinstance(N_BAR, tuple) else (N_BAR, "#71717A")
        minutes = {
            "replacement": (sum(replacement_parts(model)) / 60.0, rep_fill, MUTED, rep_stroke),
            "restart": (sum(restart_parts(model)) / 60.0, rst_fill, INK, rst_stroke),
        }

        for (kind, _), yy in zip(ROWS, ys):
            top = yy - bar_h / 2
            if kind in secs:
                w = max(SLIVER, sc(secs[kind] / 60.0) - x0)
                draw_rounded_right_bar(draw, S(x0), S(top), S(w), S(bar_h), S(1.5), GREEN)
                draw_text_halo(
                    draw,
                    (S(x0 + w + 10), S(yy)),
                    f"{secs[kind]:.1f} s",
                    f_key,
                    GREEN,
                    anchor="lm",
                    halo_px=max(1, round(S(2.2))),
                )
            else:
                val, fill, ink, stroke = minutes[kind]
                w = sc(val) - x0
                draw_rounded_right_bar(
                    draw, S(x0), S(top), S(w), S(bar_h), S(5.0), fill, outline=stroke, sw=S(1.4)
                )
                draw_text_halo(
                    draw,
                    (S(x0 + w + 10), S(yy)),
                    f"{val:.1f} min",
                    f_val_med,
                    ink,
                    anchor="lm",
                    halo_px=max(1, round(S(2.2))),
                )

        # Horizontal axis + ticks
        draw.line([S(x0), S(y_axis), S(x1), S(y_axis)], fill=hex_rgb(AXIS), width=max(1, round(S(1.2))))
        for t in TICKS:
            tx = sc(t)
            draw.line([S(tx), S(y_axis), S(tx), S(y_axis + 5)], fill=hex_rgb(AXIS), width=max(1, round(S(1.2))))
            draw.text((S(tx), S(y_axis + 20)), str(t), font=f_tick, fill=hex_rgb(TICK), anchor="mm")
        # Zero baseline
        draw.line([S(x0), S(y_top), S(x0), S(y_axis)], fill=hex_rgb(ZERO), width=max(1, round(S(1.2))))

    mid = (panels[0][1] + panels[-1][1] + span) / 2
    draw.text((S(mid), S(y_axis + 50)), "Duration (minutes)", font=f_label, fill=hex_rgb(MUTED), anchor="mm")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return img.size


def main() -> None:
    render_chart_png(FIG_PNG, scale=4.0)

    # Build standalone 1-slide PPTX on the exact NVIDIA template
    deck = build.Deck()
    s = deck.blank()
    pix = build.fitz.Pixmap(str(FIG_PNG))
    aspect = pix.width / pix.height
    top = build.SAFE_TOP
    w = build.CONTENT_W
    h = w / aspect
    if h > build.BODY_BOTTOM - top:
        h = build.BODY_BOTTOM - top
        w = h * aspect
    y = deck.body_y(h, False)
    x = (build.SLIDE_W - w) / 2
    s.shapes.add_picture(str(FIG_PNG), Inches(x), Inches(y), Inches(w), Inches(h))
    build.set_notes(s, NOTES)
    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    deck.prs.save(str(OUT_PPTX))
    print(f"wrote {OUT_PPTX}")

    # Render crisp 1920x1080 slide preview PNG
    W_PX, H_PX = 1920, 1080
    slide_img = Image.new("RGB", (W_PX, H_PX), hex_rgb(WHITE))
    fig_img = Image.open(FIG_PNG)
    fw = round(w / build.SLIDE_W * W_PX)
    fh = round(h / build.SLIDE_H * H_PX)
    fx = round(x / build.SLIDE_W * W_PX)
    fy = round(y / build.SLIDE_H * H_PX)
    fig_resized = fig_img.resize((fw, fh), Image.Resampling.LANCZOS)
    slide_img.paste(fig_resized, (fx, fy))
    slide_img.save(OUT_PNG)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
