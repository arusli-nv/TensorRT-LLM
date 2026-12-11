# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone slide: Where replacement startup goes (Full restart vs Rank replacement).

Exact 1:1 phase breakdown of the Full restart vs Rank replacement bars from Slide 1,
built with svg_charts.Svg and build.svg_to_png so it matches
'Where failover time goes' and 'Where the rejoin pause goes' pixel-for-pixel.
Leaves deck.pptx, wideep-ft-final.pptx, and talk.py untouched.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_where_startup_goes.py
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

SLIDES_DIR = Path(__file__).resolve().parent
DESIGN_DIR = SLIDES_DIR.parent
sys.path.insert(0, str(SLIDES_DIR))
sys.path.insert(0, str(DESIGN_DIR))

from PIL import Image, ImageDraw, ImageFont
from pptx.util import Inches

import build
import svg_charts as sc

OUT_DIR = DESIGN_DIR.parent / "slides"
FONTS_DIR = SLIDES_DIR / "fonts"

TITLE = "Where replacement startup goes"

# Exact 3-shade ramp used by fig_rejoin_phases in svg_charts.py
COLORS = (sc.GRAY_RAMP[0], sc.GRAY_RAMP[2], sc.GRAY_RAMP[3])
LABELS = ["Relaunch", "Load weights", "KV cache and CUDA graphs"]

NOTES = [
    "Zooming into the two ~4-minute startup bars from the overview slide — full restart versus rank replacement — shows why they land at nearly the same total.",
    "Relaunch is ~2.5x faster (18-19 s vs 48 s) because only the local node supervisor launches the replacement, with no cluster-wide Slurm/MPI teardown.",
    "KV cache and CUDA graphs are 25-43% faster (84 s vs 112 s on DeepSeek-R1; 81 s vs 141 s on MiniMax) because replay skips the pass-1 KV-cache profiling pass.",
    "What offsets both wins is loading weights from Lustre (162 s vs 77 s on R1; 129 s vs 48 s on MiniMax): on a full restart, 4 idle processes per node stripe checkpoint prefetch into page cache in parallel, whereas a single replacement prefetches alone while 3 peers serve.",
    "Because replacement startup runs completely off the serving path it causes zero downtime — and streaming weights from survivors over NVLink instead of Lustre is a clear next step to cut it sharply.",
    build.EXTRA,
    "Node replacement (4 ranks on one node, EPLB off): DeepSeek-R1 242 s (20 + 127 + 95 s); MiniMax-M3.1-Flash 305 s (21 + 91 + 193 s, where 4-way Lustre prefetch cuts weight load back down to 91 s, while 4 MiniMax ranks capturing CUDA graphs concurrently on one host stretches graph capture).",
]


def build_svg() -> str:
    """Build SVG using the exact svg_charts.Svg primitives as fig_rejoin_phases."""
    s = sc.Svg(sc.W, 210)
    bar_h = 26.0
    pitch = bar_h + 16.0
    head_y = 54.0

    # Legend — identical rounded swatches & spacing to fig_rejoin_phases
    s.key([("box", col, lab) for lab, col in zip(LABELS, COLORS)], y=22, size=sc.SMALL, gap=18)

    max_t = 300.0
    ticks = [0, 60, 120, 180, 240, 300]

    row_specs = [
        ("full", "Full restart"),
        ("crash", "Rank replacement"),
    ]
    y0 = 90.0
    ys = [(key, label, y0 + i * pitch) for i, (key, label) in enumerate(row_specs)]
    first_top = ys[0][2] - bar_h / 2 - 10.0
    y_axis = ys[-1][2] + bar_h / 2 + 16.0

    for _, label, yy in ys:
        s.text(sc.L, yy, label, sc.SMALL, 400, sc.INK2)

    cols = (
        ("r1", "DeepSeek-R1", 176.0, 448.0),
        ("m3", "MiniMax-M3.1-Flash", 496.0, 768.0),
    )

    for mkey, title, c0, c1 in cols:
        sx = lambda v, c0=c0, c1=c1: c0 + (c1 - c0) * v / max_t  # noqa: E731
        s.text(c0, head_y, title, sc.SMALL, 600, sc.INK)
        for t in ticks[1:]:
            s.line(sx(t), first_top, sx(t), y_axis, sc.GRID, 1.0)

        full_parts = sc.restart_parts(mkey)
        rank_parts = sc.replacement_parts(mkey)
        by_key = {
            "full": (full_parts, sum(full_parts)),
            "crash": (rank_parts, sum(rank_parts)),
        }

        for rkey, _, yy in ys:
            parts, end = by_key[rkey]
            tot_w = max(8.0, sx(end) - c0)
            widths = [tot_w * p / sum(parts) for p in parts]
            s.stacked_h(c0, yy - bar_h / 2, bar_h, widths, COLORS, rx=4, sep=True,
                        outline=sc.INK2, flat_left=True)
            s.text(c0 + sum(widths) + 8, yy, f"{end:.0f}", sc.SMALL, 600, sc.INK, halo=True)

        s.line(c0, first_top, c0, y_axis, sc.ZERO, 1.1)
        sc.x_axis(s, c0, c1, y_axis, ticks, sx, [f"{t:g}" for t in ticks], size=sc.SMALL)
        s.text((c0 + c1) / 2, y_axis + 36, "Seconds (EPLB off, medians of n = 3)",
               sc.SMALL, 400, sc.MUTED, anchor="middle")

    s.h = int(y_axis + 52)
    body = "\n".join(s.items)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" '
        f'viewBox="0 0 {s.w} {s.h}">\n<defs>{"".join(s.defs)}</defs>\n'
        f'<rect width="{s.w}" height="{s.h}" fill="{sc.WHITE}"/>\n{body}\n</svg>\n'
    )


def main():
    svg = build_svg()
    chart_png = build.CACHE / "where_startup_time_goes_svg.png"
    build.CACHE.mkdir(parents=True, exist_ok=True)
    build.svg_to_png(svg, chart_png, zoom=6)

    chart_img = Image.open(chart_png)

    d = build.Deck()
    s = d.titled(TITLE)
    w_in = build.CONTENT_W
    h_in = w_in * chart_img.height / chart_img.width
    max_h = build.BODY_BOTTOM - build.BODY_TOP
    if h_in > max_h:
        h_in = max_h
        w_in = h_in * chart_img.width / chart_img.height
    x_in = (build.SLIDE_W - w_in) / 2
    y_in = build.Deck.body_y(h_in, title=True)

    s.shapes.add_picture(str(chart_png), Inches(x_in), Inches(y_in),
                         width=Inches(w_in), height=Inches(h_in))
    build.set_notes(s, NOTES)

    out_pptx = OUT_DIR / "where_startup_time_goes.pptx"
    d.prs.save(str(out_pptx))

    SW, SH = 2000, 1125
    scale = SW / build.SLIDE_W
    prev = Image.new("RGB", (SW, SH), (255, 255, 255))
    pd = ImageDraw.Draw(prev)
    f_title = ImageFont.truetype(str(FONTS_DIR / "NVIDIASans-Regular.ttf"), int(round(88 * scale / 72)))
    pd.text((int(build.MARGIN_X * scale), int(1.7 * scale)), TITLE,
            font=f_title, fill=(24, 24, 27), anchor="lt")
    dw_px = int(round(w_in * scale))
    dh_px = int(round(h_in * scale))
    prev.paste(chart_img.resize((dw_px, dh_px), Image.Resampling.LANCZOS),
               (int(round(x_in * scale)), int(round(y_in * scale))))

    out_png = OUT_DIR / "where_startup_time_goes.png"
    prev.save(out_png)
    print(f"wrote {out_pptx} and {out_png}")


if __name__ == "__main__":
    main()
