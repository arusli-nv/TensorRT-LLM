# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone architectural contrast slide: Request routing and failure impact.

Built directly with svg_diagrams.Svg + build.svg_to_png so it matches every other
diagram in the deck pixel-for-pixel, with minimal text (~60% fewer words).
Leaves deck.pptx, wideep-ft-final.pptx, and talk.py untouched.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_routing_comparison.py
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
from svg_diagrams import (DASH, G1, G4, G5, INK, INK2, MUTED, N1, N2, N3, N4,
                          R1, R4, R5, WHITE, Svg, baseline, centred)

OUT_DIR = DESIGN_DIR.parent / "slides"
FONTS_DIR = SLIDES_DIR / "fonts"

TITLE = "Request routing and failure impact"

NOTES = [
    "Why do even the dead rank's requests survive here, and why do we use a wait-for graph for hangs? Both follow directly from how TensorRT-LLM routes requests compared to vLLM and SGLang.",
    "Left, vLLM and SGLang: an external router dispatches each request to an independent DP engine. Surviving engines can recompute their own interrupted steps (vLLM PR #50265, SGLang PR #22872), but Engine 2's in-flight requests fail when Engine 2 dies. The upside is symmetric workers: per-peer hang timeouts work and there is no Rank-0 single point of failure.",
    "Right, TensorRT-LLM: the frontend on Node 0 holds all active request IDs and streamed tokens, feeding Rank 0 which broadcasts to all ranks every step for lockstep attention-DP routing. When Rank 2 crashes, survivors recompute their aborted steps and the frontend resubmits Rank 2's missing requests with streamed tokens intact — zero failed requests.",
    "Because every rank waits on Rank 0's broadcasts, a per-peer timeout could blame healthy peers waiting on Rank 0; our authority follows a wait-for graph to evict only the one hung rank. The real trade-off is that Rank 0 is a single point of failure today.",
]


def mono_caps(g, x, y, s, col, size=12.5, anchor="start"):
    g.text(x, baseline(y, size), s, size, 500, col, anchor, mono=True, tracking=0.55)


def draw_cross(g, cx, cy, r=4.5, col=R4, sw=1.8):
    g.line(cx - r, cy - r, cx + r, cy + r, col, sw)
    g.line(cx + r, cy - r, cx - r, cy + r, col, sw)


def draw_bullets(g, x0, y0, items):
    y = y0
    for dot_col, txt_col, txt, bold in items:
        g.circle(x0 + 4, y, 3.4, fill=dot_col, stroke=None)
        g.text(x0 + 18, baseline(y, 15.0), txt, 15.0, 600 if bold else 400, txt_col)
        y += 30.0


def build_svg() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    mid = W / 2.0
    gap = 34.0
    g.line(mid, 8, mid, H - 8, N2, 1.2)

    y_tag = 16.0
    y_rule = 32.0
    y_top = 64.0
    h_top = 46.0
    y_work = 178.0
    h_work = 56.0
    y_div = 304.0
    y_bul = 334.0

    def worker_xs(x0, w):
        nw = 96.0
        sp = (w - 4 * nw) / 3.0
        return nw, [x0 + i * (nw + sp) for i in range(4)]

    # =========================================================================
    # LEFT: vLLM / SGLANG (External router -> independent engines)
    # =========================================================================
    lx0, lw = 4.0, mid - gap - 4.0
    mono_caps(g, lx0, y_tag, "VLLM / SGLANG", MUTED)
    g.line(lx0, y_rule, lx0 + lw, y_rule, N3, 1.2)

    rt_w = 210.0
    rt_x = lx0 + (lw - rt_w) / 2.0
    g.rect(rt_x, y_top, rt_w, h_top, N1, N3, sw=1.4, rx=6)
    centred(g, rt_x, y_top, rt_w, h_top, "External router", 16.0, 600, INK)

    nw, lxs = worker_xs(lx0, lw)
    for i, wx in enumerate(lxs):
        sx = rt_x + 28.0 + i * (rt_w - 56.0) / 3.0
        ex = wx + nw / 2.0
        if i == 2:
            g.arrow(sx, y_top + h_top + 4, ex, y_work - 5, R4, 1.5, dash=DASH)
        else:
            g.arrow(sx, y_top + h_top + 4, ex, y_work - 5, N4, 1.5)

    for i, wx in enumerate(lxs):
        if i == 2:
            g.rect(wx, y_work, nw, h_work, R1, R4, sw=1.7, rx=6, dash=DASH)
            centred(g, wx, y_work + 5, nw, 26, f"Engine {i}", 15.0, 600, R5)
            centred(g, wx, y_work + 29, nw, 22, "Lost", 13.0, 500, R5)
        else:
            g.rect(wx, y_work, nw, h_work, WHITE, N3, sw=1.4, rx=6)
            centred(g, wx, y_work, nw, h_work, f"Engine {i}", 15.0, 500, INK)

    e2_cx = lxs[2] + nw / 2.0
    g.arrow(e2_cx, y_work + h_work + 4, e2_cx, y_work + h_work + 34, R4, 1.7)
    g.text(e2_cx, baseline(y_work + h_work + 50, 13.5), "Requests fail", 13.5, 600, R5, "middle")

    g.line(lx0, y_div, lx0 + lw, y_div, N2, 1.0)
    draw_bullets(g, lx0, y_bul, [
        (R5, R5, "Dead engine\u2019s requests fail", True),
        (N4, INK2, "Per-peer hang timeouts", False),
        (N4, INK2, "No Rank 0 SPOF", False),
    ])

    # =========================================================================
    # RIGHT: TENSORRT-LLM (Node-0 frontend -> Rank 0 -> per-step broadcast)
    # =========================================================================
    rx0, rw = mid + gap, W - (mid + gap) - 4.0
    mono_caps(g, rx0, y_tag, "TENSORRT-LLM", INK)
    g.line(rx0, y_rule, rx0 + rw, y_rule, INK, 1.4)

    nw, rxs = worker_xs(rx0, rw)
    fe_w = 220.0
    fe_x = rx0
    g.rect(fe_x, y_top, fe_w, h_top, G1, G4, sw=1.6, rx=6)
    centred(g, fe_x, y_top, fe_w, h_top, "Frontend (Node 0)", 16.0, 600, G5)

    r0_cx = rxs[0] + nw / 2.0
    g.arrow(r0_cx, y_top + h_top + 4, r0_cx, y_work - 5, G4, 1.8)
    g.text(r0_cx + 10, baseline((y_top + h_top + y_work) / 2.0, 12.5), "resubmit",
           12.5, 500, G5, mono=True)

    for i, wx in enumerate(rxs):
        if i == 2:
            g.rect(wx, y_work, nw, h_work, R1, R4, sw=1.7, rx=6, dash=DASH)
            centred(g, wx, y_work + 5, nw, 26, f"Rank {i}", 15.0, 600, R5)
            centred(g, wx, y_work + 29, nw, 22, "Crashed", 13.0, 500, R5)
        else:
            g.rect(wx, y_work, nw, h_work, G1, G4, sw=1.6 if i == 0 else 1.4, rx=6)
            centred(g, wx, y_work, nw, h_work, f"Rank {i}", 15.0, 600 if i == 0 else 500, G5)

    bus_y = y_work + h_work + 28.0
    r1_cx, r2_cx, r3_cx = rxs[1] + nw / 2.0, rxs[2] + nw / 2.0, rxs[3] + nw / 2.0
    g.line(r0_cx, y_work + h_work + 2, r0_cx, bus_y, G4, 1.8)
    g.line(r0_cx, bus_y, r3_cx, bus_y, G4, 1.8)
    g.arrow(r1_cx, bus_y, r1_cx, y_work + h_work + 4, G4, 1.8)
    g.arrow(r3_cx, bus_y, r3_cx, y_work + h_work + 4, G4, 1.8)
    g.arrow(r2_cx, bus_y, r2_cx, y_work + h_work + 4, R4, 1.5, dash=DASH)
    g.text(rx0 + rw / 2.0, baseline(bus_y + 19, 13.5), "Per-step broadcast", 13.5, 500, G5, "middle")

    g.line(rx0, y_div, rx0 + rw, y_div, N2, 1.0)
    draw_bullets(g, rx0, y_bul, [
        (G5, G5, "Zero failed requests", True),
        (G5, G5, "Wait-for graph isolates hangs", True),
        (N4, MUTED, "Rank 0 is SPOF today", False),
    ])

    return g.render()


def main():
    svg = build_svg()
    diag_png = build.CACHE / "routing_comparison_svg.png"
    build.CACHE.mkdir(parents=True, exist_ok=True)
    build.svg_to_png(svg, diag_png, zoom=6)

    diag_img = Image.open(diag_png)

    d = build.Deck()
    s = d.titled(TITLE)
    w_in = build.CONTENT_W
    h_in = w_in * diag_img.height / diag_img.width
    max_h = build.BODY_BOTTOM - build.BODY_TOP
    if h_in > max_h:
        h_in = max_h
        w_in = h_in * diag_img.width / diag_img.height
    x_in = (build.SLIDE_W - w_in) / 2.0
    y_in = build.Deck.body_y(h_in, title=True)

    s.shapes.add_picture(str(diag_png), Inches(x_in), Inches(y_in),
                         width=Inches(w_in), height=Inches(h_in))
    build.set_notes(s, NOTES)

    out_pptx = OUT_DIR / "routing_comparison.pptx"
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
    prev.paste(diag_img.resize((dw_px, dh_px), Image.Resampling.LANCZOS),
               (int(round(x_in * scale)), int(round(y_in * scale))))

    out_png = OUT_DIR / "routing_comparison.png"
    prev.save(out_png)
    print(f"wrote {out_pptx} and {out_png}")


if __name__ == "__main__":
    main()
