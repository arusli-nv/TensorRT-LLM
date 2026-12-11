# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone clean 4-row Comparison with vLLM and SGLang table
(pairs directly after routing_comparison.pptx without repeating requests / hang detection).

Usage: PYTHONPATH=/tmp/pptx_env /usr/bin/python3.12 -W ignore make_comparison_4row.py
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
from pptx.dml.color import RGBColor

import build

OUT_DIR = DESIGN_DIR.parent / "slides"
FONTS_DIR = SLIDES_DIR / "fonts"

C_WHITE = (255, 255, 255)
C_INK = (17, 17, 17)
C_MUTED = (102, 102, 102)
C_N2 = (218, 222, 228)
C_G5 = (27, 94, 32)
RGB_G5 = RGBColor(*C_G5)

TITLE = "Comparison with vLLM and SGLang"
HEADER = ["", "vLLM Elastic EP", "SGLang + Mooncake", "This work"]
ROWS = [
    ["Healthy HBM", "Redundant + max-EP", "Redundant + max-EP", "Zero (VMM spares)"],
    ["Expert source", "Redundant / disk", "Redundant / host", "Host RAM"],
    ["Rejoin", "Scale-up only", "Manual", "Auto per rank"],
    ["Elastic resize", "Up / down", "Up / down", "Fixed size"],
]
STYLES = ["green", "ink", "green", "muted"]
WIDTHS = [6.6, 10.0, 10.2, 9.2]
SIZE = 50
PITCH = 2.85

NOTES = [
    "Rounding out the comparison with vLLM Elastic EP and SGLang + Mooncake across memory, rejoin, and elasticity:",
    "Zero standby GPU HBM: both vLLM and SGLang keep redundant expert slots pre-allocated in HBM (and SGLang reserves max-EP buffers). Our CUDA VMM spare slots cost zero GPU HBM while healthy — while still supporting EPLB on top — restoring from a host-RAM ring copy only when a failure actually happens.",
    "Automatic per-rank rejoin: a crashed rank automatically restarts on its GPU and rejoins with no operator (whole-node rejoin uses --rejoin-node, easily wired to Kubernetes/Slurm).",
    "Where they win today: on-demand elastic scaling up and down (within a pre-reserved max EP cap). Adding elastic resize is a clear next step for us — now let's look at the results!",
    build.EXTRA,
    "Sources: vLLM Elastic EP (May & Oct 2026 blogs, PR #46370, PR #50265, NIXL EP); SGLang + Mooncake (March 2026 blog, EEP arXiv:2605.10670, PR #22872, PR #33111).",
]


def load_font(name: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), px)


def main():
    d = build.Deck()
    s = d.titled(TITLE)
    scale_w = build.CONTENT_W / sum(WIDTHS)
    widths = [w * scale_w for w in WIDTHS]
    x0 = build.MARGIN_X
    total_h = 1.65 + PITCH * len(ROWS)
    y0 = build.Deck.body_y(total_h, title=True)

    x = x0
    for j, (h, w) in enumerate(zip(HEADER, widths)):
        c = build.INK if j == 3 else build.GRAY
        build.text_box(s, x, y0, w - 0.35, 1.1, [(h, c)], SIZE - 4, bold=(j == 3))
        x += w
    y = y0 + 1.35
    build.hairline(s, x0, y, x0 + build.CONTENT_W, build.INK, 1.5)
    y += 0.35

    for idx, row in enumerate(ROWS):
        x = x0
        for j, (cell, w) in enumerate(zip(row, widths)):
            if j == 0:
                col, bld = build.GRAY, False
            elif j == 3:
                st = STYLES[idx]
                col = RGB_G5 if st == "green" else (build.GRAY if st == "muted" else build.INK)
                bld = (st == "green")
            else:
                col, bld = build.INK, False
            build.text_box(s, x, y, w - 0.35, PITCH, [(cell, col)], SIZE, bold=bld)
            x += w
        y += PITCH
        build.hairline(s, x0, y - 0.35, x0 + build.CONTENT_W, build.RULE, 0.75)

    build.set_notes(s, NOTES)
    out_pptx = OUT_DIR / "comparison_vllm_sglang_4row.pptx"
    d.prs.save(str(out_pptx))

    # Exact 16:9 preview PNG (2000 x 1125)
    SW, SH = 2000, 1125
    sc = SW / build.SLIDE_W
    img = Image.new("RGB", (SW, SH), C_WHITE)
    draw = ImageDraw.Draw(img)

    f_title = load_font("NVIDIASans-Regular.ttf", int(round(88 * sc / 72)))
    f_hdr = load_font("NVIDIASans-Regular.ttf", int(round((SIZE - 4) * sc / 72)))
    f_hdr_b = load_font("NVIDIASans-Medium.ttf", int(round((SIZE - 4) * sc / 72)))
    f_cell = load_font("NVIDIASans-Regular.ttf", int(round(SIZE * sc / 72)))
    f_cell_b = load_font("NVIDIASans-Medium.ttf", int(round(SIZE * sc / 72)))

    draw.text((int(x0 * sc), int(1.7 * sc)), TITLE, font=f_title, fill=C_INK, anchor="lt")

    x = x0
    for j, (h, w) in enumerate(zip(HEADER, widths)):
        col = C_INK if j == 3 else C_MUTED
        fnt = f_hdr_b if j == 3 else f_hdr
        draw.text((int(x * sc), int((y0 + 0.15) * sc)), h, font=fnt, fill=col, anchor="lt")
        x += w
    hy = int((y0 + 1.35) * sc)
    draw.line([(int(x0 * sc), hy), (int((x0 + build.CONTENT_W) * sc), hy)], fill=C_INK, width=3)

    ry = y0 + 1.70
    for idx, row in enumerate(ROWS):
        x = x0
        for j, (cell, w) in enumerate(zip(row, widths)):
            if j == 0:
                col, fnt = C_MUTED, f_cell
            elif j == 3:
                st = STYLES[idx]
                col = C_G5 if st == "green" else (C_MUTED if st == "muted" else C_INK)
                fnt = f_cell_b if st == "green" else f_cell
            else:
                col, fnt = C_INK, f_cell
            draw.text((int(x * sc), int((ry + 0.65) * sc)), cell, font=fnt, fill=col, anchor="lt")
            x += w
        ry += PITCH
        ly = int((ry - 0.35) * sc)
        draw.line([(int(x0 * sc), ly), (int((x0 + build.CONTENT_W) * sc), ly)], fill=C_N2, width=2)

    out_png = OUT_DIR / "comparison_vllm_sglang_4row.png"
    img.save(out_png)
    print(f"wrote {out_pptx} and {out_png}")


if __name__ == "__main__":
    main()
