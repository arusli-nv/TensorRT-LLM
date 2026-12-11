# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone closing Design slides (editable PPTX + exact PNG previews):
  1. in_flight_requests_and_hangs.pptx / .png
  2. comparison_vllm_sglang.pptx / .png

Leaves deck.pptx, wideep-ft-final.pptx, and talk.py untouched.

Usage: PYTHONPATH=/tmp/pptx_env /usr/bin/python3.12 -W ignore make_design_closing_slides.py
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
from pptx.util import Inches, Pt

import build

OUT_DIR = DESIGN_DIR.parent / "slides"
FONTS_DIR = SLIDES_DIR / "fonts"

# Palette matching svg_diagrams.py & build.py
C_WHITE = (255, 255, 255)
C_INK = (17, 17, 17)
C_INK2 = (51, 51, 51)
C_MUTED = (102, 102, 102)
C_N1 = (245, 246, 248)
C_N2 = (218, 222, 228)
C_N3 = (158, 165, 176)
C_N4 = (92, 99, 112)
C_G1 = (232, 245, 233)
C_G4 = (56, 142, 60)
C_G5 = (27, 94, 32)
C_R1 = (253, 236, 234)
C_R4 = (211, 47, 47)
C_R5 = (158, 28, 28)

RGB_INK = RGBColor(*C_INK)
RGB_MUTED = RGBColor(*C_MUTED)
RGB_N2 = RGBColor(*C_N2)
RGB_G5 = RGBColor(*C_G5)


def load_font(name: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), px)


def draw_rrect(draw: ImageDraw.ImageDraw, xy, r: int, fill, outline=None, width: int = 0):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def draw_arrow(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float,
               color, width: int = 5, head: int = 16):
    import math
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    # Stop shaft slightly before tip so line cap doesn't poke past triangle
    draw.line([(x0, y0), (x1 - ux * head * 0.75, y1 - uy * head * 0.75)], fill=color, width=width)
    px, py = -uy, ux
    tip = (x1, y1)
    p1 = (x1 - ux * head + px * head * 0.55, y1 - uy * head + py * head * 0.55)
    p2 = (x1 - ux * head - px * head * 0.55, y1 - uy * head - py * head * 0.55)
    draw.polygon([tip, p1, p2], fill=color)


def draw_dashed_line(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float,
                     color, width: int = 4, dash: int = 18, gap: int = 12):
    import math
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                  fill=color, width=width)
        pos += dash + gap


def center_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str,
                font: ImageFont.FreeTypeFont, color):
    draw.text((cx, cy), text, font=font, fill=color, anchor="mm")


# =============================================================================
# Slide 1: In-flight requests and hang detection
# =============================================================================

SLIDE1_TITLE = "In-flight requests and hang detection"
SLIDE1_NOTES = [
    "Two other properties fall directly out of TRT-LLM's centralized Rank-0 routing.",
    "Left, in-flight requests: on survivors, an aborted GPU forward can leave KV blocks half-written across layers, so we free and recompute them via TRT-LLM's existing preemption path.",
    "For the dead rank's requests, Rank 0's frontend sees which active IDs no survivor holds and automatically resubmits them with any already-streamed tokens appended. Across 38 test failures, zero requests failed — clients see a brief pause instead of HTTP 503.",
    "Right, hang detection: crashes close the TCP socket immediately, but hangs propagate — when Rank 2 stalls, Rank 1 waits on Rank 2, Rank 0 waits on Rank 1, and Rank 3 waits on Rank 0's next broadcast.",
    "Per-peer timeouts risk blaming healthy ranks waiting on Rank 0. Instead, every rank reports whom it waits on, and the authority follows the wait-for graph to evict only the one hung rank (Rank 2).",
    build.EXTRA,
    "Trade-off: centralized Rank-0 routing enables zero failed requests and wait-for-graph hang detection, while making Rank 0 a single point of failure today.",
    "Streamed requests with stateful parameters (guided decoding, logits processors, multimodal) return a retryable error instead of resuming mid-stream.",
]


def render_slide1_diagram(width_px: int = 3600, height_px: int = 1480) -> Image.Image:
    """High-res diagram for Slide 1 (left: in-flight requests, right: wait-for graph)."""
    img = Image.new("RGB", (width_px, height_px), C_WHITE)
    draw = ImageDraw.Draw(img)

    f_sec = load_font("RobotoMono-Regular.ttf", 40)
    f_h = load_font("NVIDIASans-Medium.ttf", 54)
    f_body = load_font("NVIDIASans-Regular.ttf", 44)
    f_small = load_font("NVIDIASans-Regular.ttf", 38)
    f_pill = load_font("NVIDIASans-Medium.ttf", 42)
    f_mono = load_font("RobotoMono-Regular.ttf", 42)
    f_mono_s = load_font("RobotoMono-Regular.ttf", 34)
    f_stat = load_font("NVIDIASans-Medium.ttf", 52)

    # Vertical hairline divider between the two halves
    mid_x = width_px // 2
    draw.line([(mid_x, 30), (mid_x, height_px - 30)], fill=C_N2, width=4)

    # -------------------------------------------------------------------------
    # LEFT HALF: IN-FLIGHT REQUESTS (x: 0 .. 1700)
    # -------------------------------------------------------------------------
    lx = 0
    lw = mid_x - 100
    draw.text((lx, 30), "IN-FLIGHT REQUESTS", font=f_sec, fill=C_MUTED, anchor="lt")
    draw.line([(lx, 100), (lx + lw, 100)], fill=C_INK, width=4)

    # Two parallel horizontal recovery flows (clean, borderless rows with hairline between)
    # Row A: Survivors' interrupted steps
    r1_y = 210
    draw.text((lx, r1_y), "On surviving ranks", font=f_h, fill=C_INK, anchor="lt")
    draw.text((lx, r1_y + 72), "Aborted forward may leave half-written KV blocks",
              font=f_small, fill=C_MUTED, anchor="lt")

    box_y1 = r1_y + 150
    box_h = 150
    # Box 1: Free KV blocks -> Box 2: Preemption recompute -> Pill: Resume
    b1_x, b1_w = lx, 510
    b2_x, b2_w = lx + 610, 620
    p1_x, p1_w = lx + 1330, lw - 1330

    draw_rrect(draw, (b1_x, box_y1, b1_x + b1_w, box_y1 + box_h), 18, C_N1, C_N3, 4)
    center_text(draw, b1_x + b1_w / 2, box_y1 + 55, "Free untrusted", f_pill, C_INK)
    center_text(draw, b1_x + b1_w / 2, box_y1 + 105, "KV blocks", f_small, C_MUTED)

    draw_arrow(draw, b1_x + b1_w + 14, box_y1 + box_h / 2, b2_x - 14, box_y1 + box_h / 2, C_N4, 6, 20)

    draw_rrect(draw, (b2_x, box_y1, b2_x + b2_w, box_y1 + box_h), 18, C_N1, C_N3, 4)
    center_text(draw, b2_x + b2_w / 2, box_y1 + 55, "Recompute KV", f_pill, C_INK)
    center_text(draw, b2_x + b2_w / 2, box_y1 + 105, "Existing preemption path", f_small, C_MUTED)

    draw_arrow(draw, b2_x + b2_w + 14, box_y1 + box_h / 2, p1_x - 14, box_y1 + box_h / 2, C_G4, 6, 20)

    draw_rrect(draw, (p1_x, box_y1, p1_x + p1_w, box_y1 + box_h), 18, C_G1, C_G4, 5)
    center_text(draw, p1_x + p1_w / 2, box_y1 + box_h / 2, "Resume", f_pill, C_G5)

    # Row divider
    draw.line([(lx, box_y1 + box_h + 75), (lx + lw, box_y1 + box_h + 75)], fill=C_N2, width=3)

    # Row B: Dead rank's requests
    r2_y = box_y1 + box_h + 135
    draw.text((lx, r2_y), "On the dead rank", font=f_h, fill=C_INK, anchor="lt")
    draw.text((lx, r2_y + 72), "Rank 0 frontend tracks active IDs and streamed tokens",
              font=f_small, fill=C_MUTED, anchor="lt")

    box_y2 = r2_y + 150
    draw_rrect(draw, (b1_x, box_y2, b1_x + b1_w, box_y2 + box_h), 18, C_R1, C_R4, 5)
    center_text(draw, b1_x + b1_w / 2, box_y2 + 55, "Missing IDs", f_pill, C_R5)
    center_text(draw, b1_x + b1_w / 2, box_y2 + 105, "No survivor holds them", f_small, C_R5)

    draw_arrow(draw, b1_x + b1_w + 14, box_y2 + box_h / 2, b2_x - 14, box_y2 + box_h / 2, C_N4, 6, 20)

    draw_rrect(draw, (b2_x, box_y2, b2_x + b2_w, box_y2 + box_h), 18, C_N1, C_N3, 4)
    center_text(draw, b2_x + b2_w / 2, box_y2 + 55, "Rank 0 resubmits", f_pill, C_INK)
    center_text(draw, b2_x + b2_w / 2, box_y2 + 105, "Prompt + streamed tokens", f_small, C_MUTED)

    draw_arrow(draw, b2_x + b2_w + 14, box_y2 + box_h / 2, p1_x - 14, box_y2 + box_h / 2, C_G4, 6, 20)

    draw_rrect(draw, (p1_x, box_y2, p1_x + p1_w, box_y2 + box_h), 18, C_G1, C_G4, 5)
    center_text(draw, p1_x + p1_w / 2, box_y2 + box_h / 2, "Resume", f_pill, C_G5)

    # Bottom takeaway strip (left)
    foot_y = box_y2 + box_h + 115
    draw_rrect(draw, (lx, foot_y, lx + lw, foot_y + 165), 20, C_G1, C_G4, 4)
    draw.text((lx + 46, foot_y + 42), "0 failed requests across 38 test failures",
              font=f_stat, fill=C_G5, anchor="lt")
    draw.text((lx + 46, foot_y + 106), "Clients see a short pause instead of an HTTP 503 error",
              font=f_small, fill=C_INK2, anchor="lt")

    # -------------------------------------------------------------------------
    # RIGHT HALF: HANG DETECTION (x: mid_x + 100 .. width_px)
    # -------------------------------------------------------------------------
    rx = mid_x + 100
    rw = width_px - rx
    draw.text((rx, 30), "WAIT-FOR GRAPH HANG DETECTION", font=f_sec, fill=C_MUTED, anchor="lt")
    draw.line([(rx, 100), (rx + rw, 100)], fill=C_INK, width=4)

    draw.text((rx, 210), "Crashes close TCP immediately; hangs propagate",
              font=f_h, fill=C_INK, anchor="lt")
    draw.text((rx, 282), "Every rank reports whom it waits on to the authority",
              font=f_small, fill=C_MUTED, anchor="lt")

    # Authority box at top center of right half
    auth_w, auth_h = 560, 116
    auth_x = rx + (rw - auth_w) // 2
    auth_y = 370
    draw_rrect(draw, (auth_x, auth_y, auth_x + auth_w, auth_y + auth_h), 18, C_N1, C_INK, 5)
    center_text(draw, auth_x + auth_w / 2, auth_y + auth_h / 2, "AUTHORITY", f_mono, C_INK)

    # 4 rank nodes arranged as a clean wait-for chain:
    # R3 --waits--> R0 --waits--> R1 --waits--> R2 (RED: waits on nobody -> EVICT)
    node_w, node_h = 300, 160
    gap_x = (rw - 4 * node_w) // 3
    node_y = 665
    ranks = [
        ("RANK 3", "Waiting on", "broadcast", False),
        ("RANK 0", "Waiting on", "allgather", False),
        ("RANK 1", "Waiting on", "all-to-all", False),
        ("RANK 2", "Waits on", "nobody", True),
    ]
    xs = [rx + i * (node_w + gap_x) for i in range(4)]

    # Dashed report arrows from each rank UP to Authority
    for i, nx in enumerate(xs):
        cx = nx + node_w / 2
        # Aim into bottom edge of authority box smoothly
        ax = auth_x + 90 + i * (auth_w - 180) / 3
        draw_dashed_line(draw, cx, node_y - 12, ax, auth_y + auth_h + 18, C_N3, width=4, dash=14, gap=12)
        draw_arrow(draw, cx + (ax - cx) * 0.85, (node_y - 12) + (auth_y + auth_h + 18 - (node_y - 12)) * 0.85,
                   ax, auth_y + auth_h + 10, C_N3, width=4, head=15)

    # Label for dashed report arrows with clean white knockout box so lines don't cross text
    lbl = "wait-for reports over TCP"
    lbl_cx, lbl_cy = rx + rw / 2, 572
    bb = draw.textbbox((lbl_cx, lbl_cy), lbl, font=f_mono_s, anchor="mm")
    draw.rectangle((bb[0] - 18, bb[1] - 8, bb[2] + 18, bb[3] + 8), fill=C_WHITE)
    center_text(draw, lbl_cx, lbl_cy, lbl, f_mono_s, C_MUTED)

    # Draw rank nodes + wait-for edges between them
    for i, (label, sub1, sub2, is_hung) in enumerate(ranks):
        nx = xs[i]
        fill = C_R1 if is_hung else C_WHITE
        outline = C_R4 if is_hung else C_N3
        sw = 6 if is_hung else 4
        tcol = C_R5 if is_hung else C_INK
        scol = C_R5 if is_hung else C_MUTED
        draw_rrect(draw, (nx, node_y, nx + node_w, node_y + node_h), 20, fill, outline, sw)
        center_text(draw, nx + node_w / 2, node_y + 46, label, f_mono, tcol)
        center_text(draw, nx + node_w / 2, node_y + 94, sub1, f_small, scol)
        center_text(draw, nx + node_w / 2, node_y + 132, sub2, f_small, scol)
        if i < 3:
            ax0 = nx + node_w + 10
            ax1 = xs[i + 1] - 10
            acol = C_R4 if i == 2 else C_N4
            draw_arrow(draw, ax0, node_y + node_h / 2, ax1, node_y + node_h / 2, acol, 6, 20)
            center_text(draw, (ax0 + ax1) / 2, node_y + node_h / 2 - 36, "waits", f_mono_s, acol)

    # Explicit red callout under Rank 2, right-aligned safely inside right edge
    r2_cx = xs[3] + node_w / 2
    draw_arrow(draw, r2_cx, node_y + node_h + 72, r2_cx, node_y + node_h + 14, C_R4, 6, 18)
    draw.text((xs[3] + node_w, node_y + node_h + 108), "Evict only Rank 2",
              font=f_pill, fill=C_R5, anchor="rm")

    # Bottom takeaway strip (right)
    draw_rrect(draw, (rx, foot_y, rx + rw, foot_y + 165), 20, C_N1, C_N3, 4)
    draw.text((rx + 46, foot_y + 42), "Follow edges to the sink, never blame Rank 0",
              font=f_stat, fill=C_INK, anchor="lt")
    draw.text((rx + 46, foot_y + 106), "Per-peer timeouts risk evicting healthy peers waiting on Rank 0",
              font=f_small, fill=C_MUTED, anchor="lt")

    return img


def build_slide1():
    diag_png = build.CACHE / "in_flight_requests_and_hangs_diag.png"
    diag_img = render_slide1_diagram()
    diag_img.save(diag_png)

    # Build standalone PPTX on NVIDIA 40 x 22.5 template
    d = build.Deck()
    s = d.titled(SLIDE1_TITLE)
    # Place diagram filling margins [2.0 .. 38.0] = 36.0 in wide, centered vertically in [4.3 .. 21.0]
    w_in = build.CONTENT_W
    h_in = w_in * diag_img.height / diag_img.width
    y_in = build.Deck.body_y(h_in, title=True)
    s.shapes.add_picture(str(diag_png), Inches(build.MARGIN_X), Inches(y_in),
                         width=Inches(w_in), height=Inches(h_in))
    build.set_notes(s, SLIDE1_NOTES)

    out_pptx = OUT_DIR / "in_flight_requests_and_hangs.pptx"
    d.prs.save(str(out_pptx))

    # Render full 16:9 PNG preview (2000 x 1125) matching build.py exact geometry
    SW, SH = 2000, 1125
    scale = SW / build.SLIDE_W  # 50 px per inch
    prev = Image.new("RGB", (SW, SH), C_WHITE)
    pd = ImageDraw.Draw(prev)
    f_title = load_font("NVIDIASans-Regular.ttf", int(round(88 * scale / 72)))
    pd.text((int(build.MARGIN_X * scale), int(1.7 * scale)), SLIDE1_TITLE, font=f_title, fill=C_INK, anchor="lt")
    dw_px = int(round(w_in * scale))
    dh_px = int(round(h_in * scale))
    resized = diag_img.resize((dw_px, dh_px), Image.Resampling.LANCZOS)
    prev.paste(resized, (int(round(build.MARGIN_X * scale)), int(round(y_in * scale))))

    out_png = OUT_DIR / "in_flight_requests_and_hangs.png"
    prev.save(out_png)
    print(f"wrote {out_pptx} and {out_png}")


# =============================================================================
# Slide 2: Comparison with vLLM and SGLang
# =============================================================================

SLIDE2_TITLE = "Comparison with vLLM and SGLang"
SLIDE2_HEADER = ["", "vLLM Elastic EP", "SGLang + Mooncake", "This work"]
SLIDE2_ROWS = [
    ["Healthy HBM cost", "Redundant slots", "Redundant slots, max-EP", "None (VMM spares)"],
    ["Lost experts from", "Redundant slots, disk", "Redundant slots, host RAM", "Host-RAM copy"],
    ["In-flight requests", "Dead rank fails (503)", "Dead rank fails (retry)", "Zero failed"],
    ["Hang detection", "Per-peer timeout", "Per-peer timeout", "Wait-for graph"],
    ["Rejoin", "Planned scale-up only", "Manual relaunch", "Automatic per rank"],
    ["Elastic resize", "Up and down", "Up and down (max EP)", "Fixed launch size"],
]
# Highlight our clear wins in green, our gap in muted gray
SLIDE2_ACCENT_STYLE = [
    "green",  # None (VMM spares)
    "ink",    # Host-RAM copy
    "green",  # Zero failed
    "green",  # Wait-for graph
    "green",  # Automatic per rank
    "muted",  # Fixed launch size
]
SLIDE2_WIDTHS = [7.4, 9.0, 10.6, 9.0]  # sums to 36.0 in
SLIDE2_SIZE = 44
SLIDE2_PITCH = 2.28

SLIDE2_NOTES = [
    "All three drop failed ranks and keep captured CUDA graphs, with distinct trade-offs.",
    "Zero standby GPU HBM: vLLM and SGLang pre-allocate redundant expert slots in HBM (and SGLang reserves max-EP buffers). We keep spare slots unbacked via CUDA VMM while healthy (and still support EPLB on top), restoring from a ~92 GiB/node host-RAM ring only on failure.",
    "Zero failed requests and hang detection: their workers own requests independently, so a dead rank's requests fail for client retry and hangs use per-peer timeouts. Centralized Rank-0 routing lets us keep requests alive and pinpoint the one hung rank, with the trade-off that Rank 0 is currently a single point of failure.",
    "Rejoin vs elastic resize: single-rank restart and rejoin are automatic here (node rejoin uses --rejoin-node, easily wired to Kubernetes/Slurm). Where vLLM and SGLang win today is on-demand scale-up and scale-down within a max EP cap — adding elastic resize is a clear next step.",
    build.EXTRA,
    "Sources: vLLM Elastic EP (May & Oct 2026 blogs, PR #46370, NIXL EP); SGLang + Mooncake (March 2026 blog, EEP arXiv:2605.10670, PR #33111).",
]


def build_slide2():
    d = build.Deck()
    s = d.titled(SLIDE2_TITLE)
    scale_w = build.CONTENT_W / sum(SLIDE2_WIDTHS)
    widths = [w * scale_w for w in SLIDE2_WIDTHS]
    x0 = build.MARGIN_X
    total_h = 1.55 + SLIDE2_PITCH * len(SLIDE2_ROWS)
    y0 = build.Deck.body_y(total_h, title=True)

    # Header row
    x = x0
    for j, (h, w) in enumerate(zip(SLIDE2_HEADER, widths)):
        c = build.INK if j == 3 else build.GRAY
        build.text_box(s, x, y0, w - 0.35, 1.0, [(h, c)], SLIDE2_SIZE - 4, bold=(j == 3))
        x += w
    y = y0 + 1.25
    build.hairline(s, x0, y, x0 + build.CONTENT_W, build.INK, 1.5)
    y += 0.35

    for idx, row in enumerate(SLIDE2_ROWS):
        x = x0
        for j, (cell, w) in enumerate(zip(row, widths)):
            if j == 0:
                col, bld = build.GRAY, False
            elif j == 3:
                st = SLIDE2_ACCENT_STYLE[idx]
                col = RGB_G5 if st == "green" else (build.GRAY if st == "muted" else build.INK)
                bld = (st == "green")
            else:
                col, bld = build.INK, False
            build.text_box(s, x, y, w - 0.35, SLIDE2_PITCH, [(cell, col)], SLIDE2_SIZE, bold=bld)
            x += w
        y += SLIDE2_PITCH
        build.hairline(s, x0, y - 0.32, x0 + build.CONTENT_W, build.RULE, 0.75)

    build.set_notes(s, SLIDE2_NOTES)
    out_pptx = OUT_DIR / "comparison_vllm_sglang.pptx"
    d.prs.save(str(out_pptx))

    # Render exact 16:9 PNG preview (2000 x 1125)
    SW, SH = 2000, 1125
    sc = SW / build.SLIDE_W  # 50 px per inch
    img = Image.new("RGB", (SW, SH), C_WHITE)
    draw = ImageDraw.Draw(img)

    f_title = load_font("NVIDIASans-Regular.ttf", int(round(88 * sc / 72)))
    f_hdr = load_font("NVIDIASans-Regular.ttf", int(round((SLIDE2_SIZE - 4) * sc / 72)))
    f_hdr_b = load_font("NVIDIASans-Medium.ttf", int(round((SLIDE2_SIZE - 4) * sc / 72)))
    f_cell = load_font("NVIDIASans-Regular.ttf", int(round(SLIDE2_SIZE * sc / 72)))
    f_cell_b = load_font("NVIDIASans-Medium.ttf", int(round(SLIDE2_SIZE * sc / 72)))

    draw.text((int(x0 * sc), int(1.7 * sc)), SLIDE2_TITLE, font=f_title, fill=C_INK, anchor="lt")

    # Header
    x = x0
    for j, (h, w) in enumerate(zip(SLIDE2_HEADER, widths)):
        col = C_INK if j == 3 else C_MUTED
        fnt = f_hdr_b if j == 3 else f_hdr
        draw.text((int(x * sc), int((y0 + 0.15) * sc)), h, font=fnt, fill=col, anchor="lt")
        x += w
    hy = int((y0 + 1.25) * sc)
    draw.line([(int(x0 * sc), hy), (int((x0 + build.CONTENT_W) * sc), hy)], fill=C_INK, width=3)

    ry = y0 + 1.60
    for idx, row in enumerate(SLIDE2_ROWS):
        x = x0
        for j, (cell, w) in enumerate(zip(row, widths)):
            if j == 0:
                col, fnt = C_MUTED, f_cell
            elif j == 3:
                st = SLIDE2_ACCENT_STYLE[idx]
                col = C_G5 if st == "green" else (C_MUTED if st == "muted" else C_INK)
                fnt = f_cell_b if st == "green" else f_cell
            else:
                col, fnt = C_INK, f_cell
            draw.text((int(x * sc), int((ry + 0.45) * sc)), cell, font=fnt, fill=col, anchor="lt")
            x += w
        ry += SLIDE2_PITCH
        ly = int((ry - 0.32) * sc)
        draw.line([(int(x0 * sc), ly), (int((x0 + build.CONTENT_W) * sc), ly)], fill=C_N2, width=2)

    out_png = OUT_DIR / "comparison_vllm_sglang.png"
    img.save(out_png)
    print(f"wrote {out_pptx} and {out_png}")


if __name__ == "__main__":
    build_slide1()
    build_slide2()
