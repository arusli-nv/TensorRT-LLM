"""Upgraded 'Phase 1 summary' slide using the deck's real memory-layout visual vocabulary
(cell strips from graph_tables.py, VA pills + HBM blocks + scratch sliver from spare_slots.py,
and striped receive-buffer bars from late_writes.py).

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_phase1_summary_v2.py
"""
from pathlib import Path
import re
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pptx.util import Inches
import resvg_py

import build
from svg_diagrams import (BORDER, DASH, DASH_FINE, G1, G4, G5, INK, INK2, MUTED, N1, N2, N3, N4,
                          R1, R2, R4, R5, WHITE, Svg, baseline, centred)

OUT_DIR = build.HERE.parent.parent / "slides"
OUT_PPTX = OUT_DIR / "phase1_summary_v2.pptx"
OUT_PNG = OUT_DIR / "phase1_summary_v2.png"
CACHE_DIR = build.CACHE

TITLE = "Phase 1 summary"
PW, PH = 460.0, 340.0

NOTES = [
    "Quick 45-second recap of what Phase 1 solved on the GPU and memory side — details are in the midpoint deck, design doc, and appendix for this afternoon's whiteboard.",
    "First, keeping the same CUDA graphs: the graph replays the same kernels on fixed addresses every step; failover rewrites three small structures in place while survivors are idle — the expert slot table, the active rank mask, and a pinned-host abort flag.",
    "Second, unbacked spare slots and a host-RAM ring backup: spare virtual slots map a shared scratch tile while healthy so the KV cache stays full; on failover, survivors borrow KV pages via CUDA VMM and copy only the lost experts from the neighbor node's host copy.",
    "Third, fresh pages for late writes: a removed rank that wakes up late still holds old NVLink mappings; remapping the all-to-all buffer onto fresh physical pages at the same virtual address lets late writes land harmlessly in the old pages.",
    "With that in place, here is what Phase 2 had to build on the coordination and startup side to bring failed ranks back.",
    build.EXTRA,
    "Full Phase 1 diagrams are in the appendix / whiteboard deck (Keeping the same CUDA graphs, Spare expert slots, Ring backup in host RAM, Late NVLink writes).",
    "Unbacked spare slots map shared scratch tiles while healthy (at most 42 MiB/GPU); fresh all-to-all pages borrow 3.77 GB/survivor from KV cache on DeepSeek-R1 until the old process exits.",
]


def mono_caps(g, x, y, s, col, size=12.5, anchor="start"):
    g.text(x, baseline(y, size), s, size, 500, col, anchor, mono=True, tracking=0.45)


def panel_graphs() -> str:
    """Mini version of graph_tables.py: GPU replay loop -> fixed-address cell strips."""
    g = Svg(PW, PH)
    sw = 1.4

    # Top: GPU pipeline + REPLAY EVERY STEP loop
    loop_y, ky, kh = 18.0, 40.0, 44.0
    stages = [(14.0, 122.0, "Routing"), (166.0, 152.0, "All-to-all"), (348.0, 98.0, "GEMMs")]
    for i, (x, w, lab) in enumerate(stages):
        g.rect(x, ky, w, kh, WHITE, N3, sw=sw, rx=7)
        centred(g, x, ky, w, kh, lab, 16.0, 500, INK2)
        if i + 1 < len(stages):
            g.arrow(x + w + 4, ky + kh / 2, stages[i + 1][0] - 4, ky + kh / 2, N3, sw)
    c0 = stages[0][0] + stages[0][1] / 2
    c2 = stages[2][0] + stages[2][1] / 2
    g.ortho_arrow([(c2, ky - 3), (c2, loop_y), (c0, loop_y), (c0, ky - 4)], N3, sw, r=7)
    g.rect((c0 + c2) / 2 - 74, loop_y - 9, 148, 18, WHITE, None, rx=0)
    mono_caps(g, (c0 + c2) / 2, loop_y, "REPLAY EVERY STEP", N4, 12.0, "middle")

    # Region brackets (GPU HBM vs HOST)
    br_y = 122.0
    title_y = 152.0
    key_y = 182.0
    cell_y, cw, ch = 198.0, 38.0, 46.0

    slot_x = 14.0      # 4 cells -> 152 wide (14..166)
    mask_x = 192.0     # 4 cells -> 152 wide (192..344)
    abort_x = 390.0    # 1 cell  -> 38 wide  (390..428)
    slot_c = slot_x + 2 * cw
    mask_c = mask_x + 2 * cw
    abort_c = abort_x + cw / 2

    # Drop stems from pipeline to tables
    for sx, tx in ((slot_c, slot_c), (mask_c, mask_c), (304.0, abort_c)):
        g.circle(sx, ky + kh, 3.5, WHITE, N3, sw)
        if abs(sx - tx) < 1:
            g.line(sx, ky + kh + 3.5, tx, title_y - 14, N3, sw)
        else:
            mid_y = ky + kh + 18.0
            g.line(sx, ky + kh + 3.5, sx, mid_y, N3, sw)
            g.line(sx, mid_y, tx, mid_y, N3, sw)
            g.line(tx, mid_y, tx, title_y - 14, N3, sw)

    # Brackets
    def bracket(x1, x2, label, passes):
        g.line(x1, br_y + 7, x1, br_y, N3, 1.1, cap="butt")
        g.line(x1, br_y, x2, br_y, N3, 1.1, cap="butt")
        g.line(x2, br_y, x2, br_y + 7, N3, 1.1, cap="butt")
        for px in passes:
            g.rect(px - 5, br_y - 2, 10, 4, WHITE, None, rx=0)
            g.line(px, br_y - 3, px, br_y + 3, N3, sw, cap="butt")
        lx = (x1 + x2) / 2
        lw = len(label) * 7.8 + 14
        g.rect(lx - lw / 2, br_y - 8, lw, 16, WHITE, None, rx=0)
        mono_caps(g, lx, br_y, label, MUTED, 11.5, "middle")

    bracket(slot_x, mask_x + 4 * cw, "GPU HBM", [slot_c, mask_c])
    bracket(abort_x - 18, abort_x + cw + 18, "HOST", [abort_c])

    mono_caps(g, slot_c, title_y, "SLOT TABLE", INK, 13.0, "middle")
    mono_caps(g, mask_c, title_y, "RANK MASK", INK, 13.0, "middle")
    mono_caps(g, abort_c, title_y, "ABORT", INK, 13.0, "middle")

    def strip(x0, keys, vals, changed, kind):
        fill, st, col = (G1, G4, G5) if kind == "green" else (R1, R4, R5)
        for k, (key, v) in enumerate(zip(keys, vals)):
            x, hot = x0 + k * cw, k in changed
            if key is not None:
                g.text(x + cw / 2, baseline(key_y, 13.5), key, 13.5, 600 if hot else 500,
                       INK if hot else MUTED, "middle")
            if not hot:
                g.rect(x, cell_y, cw, ch, WHITE, N2, sw=sw, rx=0)
                centred(g, x, cell_y, cw, ch, str(v), 17.0, 500, N4, mono=True)
        for k in changed:
            x = x0 + k * cw
            g.rect(x, cell_y, cw, ch, fill, st, sw=1.7, rx=0)
            centred(g, x, cell_y, cw, ch, str(vals[k]), 17.0, 600, col, mono=True)
        return [x0 + k * cw + cw / 2 for k in sorted(changed)]

    hot = strip(slot_x, ["E0", "E1", "E4", "E5"], [0, 1, 2, 5], {2, 3}, "green")
    hot += strip(mask_x, ["0", "1", "2", "3"], [1, 1, 0, 1], {2}, "red")
    hot += strip(abort_x, [None], [1], {0}, "red")

    # CPU rewrite bus along the bottom
    bus_y = 274.0
    g.line(min(hot), bus_y, max(hot), bus_y, N3, 1.3)
    for hx in hot:
        g.arrow(hx, bus_y, hx, cell_y + ch + 5, N3, 1.3)
    g.text(PW / 2, baseline(312.0, 15.0), "CPU rewrites cells in place while idle", 15.0, 400, MUTED, "middle")
    return g.render()


def panel_spares() -> str:
    """Mini version of spare_slots.py + host-RAM ring backup."""
    g = Svg(PW, PH)
    sw, sw_key = 1.4, 1.8

    # Outer subtle container for one surviving GPU
    gx0, gy0, gw, gh = 48.0, 12.0, 398.0, 268.0
    g.rect(gx0, gy0, gw, gh, WHITE, BORDER, sw=1.2, rx=10)
    mono_caps(g, gx0 + 14, gy0 + 22, "SURVIVOR GPU  (FAILOVER)", INK, 12.5)

    # Left margin row labels
    va_y, va_h = 54.0, 38.0
    ph_y, ph_h = 136.0, 46.0
    kv_y, kv_h = 196.0, 52.0
    mono_caps(g, 6.0, va_y + va_h / 2, "VA", INK2, 12.5)
    mono_caps(g, 6.0, (ph_y + kv_y + kv_h) / 2, "HBM", INK2, 12.5)

    pad, cgap = 16.0, 12.0
    cw = (gw - 2 * pad - 3 * cgap) / 4.0  # 82.5
    xs = [gx0 + pad + j * (cw + cgap) for j in range(4)]
    cs = [x + cw / 2 for x in xs]

    # Active own experts E0, E1
    for j in range(2):
        g.rect(xs[j], va_y, cw, va_h, WHITE, N3, sw=sw, rx=va_h / 2)
        centred(g, xs[j], va_y, cw, va_h, f"E{j}", 15.5, 500, INK2)
        g.rect(xs[j], ph_y, cw, ph_h, WHITE, N3, sw=sw, rx=0)
        centred(g, xs[j], ph_y, cw, ph_h, f"E{j}", 15.5, 500, INK2)
        g.arrow(cs[j], va_y + va_h + 3, cs[j], ph_y - 4, N3, sw)

    # Unused spare slot -> thin scratch sliver (signature visual from spare_slots.py!)
    g.rect(xs[2], va_y, cw, va_h, WHITE, N3, sw=sw, rx=va_h / 2, dash=DASH_FINE)
    centred(g, xs[2], va_y, cw, va_h, "Spare", 15.0, 500, N4)
    sc_w = 12.0
    g.arrow(cs[2], va_y + va_h + 3, cs[2], ph_y - 4, N3, sw, dash=DASH_FINE)
    g.rect(cs[2] - sc_w / 2, ph_y, sc_w, ph_h, WHITE, N3, sw=sw, rx=0)
    g.text(cs[2] + sc_w / 2 + 6, baseline(ph_y + ph_h / 2, 12.0), "scratch", 12.0, 400, MUTED)

    # Restored spare slot E4: VA pill -> physical pages carved out of KV cache
    g.rect(xs[3], va_y, cw, va_h, G1, G4, sw=sw_key, rx=va_h / 2)
    centred(g, xs[3], va_y, cw, va_h, "E4", 16.5, 600, G5)
    g.arrow(cs[3], va_y + va_h + 3, cs[3], kv_y - 4, G4, sw_key)

    # KV cache (shrunk to first 3 columns) + E4 carved out on column 4
    kv_w = xs[2] + cw - xs[0]
    g.rect(xs[0], kv_y, kv_w, kv_h, N1, N3, sw=sw, rx=0)
    centred(g, xs[0], kv_y, kv_w, kv_h, "KV cache  (shrunk)", 15.0, 500, INK2)
    g.rect(xs[3], kv_y, cw, kv_h, G1, G4, sw=sw_key, rx=0)
    centred(g, xs[3], kv_y, cw, kv_h, "E4", 16.5, 600, G5)

    # Compact host-RAM ring backup pill feeding E4 weights from the right edge of col 3/4
    # Place neatly inside the open gap between ph_y and va_y? No, place a crisp bottom-right callout or top-right?
    # Better: put a neat Host RAM pill overlapping the open space at (xs[3]-58, ph_y) -> wait, scratch label is at cs[2]+12..xs[3]-10.
    # Let's check coordinates: cs[2] = 48+16+2*94.5+41.25 = 294.25; xs[3] = 347.5; cs[3] = 388.75.
    # There's open space below KV? No, gh=268 -> gy0+gh=280, kv_y+kv_h=248 -> 32px left!
    # Even cleaner: put Host RAM ring pill neatly centered at y=256..288 right below E4? Or shrink GPU box slightly so Host RAM sits cleanly to the right of GPU HBM!
    # Let's keep Host RAM clean right inside the bottom-left/bottom-right? Wait: look at x=48..346 vs x=347..446!
    # If we put Host RAM ring as a small clean pill at bottom of caption line? No, put it at y=262 (outside GPU box, below E4) with an upward green arrow into E4!
    # Wait: let's shift the whole GPU box up 4 px and give Host RAM its own clean horizontal strip below GPU HBM!
    return _panel_spares_clean()


def _panel_spares_clean() -> str:
    """Clean VA -> HBM + Host RAM ring layout with zero crowding."""
    g = Svg(PW, PH)
    sw, sw_key = 1.4, 1.8

    gx0, gy0, gw, gh = 48.0, 8.0, 398.0, 214.0
    g.rect(gx0, gy0, gw, gh, WHITE, BORDER, sw=1.2, rx=10)
    mono_caps(g, gx0 + 14, gy0 + 20, "SURVIVOR GPU  (FAILOVER)", INK, 12.0)

    va_y, va_h = 42.0, 34.0
    ph_y, ph_h = 108.0, 42.0
    kv_y, kv_h = 162.0, 46.0
    mono_caps(g, 6.0, va_y + va_h / 2, "VA", INK2, 12.5)
    mono_caps(g, 6.0, (ph_y + kv_y + kv_h) / 2, "HBM", INK2, 12.5)

    pad, cgap = 14.0, 11.0
    cw = (gw - 2 * pad - 3 * cgap) / 4.0  # 84.25
    xs = [gx0 + pad + j * (cw + cgap) for j in range(4)]
    cs = [x + cw / 2 for x in xs]

    for j in range(2):
        g.rect(xs[j], va_y, cw, va_h, WHITE, N3, sw=sw, rx=va_h / 2)
        centred(g, xs[j], va_y, cw, va_h, f"E{j}", 15.0, 500, INK2)
        g.rect(xs[j], ph_y, cw, ph_h, WHITE, N3, sw=sw, rx=0)
        centred(g, xs[j], ph_y, cw, ph_h, f"E{j}", 15.0, 500, INK2)
        g.arrow(cs[j], va_y + va_h + 3, cs[j], ph_y - 4, N3, sw)

    # Unused spare -> thin scratch tile sliver
    g.rect(xs[2], va_y, cw, va_h, WHITE, N3, sw=sw, rx=va_h / 2, dash=DASH_FINE)
    centred(g, xs[2], va_y, cw, va_h, "Spare", 14.5, 500, N4)
    sc_w = 12.0
    g.arrow(cs[2], va_y + va_h + 3, cs[2], ph_y - 4, N3, sw, dash=DASH_FINE)
    g.rect(cs[2] - sc_w / 2, ph_y, sc_w, ph_h, WHITE, N3, sw=sw, rx=0)
    g.text(cs[2] + sc_w / 2 + 5, baseline(ph_y + ph_h / 2, 11.5), "scratch", 11.5, 400, MUTED)

    # Restored spare E4: VA pill -> pages borrowed from KV cache
    g.rect(xs[3], va_y, cw, va_h, G1, G4, sw=sw_key, rx=va_h / 2)
    centred(g, xs[3], va_y, cw, va_h, "E4", 16.0, 600, G5)
    g.arrow(cs[3], va_y + va_h + 3, cs[3], kv_y - 4, G4, sw_key)

    kv_w = xs[2] + cw - xs[0]
    g.rect(xs[0], kv_y, kv_w, kv_h, N1, N3, sw=sw, rx=0)
    centred(g, xs[0], kv_y, kv_w, kv_h, "KV cache  (borrows pages)", 14.5, 500, INK2)
    g.rect(xs[3], kv_y, cw, kv_h, G1, G4, sw=sw_key, rx=0)
    centred(g, xs[3], kv_y, cw, kv_h, "E4", 16.0, 600, G5)

    # Below GPU box: Host RAM ring backup strip feeding E4 weights upward
    hy, hh = 248.0, 38.0
    mono_caps(g, 6.0, hy + hh / 2, "HOST", INK2, 12.5)
    g.rect(gx0, hy, gw, hh, N1, N3, sw=sw, rx=7)
    centred(g, gx0 + 12, hy, kv_w, hh, "Ring backup in /dev/shm", 14.5, 500, INK2)
    g.rect(xs[3], hy + 5, cw, hh - 10, G1, G4, sw=1.4, rx=5)
    centred(g, xs[3], hy + 5, cw, hh - 10, "E4 copy", 13.5, 600, G5)
    # Upward green arrow from Host E4 copy straight into HBM E4
    g.arrow(cs[3], hy + 2, cs[3], kv_y + kv_h + 4, G4, sw_key)
    g.text(cs[3] - 10, baseline((kv_y + kv_h + hy) / 2 + 1, 12.5), "copy", 12.5, 600, G5, "end")

    g.text(PW / 2, baseline(314.0, 15.0), "Scratch tiles while healthy; VMM-backed on failover", 15.0, 400, MUTED, "middle")
    return g.render()


def panel_late_writes() -> str:
    """Mini version of late_writes.py + fresh-pages remap at fixed VA."""
    g = Svg(PW, PH)
    sw, sw_key = 1.4, 1.8

    # Top: Fixed VA pill (left) + Removed rank (right)
    va_x, va_y, va_w, va_h = 14.0, 22.0, 214.0, 42.0
    g.rect(va_x, va_y, va_w, va_h, WHITE, INK, sw=sw_key, rx=va_h / 2)
    centred(g, va_x, va_y, va_w, va_h, "All-to-all buffer  (fixed VA)", 14.5, 600, INK)

    dead_x, dead_w = 278.0, 168.0
    g.rect(dead_x, va_y, dead_w, va_h, R1, R4, sw=sw, rx=8, dash=DASH)
    centred(g, dead_x, va_y, dead_w, va_h, "Rank 2  (hung)", 14.5, 600, R5)

    # Row 1: FRESH PAGES receive buffer (3 active ranks R0, R1, R3 + Unused)
    bx0, bw = 14.0, 432.0
    y_fresh, bh = 112.0, 56.0
    mono_caps(g, bx0, y_fresh - 12, "FRESH PAGES  (ACTIVE SURVIVORS)", G5, 11.5)

    # Remap arrow from VA pill straight down into fresh buffer
    g.arrow(va_x + 76, va_y + va_h + 3, va_x + 76, y_fresh - 22, G4, sw_key)
    g.text(va_x + 86, baseline((va_y + va_h + y_fresh - 20) / 2, 13.0), "remap", 13.0, 600, G5)

    # Draw 4 slices inside fresh buffer: R0, R1, R3 (active, 116px each) + Unused (84px)
    slices_fresh = [("R0", 116.0, True), ("R1", 116.0, True), ("R3", 116.0, True), ("Unused", 84.0, False)]
    cx = bx0
    for lab, w, active in slices_fresh:
        g.rect(cx, y_fresh, w, bh, G1 if active else N1, G4 if active else N2, sw=1.5 if active else 1.2, rx=0)
        centred(g, cx, y_fresh, w, bh, lab, 15.0 if active else 13.5, 600 if active else 500, G5 if active else N4)
        cx += w

    # Row 2: OLD PAGES receive buffer (old offsets R0 | R1 | R2 | R3)
    y_old = 224.0
    mono_caps(g, bx0, y_old - 12, "OLD PAGES  (NOBODY READS)", MUTED, 11.5)
    slices_old = [("R0", 90.0, False), ("R1", 90.0, False), ("R2", 90.0, True), ("R3", 90.0, False), ("Unused", 72.0, False)]
    cx = bx0
    r2_mid = 0.0
    for lab, w, is_r2 in slices_old:
        if is_r2:
            r2_mid = cx + w / 2
            g.rect(cx, y_old, w, bh, R2, R4, sw=1.6, rx=0, dash=DASH)
            centred(g, cx, y_old, w, bh, lab, 15.0, 600, R5)
        else:
            g.rect(cx, y_old, w, bh, N1, N2, sw=1.2, rx=0)
            centred(g, cx, y_old, w, bh, lab, 14.0 if lab != "Unused" else 13.0, 500, N4)
        cx += w

    # Red dashed late-write path from Rank 2 around the right edge (bypassing Fresh pages!) straight into Old R2!
    # Route cleanly: from bottom of Rank 2 (x=392, y=64) straight down through the Unused right margin? No, route down the right of fresh buffer or straight down at x=450 -> wait!
    # Even cleaner: put Unused on the right of Fresh (x=362..446), route along x=452 outside fresh, or better: make buffers slightly narrower (bw=404) so Rank 2's red dashed line drops cleanly outside Fresh pages on the right, then turns left into Old R2!
    # Let's redraw with bw=392 so x=426 is a crisp dedicated right channel for the late write — zero crossing over Fresh pages!
    return _panel_late_writes_clean()


def _panel_late_writes_clean() -> str:
    g = Svg(PW, PH)
    sw, sw_key = 1.4, 1.8

    # Top row: Fixed VA pill (left) + Removed rank (right)
    va_x, va_y, va_w, va_h = 14.0, 18.0, 218.0, 40.0
    g.rect(va_x, va_y, va_w, va_h, WHITE, INK, sw=sw_key, rx=va_h / 2)
    centred(g, va_x, va_y, va_w, va_h, "All-to-all buffer  (fixed VA)", 14.5, 600, INK)

    dead_x, dead_w = 270.0, 176.0
    g.rect(dead_x, va_y, dead_w, va_h, R1, R4, sw=sw, rx=8, dash=DASH)
    centred(g, dead_x, va_y, dead_w, va_h, "Removed rank 2", 14.5, 600, R5)

    # Fresh pages buffer (narrower so right margin x=408..452 is completely clear for Rank 2's late-write arrow)
    bx0 = 14.0
    y_fresh, bh = 112.0, 54.0
    mono_caps(g, bx0, y_fresh - 12, "FRESH PAGES  (ACTIVE SURVIVORS)", G5, 11.5)
    g.arrow(va_x + 76, va_y + va_h + 3, va_x + 76, y_fresh - 22, G4, sw_key)
    g.text(va_x + 86, baseline((va_y + va_h + y_fresh - 20) / 2, 13.0), "remap", 13.0, 600, G5)

    cx = bx0
    for lab, w, active in (("R0", 104.0, True), ("R1", 104.0, True), ("R3", 104.0, True), ("Unused", 72.0, False)):
        g.rect(cx, y_fresh, w, bh, G1 if active else N1, G4 if active else N2, sw=1.5 if active else 1.2, rx=0)
        centred(g, cx, y_fresh, w, bh, lab, 15.0 if active else 13.0, 600 if active else 500, G5 if active else N4)
        cx += w

    # Old pages buffer
    y_old = 224.0
    mono_caps(g, bx0, y_old - 12, "OLD PAGES  (NOBODY READS)", MUTED, 11.5)
    cx = bx0
    r2_cx = 0.0
    for lab, w, is_r2 in (("R0", 80.0, False), ("R1", 80.0, False), ("R2", 80.0, True), ("R3", 80.0, False), ("Unused", 64.0, False)):
        if is_r2:
            r2_cx = cx + w / 2
            g.rect(cx, y_old, w, bh, R2, R4, sw=1.6, rx=0, dash=DASH)
            centred(g, cx, y_old, w, bh, lab, 15.0, 600, R5)
        else:
            g.rect(cx, y_old, w, bh, N1, N2, sw=1.2, rx=0)
            centred(g, cx, y_old, w, bh, lab, 14.0 if lab != "Unused" else 12.5, 500, N4)
        cx += w

    # Clean dashed red ortho arrow: down the clear right channel (x=428) around Fresh pages, then left into Old R2!
    rx = 426.0
    mid_y = 194.0
    # Draw dashed polyline + arrowhead into top of Old R2
    g.line(rx, va_y + va_h + 3, rx, mid_y, R4, 1.8, dash=DASH)
    g.line(rx, mid_y, r2_cx, mid_y, R4, 1.8, dash=DASH)
    g.arrow(r2_cx, mid_y, r2_cx, y_old - 4, R4, 1.8, dash=DASH)
    g.text(rx - 8, baseline(140.0, 12.5), "late", 12.5, 600, R4, "end")
    g.text(rx - 8, baseline(155.0, 12.5), "write", 12.5, 600, R4, "end")
    # Actually x=398 is end of Fresh buffer (14+384=398), rx=426 -> space between 398 and 426 is 28px.
    # Better: put label "late write" cleanly along the horizontal segment at y=194 (between Fresh bottom 166 and Old header 212)!
    return _panel_late_writes_final()


def _panel_late_writes_final() -> str:
    g = Svg(PW, PH)
    sw, sw_key = 1.4, 1.8

    # Top row: Fixed VA pill (left) + Removed rank (right)
    va_x, va_y, va_w, va_h = 14.0, 16.0, 224.0, 40.0
    g.rect(va_x, va_y, va_w, va_h, WHITE, INK, sw=sw_key, rx=va_h / 2)
    centred(g, va_x, va_y, va_w, va_h, "All-to-all buffer  (fixed VA)", 14.5, 600, INK)

    dead_x, dead_w = 276.0, 170.0
    g.rect(dead_x, va_y, dead_w, va_h, R1, R4, sw=sw, rx=8, dash=DASH)
    centred(g, dead_x, va_y, dead_w, va_h, "Removed rank 2", 14.5, 600, R5)

    # Fresh pages buffer (width 392: x=14..406)
    bx0 = 14.0
    y_fresh, bh = 108.0, 52.0
    mono_caps(g, bx0, y_fresh - 12, "FRESH PAGES  (ACTIVE SURVIVORS)", G5, 11.5)
    g.arrow(va_x + 76, va_y + va_h + 3, va_x + 76, y_fresh - 22, G4, sw_key)
    g.text(va_x + 86, baseline((va_y + va_h + y_fresh - 20) / 2, 13.0), "remap", 13.0, 600, G5)

    cx = bx0
    for lab, w, active in (("R0", 106.0, True), ("R1", 106.0, True), ("R3", 106.0, True), ("Unused", 74.0, False)):
        g.rect(cx, y_fresh, w, bh, G1 if active else N1, G4 if active else N2, sw=1.5 if active else 1.2, rx=0)
        centred(g, cx, y_fresh, w, bh, lab, 15.0 if active else 13.0, 600 if active else 500, G5 if active else N4)
        cx += w

    # Old pages buffer (width 392: x=14..406)
    y_old = 228.0
    mono_caps(g, bx0, y_old - 12, "OLD PAGES  (ISOLATED)", MUTED, 11.5)
    cx = bx0
    r2_cx = 0.0
    for lab, w, is_r2 in (("R0", 82.0, False), ("R1", 82.0, False), ("R2", 82.0, True), ("R3", 82.0, False), ("Unused", 64.0, False)):
        if is_r2:
            r2_cx = cx + w / 2
            g.rect(cx, y_old, w, bh, R2, R4, sw=1.6, rx=0, dash=DASH)
            centred(g, cx, y_old, w, bh, lab, 15.0, 600, R5)
        else:
            g.rect(cx, y_old, w, bh, N1, N2, sw=1.2, rx=0)
            centred(g, cx, y_old, w, bh, lab, 14.0 if lab != "Unused" else 12.5, 500, N4)
        cx += w

    # Dashed red route: down clear right channel x=428, left along y=190, down into Old R2!
    rx = 428.0
    mid_y = 190.0
    g.line(rx, va_y + va_h + 3, rx, mid_y, R4, 1.9, dash=DASH)
    g.line(rx, mid_y, r2_cx, mid_y, R4, 1.9, dash=DASH)
    g.arrow(r2_cx, mid_y, r2_cx, y_old - 4, R4, 1.9, dash=DASH)
    g.rect(306.0, mid_y - 10, 84.0, 20.0, WHITE, None, rx=0)
    g.text(348.0, baseline(mid_y, 13.0), "late write", 13.0, 600, R4, "middle")

    g.text(PW / 2, baseline(314.0, 15.0), "Old mapping stays isolated until removed rank exits", 15.0, 400, MUTED, "middle")
    return g.render()


def render_svg_png(svg_str: str, out_path: Path, zoom: float = 4.0) -> Path:
    svg_str = svg_str.replace('font-family="Inter"', f'font-family="{build.FONT}"')
    svg_str = svg_str.replace('font-family="JetBrains Mono"', f'font-family="{build.MONO}"')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    png = resvg_py.svg_to_bytes(
        svg_string=svg_str,
        zoom=zoom,
        font_dirs=[str(build.FIG_FONTS)],
        font_family=build.FONT,
    )
    out_path.write_bytes(bytes(png))
    return out_path


def main():
    cols = [
        ("Same CUDA graphs", panel_graphs(), "p1_v2_graphs", "No ~40 s recapture"),
        ("Unbacked spare slots", panel_spares(), "p1_v2_spares", "Full KV cache while healthy"),
        ("Fresh pages for late writes", panel_late_writes(), "p1_v2_late", "Woken rank can't corrupt peers"),
    ]

    d = build.Deck()
    s = d.titled(TITLE)

    gap = 1.35
    cw = (build.CONTENT_W - 2 * gap) / 3.0  # 11.1 in
    y_head = 5.25
    y_diag = 6.95
    diag_h = cw * (PH / PW)                 # 8.20 in
    y_pay = y_diag + diag_h + 0.9

    for i, (head, svg_str, key, payoff) in enumerate(cols):
        x = build.MARGIN_X + i * (cw + gap)
        png = render_svg_png(svg_str, CACHE_DIR / f"{key}.png", zoom=4.0)
        build.text_box(s, x, y_head, cw, 1.2, [head], 46, color=build.INK, bold=True)
        s.shapes.add_picture(str(png), Inches(x), Inches(y_diag), Inches(cw), Inches(diag_h))
        build.hairline(s, x, y_pay - 0.35, x + cw, build.RULE, 1.5)
        build.text_box(s, x, y_pay, cw, 1.5, [payoff], 38, color=build.GRAY)
    build.set_notes(s, NOTES)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    d.prs.save(str(OUT_PPTX))
    print(f"wrote {OUT_PPTX}")

    # Full-slide preview PNG
    S = 48.0
    W, H = int(build.SLIDE_W * S), int(build.SLIDE_H * S)
    px = lambda inches: inches * S
    pt = lambda p: p * (S / 72.0)

    def esc(t):
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="{px(build.MARGIN_X):.1f}" y="{px(build.TITLE_Y) + pt(build.TITLE_PT)*0.85:.1f}" '
        f'font-family="{build.FONT}" font-size="{pt(build.TITLE_PT):.1f}" fill="{INK}">{esc(TITLE)}</text>',
    ]
    for i, (head, svg_str, _, payoff) in enumerate(cols):
        x = build.MARGIN_X + i * (cw + gap)
        parts.append(
            f'<text x="{px(x):.1f}" y="{px(y_head) + pt(46)*0.85:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(46):.1f}" font-weight="600" fill="{INK}">{esc(head)}</text>'
        )
        inner = svg_str.replace('font-family="Inter"', f'font-family="{build.FONT}"')
        inner = inner.replace('font-family="JetBrains Mono"', f'font-family="{build.MONO}"')
        # Namespace any marker/clip ids inside each nested svg
        inner = re.sub(r'\bid="([^"]+)"', rf'id="p{i}_\1"', inner)
        inner = re.sub(r'url\(#([^)]+)\)', rf'url(#p{i}_\1)', inner)
        inner = re.sub(r'\s+width="[^"]*"\s+height="[^"]*"', '', inner, count=1)
        inner = inner.replace('<svg ', f'<svg x="{px(x):.1f}" y="{px(y_diag):.1f}" width="{px(cw):.1f}" height="{px(diag_h):.1f}" ', 1)
        parts.append(inner)
        parts.append(
            f'<line x1="{px(x):.1f}" y1="{px(y_pay-0.35):.1f}" x2="{px(x+cw):.1f}" y2="{px(y_pay-0.35):.1f}" '
            f'stroke="#E4E4E7" stroke-width="{pt(1.5):.2f}"/>'
        )
        parts.append(
            f'<text x="{px(x):.1f}" y="{px(y_pay) + pt(38)*0.9:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(38):.1f}" fill="{MUTED}">{esc(payoff)}</text>'
        )
    parts.append("</svg>")
    render_svg_png("".join(parts), OUT_PNG, zoom=1.0)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
