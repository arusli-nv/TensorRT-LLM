"""Phase 1 summary v3: 3 wide horizontal rows (Left: title + payoff; Right: large wide diagram)
so all three naturally-wide diagrams fill the 16:9 slide and stay readable from the back of a room.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_phase1_summary_v3.py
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
OUT_PPTX = OUT_DIR / "phase1_summary_v3_rows.pptx"
OUT_PNG = OUT_DIR / "phase1_summary_v3_rows.png"
CACHE_DIR = build.CACHE

TITLE = "Phase 1 summary"

# Each wide diagram uses viewBox 820 x 180 -> placed at 24.4 in x 5.36 in (huge, room-readable!)
DW, DH = 820.0, 180.0

NOTES = [
    "Quick 45-second recap of what Phase 1 solved on the GPU and memory side — full diagrams are in the midpoint deck, design doc, and appendix for this afternoon's whiteboard.",
    "First, keeping the same CUDA graphs: the graph replays the same kernels on fixed addresses every step; failover rewrites three small structures in place while idle — the slot table, the active rank mask, and a pinned-host abort flag.",
    "Second, unbacked spare slots and host-RAM ring backup: spare virtual slots map a shared scratch tile while healthy so the KV cache stays full; on failover, survivors borrow KV pages via CUDA VMM and copy only lost experts from the neighbor node's host copy.",
    "Third, fresh pages for late writes: a removed rank that wakes up late still holds old NVLink mappings; remapping the all-to-all buffer onto fresh physical pages at the same virtual address isolates its late writes.",
    "With that in place, here is what Phase 2 had to build on the coordination and startup side to bring failed ranks back.",
    build.EXTRA,
    "Full Phase 1 diagrams are in the appendix / whiteboard deck (Keeping the same CUDA graphs, Spare expert slots, Ring backup in host RAM, Late NVLink writes).",
    "Unbacked spare slots map shared scratch tiles while healthy (at most 42 MiB/GPU); fresh all-to-all pages borrow 3.77 GB/survivor from KV cache on DeepSeek-R1 until the old process exits.",
]


def mono_caps(g, x, y, s, col, size=13.5, anchor="start"):
    g.text(x, baseline(y, size), s, size, 500, col, anchor, mono=True, tracking=0.45)


def row_graphs() -> str:
    """Wide 820 x 180: Left = CUDA graph replay loop; Right = fixed-address cell strips."""
    g = Svg(DW, DH)
    sw = 1.5

    # Left half: CUDA graph replay loop (x=8..318)
    loop_y, ky, kh = 32.0, 62.0, 52.0
    stages = [(10.0, 88.0, "Routing"), (116.0, 102.0, "All-to-all"), (236.0, 78.0, "GEMMs")]
    for i, (x, w, lab) in enumerate(stages):
        g.rect(x, ky, w, kh, WHITE, N3, sw=sw, rx=8)
        centred(g, x, ky, w, kh, lab, 16.5, 500, INK2)
        if i + 1 < len(stages):
            g.arrow(x + w + 3, ky + kh / 2, stages[i + 1][0] - 3, ky + kh / 2, N3, sw)
    c0 = stages[0][0] + stages[0][1] / 2
    c2 = stages[2][0] + stages[2][1] / 2
    g.ortho_arrow([(c2, ky - 3), (c2, loop_y), (c0, loop_y), (c0, ky - 4)], N3, sw, r=8)
    g.rect((c0 + c2) / 2 - 78, loop_y - 10, 156, 20, WHITE, None, rx=0)
    mono_caps(g, (c0 + c2) / 2, loop_y, "REPLAY EVERY STEP", N4, 12.5, "middle")
    g.text((10 + 314) / 2, baseline(144.0, 14.5), "reads fixed addresses", 14.5, 400, MUTED, "middle")

    # Connector arrow from graph to tables
    g.arrow(324.0, ky + kh / 2, 368.0, ky + kh / 2, N3, 1.8)

    # Right half: 3 cell strips (x=380..810)
    br_y = 22.0
    title_y = 48.0
    key_y = 74.0
    cell_y, cw, ch = 88.0, 42.0, 48.0

    slot_x = 380.0     # 4 cells -> 168 (380..548)
    mask_x = 574.0     # 4 cells -> 168 (574..742)
    abort_x = 768.0    # 1 cell  -> 42  (768..810)
    slot_c = slot_x + 2 * cw
    mask_c = mask_x + 2 * cw
    abort_c = abort_x + cw / 2

    def bracket(x1, x2, label):
        g.line(x1, br_y + 7, x1, br_y, N3, 1.2, cap="butt")
        g.line(x1, br_y, x2, br_y, N3, 1.2, cap="butt")
        g.line(x2, br_y, x2, br_y + 7, N3, 1.2, cap="butt")
        lx = (x1 + x2) / 2
        lw = len(label) * 8.2 + 16
        g.rect(lx - lw / 2, br_y - 8, lw, 16, WHITE, None, rx=0)
        mono_caps(g, lx, br_y, label, MUTED, 12.0, "middle")

    bracket(slot_x, mask_x + 4 * cw, "GPU HBM")
    bracket(abort_x - 10, abort_x + cw + 10, "HOST")

    mono_caps(g, slot_c, title_y, "SLOT TABLE", INK, 13.5, "middle")
    mono_caps(g, mask_c, title_y, "RANK MASK", INK, 13.5, "middle")
    mono_caps(g, abort_c, title_y, "ABORT", INK, 13.5, "middle")

    def strip(x0, keys, vals, changed, kind):
        fill, st, col = (G1, G4, G5) if kind == "green" else (R1, R4, R5)
        for k, (key, v) in enumerate(zip(keys, vals)):
            x, hot = x0 + k * cw, k in changed
            if key is not None:
                g.text(x + cw / 2, baseline(key_y, 14.0), key, 14.0, 600 if hot else 500,
                       INK if hot else MUTED, "middle")
            if not hot:
                g.rect(x, cell_y, cw, ch, WHITE, N2, sw=sw, rx=0)
                centred(g, x, cell_y, cw, ch, str(v), 18.0, 500, N4, mono=True)
        for k in changed:
            x = x0 + k * cw
            g.rect(x, cell_y, cw, ch, fill, st, sw=1.8, rx=0)
            centred(g, x, cell_y, cw, ch, str(vals[k]), 18.0, 600, col, mono=True)
        return [x0 + k * cw + cw / 2 for k in sorted(changed)]

    hot = strip(slot_x, ["E0", "E1", "E4", "E5"], [0, 1, 2, 5], {2, 3}, "green")
    hot += strip(mask_x, ["0", "1", "2", "3"], [1, 1, 0, 1], {2}, "red")
    hot += strip(abort_x, [None], [1], {0}, "red")

    bus_y = 158.0
    g.line(min(hot), bus_y, max(hot), bus_y, N3, 1.4)
    for hx in hot:
        g.arrow(hx, bus_y, hx, cell_y + ch + 4, N3, 1.4)
    g.text(min(hot) - 12, baseline(bus_y, 13.5), "CPU rewrites while idle", 13.5, 400, MUTED, "end")
    return g.render()


def row_spares() -> str:
    """Wide 820 x 180: Left = Survivor GPU (VA pills -> HBM blocks + scratch + KV borrow); Right = Host RAM ring."""
    g = Svg(DW, DH)
    sw, sw_key = 1.5, 1.9

    # Left margin row labels
    va_y, va_h = 16.0, 36.0
    ph_y, ph_h = 74.0, 42.0
    kv_y, kv_h = 124.0, 44.0
    mono_caps(g, 4.0, va_y + va_h / 2, "VA", INK2, 13.5)
    mono_caps(g, 4.0, (ph_y + kv_y + kv_h) / 2, "HBM", INK2, 13.5)

    # GPU container
    gx0, gy0, gw, gh = 52.0, 4.0, 492.0, 172.0
    g.rect(gx0, gy0, gw, gh, WHITE, BORDER, sw=1.2, rx=10)

    pad, cgap = 18.0, 14.0
    cw = (gw - 2 * pad - 3 * cgap) / 4.0  # 103.5
    xs = [gx0 + pad + j * (cw + cgap) for j in range(4)]
    cs = [x + cw / 2 for x in xs]

    # Active experts E0, E1
    for j in range(2):
        g.rect(xs[j], va_y, cw, va_h, WHITE, N3, sw=sw, rx=va_h / 2)
        centred(g, xs[j], va_y, cw, va_h, f"E{j}", 16.5, 500, INK2)
        g.rect(xs[j], ph_y, cw, ph_h, WHITE, N3, sw=sw, rx=0)
        centred(g, xs[j], ph_y, cw, ph_h, f"E{j}", 16.5, 500, INK2)
        g.arrow(cs[j], va_y + va_h + 2, cs[j], ph_y - 4, N3, sw)

    # Unused spare -> thin scratch sliver
    g.rect(xs[2], va_y, cw, va_h, WHITE, N3, sw=sw, rx=va_h / 2, dash=DASH_FINE)
    centred(g, xs[2], va_y, cw, va_h, "Spare", 16.0, 500, N4)
    sc_w = 14.0
    g.arrow(cs[2], va_y + va_h + 2, cs[2], ph_y - 4, N3, sw, dash=DASH_FINE)
    g.rect(cs[2] - sc_w / 2, ph_y, sc_w, ph_h, WHITE, N3, sw=sw, rx=0)
    g.text(cs[2] + sc_w / 2 + 6, baseline(ph_y + ph_h / 2, 13.0), "scratch", 13.0, 400, MUTED)

    # Restored spare E4: VA pill -> pages borrowed from KV cache
    g.rect(xs[3], va_y, cw, va_h, G1, G4, sw=sw_key, rx=va_h / 2)
    centred(g, xs[3], va_y, cw, va_h, "E4", 17.5, 600, G5)
    g.arrow(cs[3], va_y + va_h + 2, cs[3], kv_y - 4, G4, sw_key)

    kv_w = xs[2] + cw - xs[0]
    g.rect(xs[0], kv_y, kv_w, kv_h, N1, N3, sw=sw, rx=0)
    centred(g, xs[0], kv_y, kv_w, kv_h, "KV cache  (lends pages on failover)", 15.0, 500, INK2)
    g.rect(xs[3], kv_y, cw, kv_h, G1, G4, sw=sw_key, rx=0)
    centred(g, xs[3], kv_y, cw, kv_h, "E4", 17.5, 600, G5)

    # Right side: Host RAM ring backup box + horizontal green copy arrow directly into HBM E4!
    hx, hy, hw, hh = 632.0, 62.0, 180.0, 108.0
    g.rect(hx, hy, hw, hh, N1, N3, sw=sw, rx=10)
    mono_caps(g, hx + hw / 2, hy + 24, "HOST RAM", INK, 13.5, "middle")
    g.text(hx + hw / 2, baseline(hy + 48, 14.5), "Ring backup", 14.5, 400, MUTED, "middle")
    g.rect(hx + 22, hy + 64, hw - 44, 32, G1, G4, sw=1.5, rx=6)
    centred(g, hx + 22, hy + 64, hw - 44, 32, "E4 weights", 14.5, 600, G5)

    # Arrow from Host RAM E4 straight left into GPU HBM E4
    ay = kv_y + kv_h / 2
    g.arrow(hx - 4, ay, xs[3] + cw + 5, ay, G4, 2.0)
    g.text((hx + xs[3] + cw) / 2, baseline(ay - 12, 14.0), "copy", 14.0, 600, G5, "middle")
    return g.render()


def row_late_writes() -> str:
    """Wide 820 x 180: Left = Fixed VA -> Fresh pages (top) & Old pages (bottom); Right = Removed rank 2 late write."""
    g = Svg(DW, DH)
    sw, sw_key = 1.5, 1.9

    # Left: Fixed VA pill aligned with Fresh pages bar
    va_x, va_y, va_w, va_h = 8.0, 34.0, 154.0, 48.0
    g.rect(va_x, va_y, va_w, va_h, WHITE, INK, sw=sw_key, rx=va_h / 2)
    centred(g, va_x, va_y, va_w, va_h, "Fixed VA", 17.0, 600, INK)

    # Middle: Fresh pages bar (top) + Old pages bar (bottom)
    bx0 = 236.0
    bh = 48.0
    y_fresh = 34.0
    y_old = 118.0

    # Remap arrow: Fixed VA -> Fresh pages
    g.arrow(va_x + va_w + 4, y_fresh + bh / 2, bx0 - 5, y_fresh + bh / 2, G4, 2.0)
    g.text((va_x + va_w + bx0) / 2, baseline(y_fresh + bh / 2 - 13, 14.0), "remap", 14.0, 600, G5, "middle")

    mono_caps(g, bx0, y_fresh - 13, "FRESH PAGES  (ACTIVE SURVIVORS)", G5, 12.5)
    cx = bx0
    for lab, w, active in (("R0", 104.0, True), ("R1", 104.0, True), ("R3", 104.0, True), ("Unused", 76.0, False)):
        g.rect(cx, y_fresh, w, bh, G1 if active else N1, G4 if active else N2, sw=1.6 if active else 1.2, rx=0)
        centred(g, cx, y_fresh, w, bh, lab, 16.0 if active else 14.0, 600 if active else 500, G5 if active else N4)
        cx += w

    mono_caps(g, bx0, y_old - 13, "OLD PAGES  (ISOLATED)", MUTED, 12.5)
    cx = bx0
    r2_cx = 0.0
    for lab, w, is_r2 in (("R0", 80.0, False), ("R1", 80.0, False), ("R2", 80.0, True), ("R3", 80.0, False), ("Unused", 68.0, False)):
        if is_r2:
            r2_cx = cx + w / 2
            g.rect(cx, y_old, w, bh, R2, R4, sw=1.8, rx=0, dash=DASH)
            centred(g, cx, y_old, w, bh, lab, 16.0, 600, R5)
        else:
            g.rect(cx, y_old, w, bh, N1, N2, sw=1.2, rx=0)
            centred(g, cx, y_old, w, bh, lab, 15.0 if lab != "Unused" else 13.5, 500, N4)
        cx += w

    # Right: Removed rank 2 box -> dashed red late write straight left into Old pages R2!
    # Put Removed rank 2 cleanly aligned with Old pages (y=114), arrow goes from left of box into top/right of R2?
    # Better: put Removed rank 2 at top-right (y=34..82), dashed red arrow drops into the clear corridor between Fresh and Old (y=98) and turns down into R2!
    rx_box, rw_box = 656.0, 156.0
    g.rect(rx_box, y_fresh, rw_box, bh, R1, R4, sw=sw, rx=8, dash=DASH)
    centred(g, rx_box, y_fresh, rw_box, bh, "Removed R2", 16.0, 600, R5)

    # Dashed red route: down from center of Removed R2 to y=96, left to r2_cx, down into Old R2!
    start_x = rx_box + rw_box / 2
    mid_y = 97.0
    g.line(start_x, y_fresh + bh + 3, start_x, mid_y, R4, 2.0, dash=DASH)
    g.line(start_x, mid_y, r2_cx, mid_y, R4, 2.0, dash=DASH)
    g.arrow(r2_cx, mid_y, r2_cx, y_old - 4, R4, 2.0, dash=DASH)
    g.rect(534.0, mid_y - 11, 88.0, 22.0, WHITE, None, rx=0)
    g.text(578.0, baseline(mid_y, 14.0), "late write", 14.0, 600, R4, "middle")

    # Small muted note under Fixed VA on left
    g.text(va_x + va_w / 2, baseline(y_old + bh / 2, 14.0), "old mapping", 14.0, 400, MUTED, "middle")
    g.text(va_x + va_w / 2, baseline(y_old + bh / 2 + 18, 14.0), "drains safely", 14.0, 400, MUTED, "middle")
    return g.render()


def render_svg_png(svg_str: str, out_path: Path, zoom: float = 3.5) -> Path:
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
    rows = [
        ("Same CUDA graphs", "No ~40 s recapture", row_graphs(), "p1_v3_graphs"),
        ("Unbacked spare slots", "Full KV cache while healthy", row_spares(), "p1_v3_spares"),
        ("Fresh pages for late writes", "Woken rank can't corrupt peers", row_late_writes(), "p1_v3_late"),
    ]

    d = build.Deck()
    s = d.titled(TITLE)

    # Full-height 3-band layout filling [4.2, 21.1] -> 16.9 in usable height!
    x_left = build.MARGIN_X         # 2.0 in
    w_left = 10.6                   # 10.6 in for title + payoff
    x_diag = x_left + w_left + 0.8  # 13.4 in
    w_diag = build.SLIDE_W - build.MARGIN_X - x_diag  # 24.6 in!
    h_diag = w_diag * (DH / DW)     # 5.40 in!
    row_gap = 0.48
    total_h = 3 * h_diag + 2 * row_gap  # 17.16 in -> fits [4.0, 21.2] cleanly!
    y0 = 4.15

    for i, (head, payoff, svg_str, key) in enumerate(rows):
        ry = y0 + i * (h_diag + row_gap)
        if i > 0:
            div_y = ry - row_gap / 2
            build.hairline(s, x_left, div_y, build.MARGIN_X + build.CONTENT_W, build.RULE, 1.5)
        # Vertically center title + payoff in the left column
        ty = ry + (h_diag - 2.3) / 2
        build.text_box(s, x_left, ty, w_left, 1.2, [head], 46, color=build.INK, bold=True)
        build.text_box(s, x_left, ty + 1.15, w_left, 1.1, [payoff], 36, color=build.GRAY)

        png = render_svg_png(svg_str, CACHE_DIR / f"{key}.png", zoom=3.5)
        s.shapes.add_picture(str(png), Inches(x_diag), Inches(ry), Inches(w_diag), Inches(h_diag))

    build.set_notes(s, NOTES)
    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    d.prs.save(str(OUT_PPTX))
    print(f"wrote {OUT_PPTX}")

    # Exact full-slide preview PNG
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
    for i, (head, payoff, svg_str, _) in enumerate(rows):
        ry = y0 + i * (h_diag + row_gap)
        if i > 0:
            div_y = ry - row_gap / 2
            parts.append(
                f'<line x1="{px(x_left):.1f}" y1="{px(div_y):.1f}" x2="{px(build.MARGIN_X+build.CONTENT_W):.1f}" y2="{px(div_y):.1f}" '
                f'stroke="#E4E4E7" stroke-width="{pt(1.5):.2f}"/>'
            )
        ty = ry + (h_diag - 2.3) / 2
        parts.append(
            f'<text x="{px(x_left):.1f}" y="{px(ty) + pt(46)*0.85:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(46):.1f}" font-weight="600" fill="{INK}">{esc(head)}</text>'
        )
        parts.append(
            f'<text x="{px(x_left):.1f}" y="{px(ty + 1.15) + pt(36)*0.85:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(36):.1f}" fill="{MUTED}">{esc(payoff)}</text>'
        )
        inner = svg_str.replace('font-family="Inter"', f'font-family="{build.FONT}"')
        inner = inner.replace('font-family="JetBrains Mono"', f'font-family="{build.MONO}"')
        inner = re.sub(r'\bid="([^"]+)"', rf'id="r{i}_\1"', inner)
        inner = re.sub(r'url\(#([^)]+)\)', rf'url(#r{i}_\1)', inner)
        inner = re.sub(r'\s+width="[^"]*"\s+height="[^"]*"', '', inner, count=1)
        inner = inner.replace('<svg ', f'<svg x="{px(x_diag):.1f}" y="{px(ry):.1f}" width="{px(w_diag):.1f}" height="{px(h_diag):.1f}" ', 1)
        parts.append(inner)
    parts.append("</svg>")
    render_svg_png("".join(parts), OUT_PNG, zoom=1.0)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
