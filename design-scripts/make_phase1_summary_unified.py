"""Phase 1 summary (Option 1 — Unified diagram):
One surviving GPU under a single captured CUDA graph, with 3 airy fixed-address bands
horizontally aligned 1-to-1 with 3 concise takeaways on the left.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_phase1_summary_unified.py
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
OUT_PPTX = OUT_DIR / "phase1_summary_unified.pptx"
OUT_PNG = OUT_DIR / "phase1_summary_unified.png"
CACHE_DIR = build.CACHE

TITLE = "Phase 1 summary"

# Unified right-hand diagram: 760 x 540 -> placed at 21.6 in x 15.35 in (spacious, big labels!)
DW, DH = 760.0, 540.0

NOTES = [
    "Quick 45-second recap of Phase 1: everything on a surviving GPU sits behind fixed virtual addresses, so the captured CUDA graph keeps replaying with zero recapture.",
    "One: failover rewrites three tiny tables in place while idle — the slot table, rank mask, and abort flag — saving the ~40 second recapture.",
    "Two: spare expert slots stay unbacked while healthy so the KV cache stays full; on failover they borrow KV pages via CUDA VMM and copy only lost experts from the host-RAM ring.",
    "Three: the all-to-all buffer remaps onto fresh physical pages at the same virtual address, so a woken rank's late NVLink writes land harmlessly in the old pages.",
    "Full diagrams are in the midpoint deck, design doc, and appendix for this afternoon's whiteboard. Now onto what Phase 2 had to build to bring failed ranks back.",
    build.EXTRA,
    "Unbacked spare slots map shared scratch tiles while healthy (at most 42 MiB/GPU); fresh all-to-all pages borrow 3.77 GB/survivor from KV cache on DeepSeek-R1 until the old process exits.",
]


def mono_caps(g, x, y, s, col, size=13.5, anchor="start"):
    g.text(x, baseline(y, size), s, size, 500, col, anchor, mono=True, tracking=0.5)


def unified_svg() -> str:
    g = Svg(DW, DH)
    sw, sw_key = 1.5, 1.9

    # --- Top bar: ONE Captured CUDA Graph (fixed addresses) ---
    gx0, gy0, gw, gh = 20.0, 12.0, 720.0, 76.0
    g.rect(gx0, gy0, gw, gh, N1, INK, sw=sw_key, rx=12)
    mono_caps(g, gx0 + 22, gy0 + 26, "CAPTURED CUDA GRAPH", INK, 13.5)
    g.text(gx0 + 22, baseline(gy0 + 52, 15.0), "replays the same fixed addresses every step", 15.0, 400, MUTED)

    # Compact stage pills on right side of graph bar
    py, ph = gy0 + 18, 40.0
    stages = [(402.0, 96.0, "Routing"), (516.0, 108.0, "All-to-all"), (642.0, 82.0, "GEMMs")]
    for i, (sx, swd, lab) in enumerate(stages):
        g.rect(sx, py, swd, ph, WHITE, N3, sw=1.3, rx=7)
        centred(g, sx, py, swd, ph, lab, 15.0, 500, INK2)
        if i + 1 < len(stages):
            g.arrow(sx + swd + 2, py + ph / 2, stages[i + 1][0] - 2, py + ph / 2, N3, 1.3)

    # Single downward arrow into the unified fixed-VA container
    cx_mid = gx0 + gw / 2
    box_y = 122.0
    g.arrow(cx_mid, gy0 + gh + 3, cx_mid, box_y - 5, INK2, 2.0)
    g.rect(cx_mid + 12, gy0 + gh + 7, 174, 20, WHITE, None, rx=0)
    mono_caps(g, cx_mid + 16, (gy0 + gh + box_y) / 2, "FIXED VIRTUAL ADDRS", MUTED, 12.0)

    # --- Main container: ONE Surviving GPU (3 airy horizontal bands) ---
    box_h = 406.0
    g.rect(gx0, box_y, gw, box_h, WHITE, BORDER, sw=1.4, rx=12)

    # Horizontal dividers inside container creating 3 equal airy bands (~135px each)
    b1_y = box_y + 18.0
    div1 = box_y + 136.0
    b2_y = div1 + 18.0
    div2 = box_y + 272.0
    b3_y = div2 + 18.0
    g.line(gx0 + 24, div1, gx0 + gw - 24, div1, "#E4E4E7", 1.3)
    g.line(gx0 + 24, div2, gx0 + gw - 24, div2, "#E4E4E7", 1.3)

    # ========== BAND 1: In-place control tables ==========
    mono_caps(g, gx0 + 24, b1_y + 10, "1.  CONTROL TABLES  (REWRITTEN IN PLACE)", INK, 12.5)
    cw, ch = 44.0, 44.0
    cy1 = b1_y + 46.0
    ky1 = cy1 - 14.0

    def strip(x0, title, keys, vals, changed, kind):
        fill, st, col = (G1, G4, G5) if kind == "green" else (R1, R4, R5)
        cx = x0 + len(vals) * cw / 2
        g.text(cx, baseline(ky1 - 2, 13.0), title, 13.0, 500, MUTED, "middle")
        for k, (key, v) in enumerate(zip(keys, vals)):
            x, hot = x0 + k * cw, k in changed
            if not hot:
                g.rect(x, cy1, cw, ch, WHITE, N2, sw=1.4, rx=0)
                centred(g, x, cy1, cw, ch, str(v), 17.5, 500, N4, mono=True)
        for k in changed:
            x = x0 + k * cw
            g.rect(x, cy1, cw, ch, fill, st, sw=1.8, rx=0)
            centred(g, x, cy1, cw, ch, str(vals[k]), 17.5, 600, col, mono=True)
        # tiny labels underneath for clarity
        for k, key in enumerate(keys):
            if key is not None:
                hot = k in changed
                g.text(x0 + k * cw + cw / 2, baseline(cy1 + ch + 14, 12.5), key, 12.5,
                       600 if hot else 400, INK if hot else MUTED, "middle")

    strip(gx0 + 28, "Slot table", ["E0", "E1", "E4", "E5"], [0, 1, 2, 5], {2, 3}, "green")
    strip(gx0 + 248, "Rank mask", ["R0", "R1", "R2", "R3"], [1, 1, 0, 1], {2}, "red")
    strip(gx0 + 474, "Abort flag (host)", [None], [1], {0}, "red")

    # Right caption in Band 1
    g.text(gx0 + 556, baseline(cy1 + 16, 14.5), "CPU updates", 14.5, 400, MUTED)
    g.text(gx0 + 556, baseline(cy1 + 36, 14.5), "while idle", 14.5, 400, MUTED)

    # ========== BAND 2: Unbacked spare slots + Host ring ==========
    mono_caps(g, gx0 + 24, b2_y + 10, "2.  SPARE SLOTS  (VMM-BACKED ONLY ON FAILOVER)", INK, 12.5)
    ry2 = b2_y + 34.0
    rh2 = 58.0

    # KV cache (lends pages) -> Spare slot E4 (green) <- Host RAM ring
    kv_x, kv_w = gx0 + 28, 224.0
    g.rect(kv_x, ry2, kv_w, rh2, N1, N3, sw=sw, rx=6)
    centred(g, kv_x, ry2, kv_w, rh2 - 16, "KV cache", 17.0, 600, INK)
    centred(g, kv_x, ry2 + 24, kv_w, rh2 - 26, "full while healthy", 13.5, 400, MUTED)

    sp_x, sp_w = kv_x + kv_w + 78.0, 150.0
    g.rect(sp_x, ry2, sp_w, rh2, G1, G4, sw=sw_key, rx=6, dash=DASH_FINE)
    centred(g, sp_x, ry2, sp_w, rh2 - 16, "Spare slot  E4", 16.5, 600, G5)
    centred(g, sp_x, ry2 + 24, sp_w, rh2 - 26, "scratch if unused", 13.0, 400, INK2)

    # Arrow KV -> Spare slot (lends pages)
    g.arrow(kv_x + kv_w + 4, ry2 + rh2 / 2, sp_x - 5, ry2 + rh2 / 2, G4, 2.0)
    g.text((kv_x + kv_w + sp_x) / 2, baseline(ry2 + rh2 / 2 - 13, 13.0), "pages", 13.0, 600, G5, "middle")

    # Host RAM ring backup -> Spare slot (weights)
    hr_x, hr_w = sp_x + sp_w + 78.0, 138.0
    g.rect(hr_x, ry2, hr_w, rh2, N1, N3, sw=sw, rx=8)
    centred(g, hr_x, ry2, hr_w, rh2 - 16, "Host ring", 16.5, 600, INK)
    centred(g, hr_x, ry2 + 24, hr_w, rh2 - 26, "in /dev/shm", 13.0, 400, MUTED)

    g.arrow(hr_x - 4, ry2 + rh2 / 2, sp_x + sp_w + 5, ry2 + rh2 / 2, G4, 2.0)
    g.text((hr_x + sp_x + sp_w) / 2, baseline(ry2 + rh2 / 2 - 13, 13.0), "weights", 13.0, 600, G5, "middle")

    # ========== BAND 3: Fresh pages for late writes ==========
    mono_caps(g, gx0 + 24, b3_y + 10, "3.  ALL-TO-ALL BUFFER  (FRESH PAGES AT SAME VA)", INK, 12.5)
    ry3 = b3_y + 34.0
    rh3 = 54.0

    # Left: Fresh pages bar (green: R0 | R1 | R3)
    fx = gx0 + 28
    for lab, w in (("R0", 88.0), ("R1", 88.0), ("R3", 88.0)):
        g.rect(fx, ry3, w, rh3, G1, G4, sw=1.6, rx=0)
        centred(g, fx, ry3, w, rh3, lab, 16.5, 600, G5)
        fx += w
    g.text(gx0 + 28 + 132, baseline(ry3 + rh3 + 16, 13.0), "Fresh pages  (survivors read)", 13.0, 500, G5, "middle")

    # Middle-right: Old pages (isolated) <- dashed red late write from Removed R2 directly into R2!
    ox = gx0 + 344
    ow = 176.0
    g.rect(ox, ry3, 52, rh3, N1, N2, sw=1.2, rx=0)
    centred(g, ox, ry3, 52, rh3, "R0", 14.0, 400, N4)
    g.rect(ox + 52, ry3, 52, rh3, N1, N2, sw=1.2, rx=0)
    centred(g, ox + 52, ry3, 52, rh3, "R1", 14.0, 400, N4)
    g.rect(ox + 104, ry3, 72, rh3, R2, R4, sw=1.7, rx=0, dash=DASH)
    centred(g, ox + 104, ry3, 72, rh3, "R2", 16.0, 600, R5)
    g.text(ox + ow / 2, baseline(ry3 + rh3 + 16, 13.0), "Old pages  (isolated)", 13.0, 400, MUTED, "middle")

    # Right: Removed R2 box with dashed red arrow straight left into Old pages
    rx_box = gx0 + 592
    rw_box = 104.0
    g.rect(rx_box, ry3, rw_box, rh3, R1, R4, sw=1.5, rx=8, dash=DASH)
    centred(g, rx_box, ry3, rw_box, rh3 - 16, "Rank 2", 15.5, 600, R5)
    centred(g, rx_box, ry3 + 22, rw_box, rh3 - 24, "wakes late", 12.5, 400, MUTED)

    g.arrow(rx_box - 4, ry3 + rh3 / 2, ox + ow + 5, ry3 + rh3 / 2, R4, 1.9, dash=DASH)
    g.text((rx_box + ox + ow) / 2, baseline(ry3 + rh3 / 2 - 13, 12.5), "late write", 12.5, 600, R4, "middle")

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
    svg_str = unified_svg()
    diag_png = render_svg_png(svg_str, CACHE_DIR / "p1_unified.png", zoom=3.5)

    d = build.Deck()
    s = d.titled(TITLE)

    # Diagram on right (spacious, centered vertically in body [4.3, 21.0])
    w_diag = 22.2
    h_diag = w_diag * (DH / DW)     # 15.77 in
    x_diag = build.SLIDE_W - build.MARGIN_X - w_diag  # 15.8 in
    y_diag = build.Deck.body_y(h_diag, title=True)    # ~4.76 in

    s.shapes.add_picture(str(diag_png), Inches(x_diag), Inches(y_diag), Inches(w_diag), Inches(h_diag))

    # Left column: 3 takeaways horizontally aligned with the 3 bands inside the GPU box!
    # Map SVG y -> slide inches: y_slide = y_diag + (y_svg / DH) * h_diag
    to_in = lambda y_svg: y_diag + (y_svg / DH) * h_diag
    x_left = build.MARGIN_X
    w_left = x_diag - x_left - 1.1  # 12.7 in

    # Anchor each takeaway cleanly at the vertical center of its band (bands at 122..258, 258..394, 394..528)
    items = [
        (190.0, "Same CUDA graphs", "Rewrite mask, abort flag, and slot table in place. No ~40 s recapture."),
        (326.0, "Unbacked spare slots", "Borrow KV pages and host-ring weights on failover. Full KV while healthy."),
        (461.0, "Fresh pages for late writes", "Remap all-to-all buffers at fixed VA so a woken rank can't corrupt peers."),
    ]
    for cy_svg, head, body in items:
        ty = to_in(cy_svg) - 1.45
        build.text_box(s, x_left, ty, w_left, 1.1, [head], 44, color=build.INK, bold=True)
        build.text_box(s, x_left, ty + 1.05, w_left, 2.0, [body], 34, color=build.GRAY)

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

    def wrap_lines(txt, max_chars):
        words, out, cur = txt.split(), [], ""
        for wd in words:
            if cur and len(cur) + 1 + len(wd) > max_chars:
                out.append(cur)
                cur = wd
            else:
                cur = f"{cur} {wd}".strip()
        if cur:
            out.append(cur)
        return out

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="{px(build.MARGIN_X):.1f}" y="{px(build.TITLE_Y) + pt(build.TITLE_PT)*0.85:.1f}" '
        f'font-family="{build.FONT}" font-size="{pt(build.TITLE_PT):.1f}" fill="{INK}">{esc(TITLE)}</text>',
    ]
    for cy_svg, head, body in items:
        ty = to_in(cy_svg) - 1.45
        parts.append(
            f'<text x="{px(x_left):.1f}" y="{px(ty) + pt(44)*0.85:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(44):.1f}" font-weight="600" fill="{INK}">{esc(head)}</text>'
        )
        for li, ln in enumerate(wrap_lines(body, 38)):
            parts.append(
                f'<text x="{px(x_left):.1f}" y="{px(ty + 1.05) + pt(34)*(0.9 + li*1.3):.1f}" '
                f'font-family="{build.FONT}" font-size="{pt(34):.1f}" fill="{MUTED}">{esc(ln)}</text>'
            )

    inner = svg_str.replace('font-family="Inter"', f'font-family="{build.FONT}"')
    inner = inner.replace('font-family="JetBrains Mono"', f'font-family="{build.MONO}"')
    inner = re.sub(r'\s+width="[^"]*"\s+height="[^"]*"', '', inner, count=1)
    inner = inner.replace('<svg ', f'<svg x="{px(x_diag):.1f}" y="{px(y_diag):.1f}" width="{px(w_diag):.1f}" height="{px(h_diag):.1f}" ', 1)
    parts.append(inner)
    parts.append("</svg>")
    render_svg_png("".join(parts), OUT_PNG, zoom=1.0)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
