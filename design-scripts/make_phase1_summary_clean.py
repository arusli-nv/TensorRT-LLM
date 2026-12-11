"""Phase 1 summary — finalized minimal fixed-VA grid.

Flush-left / flush-right architectural alignment, physical vs virtual page precision,
no outer boxes, minimal text, room-readable scale.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_phase1_summary_clean.py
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
from svg_diagrams import (DASH, DASH_FINE, G1, G4, G5, INK, INK2, MUTED, N1, N2, N3, N4,
                          R1, R2, R4, R5, WHITE, Svg, baseline, centred)

OUT_DIR = build.HERE.parent.parent / "slides"
OUT_PPTX = OUT_DIR / "phase1_summary_clean.pptx"
OUT_PNG = OUT_DIR / "phase1_summary_clean.png"
CACHE_DIR = build.CACHE

TITLE = "Phase 1 Summary: Don\u2019t recapture CUDA graphs"

# Flush grid inside right diagram: left margin = 8, right margin = 812 (width 804)
DW, DH = 820.0, 540.0
L_EDGE, R_EDGE = 8.0, 812.0

NOTES = [
    "Quick 45-second recap of Phase 1: everything a surviving GPU touches stays behind fixed virtual addresses, so it keeps replaying the same CUDA graph without a ~40 second recapture.",
    "First, control tables: failover rewrites the slot table, active rank mask, and pinned-host abort flag in place while survivors are idle.",
    "Second, expert weights: spare slots reserve fixed virtual addresses backed only by shared scratch tiles while healthy, so the KV cache stays full; on failover they take physical pages from KV cache via CUDA VMM and load lost experts from host copies.",
    "Third, all-to-all buffers: on a removal, survivors remap the buffer's fixed virtual address to fresh physical pages so a woken rank's late NVLink writes land harmlessly in the old physical pages.",
    "Full diagrams are in the midpoint deck, design doc, and appendix for this afternoon's whiteboard. Now onto Phase 2.",
    build.EXTRA,
    "Unbacked spare slots map shared scratch tiles while healthy (at most 42 MiB/GPU); fresh all-to-all pages borrow 3.77 GB/survivor from KV cache on DeepSeek-R1 until the old process exits.",
    "Control-table fixed addresses: MoeLoadBalancer slot table (device), MoeExecutionState.active_rank_mask (device, 4x64-bit words), abort flag (pinned host, polled only after 100k cycles so healthy steps never read host memory).",
]


def mono_caps(g, x, y, s, col, size=14.0, anchor="start"):
    g.text(x, baseline(y, size), s, size, 500, col, anchor, mono=True, tracking=0.55)


def minimal_svg() -> str:
    """Borderless, flush-aligned stack: Same CUDA graph header -> 3 fixed-VA memory rows."""
    g = Svg(DW, DH)
    sw, sw_key = 1.6, 2.0

    # --- Top header: SAME CUDA GRAPH [Routing] -> [All-to-all] -> [GEMMs], flush L_EDGE..R_EDGE ---
    py, ph = 20.0, 50.0
    mono_caps(g, L_EDGE, py + ph / 2, "SAME CUDA GRAPH", INK, 15.0)
    # 3 stages right-aligned to R_EDGE=812: widths 162, 186, 152 with 44px arrow gaps -> total 588 -> starts at 224
    stages = [(224.0, 162.0, "Routing"), (430.0, 186.0, "All-to-all"), (660.0, 152.0, "GEMMs")]
    for i, (sx, swd, lab) in enumerate(stages):
        g.rect(sx, py, swd, ph, WHITE, INK, sw=1.5, rx=6)
        centred(g, sx, py, swd, ph, lab, 19.0, 500, INK)
        if i + 1 < len(stages):
            g.arrow(sx + swd + 7, py + ph / 2, stages[i + 1][0] - 7, py + ph / 2, N3, 1.8)

    # 3 open bands below y=98 (hairlines drawn full-width on top by slide for zero seam)
    b1_cy = 176.0
    b2_cy = 324.0
    b3_cy = 472.0

    # ========== ROW 1: Control tables — Slot table | Rank mask | Abort (flush L_EDGE..R_EDGE) ==========
    cw, ch = 58.0, 58.0
    cy1 = b1_cy - ch / 2 + 4.0

    def strip(x0, title, keys, vals, changed, kind, sub_note=None):
        fill, st, col = (G1, G4, G5) if kind == "green" else (R1, R4, R5)
        cx = x0 + len(vals) * cw / 2
        mono_caps(g, cx, cy1 - 21.0, title, MUTED, 13.5, "middle")
        for k, (key, v) in enumerate(zip(keys, vals)):
            x, hot = x0 + k * cw, k in changed
            if not hot:
                g.rect(x, cy1, cw, ch, WHITE, N2, sw=1.5, rx=0)
                centred(g, x, cy1, cw, ch, str(v), 21.0, 500, N4, mono=True)
        for k in changed:
            x = x0 + k * cw
            g.rect(x, cy1, cw, ch, fill, st, sw=2.0, rx=0)
            centred(g, x, cy1, cw, ch, str(vals[k]), 21.0, 600, col, mono=True)
        for k, key in enumerate(keys):
            if key is not None:
                hot = k in changed
                g.text(x0 + k * cw + cw / 2, baseline(cy1 + ch + 18, 14.0), key, 14.0,
                       600 if hot else 400, INK if hot else MUTED, "middle")
        if sub_note:
            g.text(cx, baseline(cy1 + ch + 18, 14.0), sub_note, 14.0, 400, MUTED, "middle")

    # Slot table: 4*58=232 (8..240); Rank mask: 4*58=232 (344..576); Abort: 58 (754..812 -> flush right!)
    strip(L_EDGE, "SLOT TABLE", ["E0", "E1", "E4", "E5"], [0, 1, 2, 5], {2, 3}, "green")
    strip(344.0, "RANK MASK", ["R0", "R1", "R2", "R3"], [1, 1, 0, 1], {2}, "red")
    strip(R_EDGE - cw, "ABORT", [None], [1], {0}, "red", sub_note="host")

    # ========== ROW 2: Expert weights — KV cache -> Spare slot E4 <- Host copies (flush L_EDGE..R_EDGE) ==========
    rh2 = 70.0
    ry2 = b2_cy - rh2 / 2

    # KV (8..198, w=190) --126px--> Spare E4 (324..514, w=190) <--114px-- Host copies (628..812, w=184)
    kv_x, kv_w = L_EDGE, 190.0
    g.rect(kv_x, ry2, kv_w, rh2, N1, N3, sw=sw, rx=0)  # sharp corners = physical memory
    centred(g, kv_x, ry2, kv_w, rh2, "KV cache", 20.0, 600, INK)

    sp_x, sp_w = 324.0, 190.0
    g.rect(sp_x, ry2, sp_w, rh2, G1, G4, sw=sw_key, rx=14, dash=DASH_FINE)
    centred(g, sp_x, ry2, sp_w, rh2, "Spare slot E4", 20.0, 600, G5)

    hr_x, hr_w = 628.0, R_EDGE - 628.0
    g.rect(hr_x, ry2, hr_w, rh2, N1, N3, sw=sw, rx=0)
    centred(g, hr_x, ry2, hr_w, rh2, "Host copies", 20.0, 600, INK)

    g.arrow(kv_x + kv_w + 8, b2_cy, sp_x - 8, b2_cy, G4, 2.2)
    g.text((kv_x + kv_w + sp_x) / 2, baseline(b2_cy - 17, 14.5), "physical pages", 14.5, 600, G5, "middle")

    g.arrow(hr_x - 8, b2_cy, sp_x + sp_w + 8, b2_cy, G4, 2.2)
    g.text((hr_x + sp_x + sp_w) / 2, baseline(b2_cy - 17, 14.5), "weights", 14.5, 600, G5, "middle")

    # ========== ROW 3: All-to-all buffers — Fresh physical pages | Old physical pages <- R2 (flush L_EDGE..R_EDGE) ==========
    rh3 = 64.0
    ry3 = b3_cy - rh3 / 2 + 6.0

    # Fresh physical pages: 3*96 = 288 (8..296)
    fx = L_EDGE
    mono_caps(g, fx + 144, ry3 - 19.0, "FRESH PHYSICAL PAGES", G5, 13.5, "middle")
    for lab, w in (("R0", 96.0), ("R1", 96.0), ("R3", 96.0)):
        g.rect(fx, ry3, w, rh3, G1, G4, sw=1.8, rx=0)
        centred(g, fx, ry3, w, rh3, lab, 19.0, 600, G5)
        fx += w

    # Old physical pages: 68 + 68 + 86 = 222 (366..588)
    ox = 366.0
    mono_caps(g, ox + 111, ry3 - 19.0, "OLD PHYSICAL PAGES", MUTED, 13.5, "middle")
    g.rect(ox, ry3, 68, rh3, N1, N2, sw=1.4, rx=0)
    centred(g, ox, ry3, 68, rh3, "R0", 17.5, 400, N4)
    g.rect(ox + 68, ry3, 68, rh3, N1, N2, sw=1.4, rx=0)
    centred(g, ox + 68, ry3, 68, rh3, "R1", 17.5, 400, N4)
    g.rect(ox + 136, ry3, 86, rh3, R2, R4, sw=1.9, rx=0, dash=DASH)
    centred(g, ox + 136, ry3, 86, rh3, "R2", 19.0, 600, R5)

    # Removed R2: flush right at R_EDGE=812 (704..812, w=108)
    rw_box = 108.0
    rx_box = R_EDGE - rw_box
    g.rect(rx_box, ry3, rw_box, rh3, R1, R4, sw=1.7, rx=6, dash=DASH)
    centred(g, rx_box, ry3, rw_box, rh3, "R2", 19.0, 600, R5)

    g.arrow(rx_box - 6, ry3 + rh3 / 2, ox + 222 + 6, ry3 + rh3 / 2, R4, 2.2, dash=DASH)
    g.text((rx_box + ox + 222) / 2, baseline(ry3 + rh3 / 2 - 17, 14.5), "late write", 14.5, 600, R4, "middle")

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
    svg_str = minimal_svg()
    diag_png = render_svg_png(svg_str, CACHE_DIR / "p1_clean.png", zoom=3.5)

    d = build.Deck()
    s = d.titled(TITLE)

    w_diag = 24.4
    h_diag = w_diag * (DH / DW)     # 16.07 in
    x_diag = build.SLIDE_W - build.MARGIN_X - w_diag  # 13.6 in
    y_diag = build.Deck.body_y(h_diag, title=True)    # ~4.6 in

    s.shapes.add_picture(str(diag_png), Inches(x_diag), Inches(y_diag), Inches(w_diag), Inches(h_diag))

    to_in = lambda y_svg: y_diag + (y_svg / DH) * h_diag
    x_left = build.MARGIN_X
    w_left = x_diag - x_left - 0.9  # 10.7 in
    x_right = build.MARGIN_X + build.CONTENT_W

    y_h0 = to_in(98.0)
    build.text_box(s, x_left, to_in(22.0) + 0.15, w_left, 1.3, [("Fixed virtual addresses", build.GRAY)], 40)

    items = [
        (176.0, "Control tables", "Rewrite slot table, rank mask, and abort flag in place."),
        (324.0, "Expert weights", "Spare slots take physical pages from KV and load host copies."),
        (472.0, "All-to-all buffers", "Remap to fresh physical pages so late writes hit old pages."),
    ]
    for cy_svg, head, body in items:
        ty = to_in(cy_svg) - 1.25
        build.text_box(s, x_left, ty, w_left, 1.0, [head], 46, color=build.INK, bold=True)
        build.text_box(s, x_left, ty + 1.05, w_left, 1.7, [body], 34, color=build.GRAY)

    # Seamless continuous rules on top
    build.hairline(s, x_left, y_h0, x_right, build.INK, 1.75)
    for y_div in (250.0, 398.0):
        build.hairline(s, x_left, to_in(y_div), x_right, build.RULE, 1.5)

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

    def wrap_lines(txt, max_chars):
        words, out, cur = txt.split(" "), [], ""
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
        f'<text x="{px(x_left):.1f}" y="{px(to_in(22.0) + 0.15) + pt(40)*0.85:.1f}" '
        f'font-family="{build.FONT}" font-size="{pt(40):.1f}" fill="{MUTED}">Fixed virtual addresses</text>',
    ]
    for cy_svg, head, body in items:
        ty = to_in(cy_svg) - 1.25
        parts.append(
            f'<text x="{px(x_left):.1f}" y="{px(ty) + pt(46)*0.85:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(46):.1f}" font-weight="600" fill="{INK}">{esc(head)}</text>'
        )
        for li, ln in enumerate(wrap_lines(body, 32)):
            parts.append(
                f'<text x="{px(x_left):.1f}" y="{px(ty + 1.05) + pt(34)*(0.9 + li*1.3):.1f}" '
                f'font-family="{build.FONT}" font-size="{pt(34):.1f}" fill="{MUTED}">{esc(ln)}</text>'
            )

    inner = svg_str.replace('font-family="Inter"', f'font-family="{build.FONT}"')
    inner = inner.replace('font-family="JetBrains Mono"', f'font-family="{build.MONO}"')
    inner = re.sub(r'\s+width="[^"]*"\s+height="[^"]*"', '', inner, count=1)
    inner = inner.replace('<svg ', f'<svg x="{px(x_diag):.1f}" y="{px(y_diag):.1f}" width="{px(w_diag):.1f}" height="{px(h_diag):.1f}" ', 1)
    parts.append(inner)
    parts.append(
        f'<line x1="{px(x_left):.1f}" y1="{px(y_h0):.1f}" x2="{px(x_right):.1f}" y2="{px(y_h0):.1f}" '
        f'stroke="{INK}" stroke-width="{pt(1.75):.2f}"/>'
    )
    for y_div in (250.0, 398.0):
        parts.append(
            f'<line x1="{px(x_left):.1f}" y1="{px(to_in(y_div)):.1f}" x2="{px(x_right):.1f}" y2="{px(to_in(y_div)):.1f}" '
            f'stroke="#E4E4E7" stroke-width="{pt(1.5):.2f}"/>'
        )
    parts.append("</svg>")
    render_svg_png("".join(parts), OUT_PNG, zoom=1.0)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
