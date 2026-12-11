"""Generate two options for the 'Phase 1 summary' slide in one 2-slide PPTX + PNG previews:
  Slide 1 (Option A): Minimal 3-row table (Goal | Solution | Payoff)
  Slide 2 (Option B): 3 purpose-built mini-diagrams side by side

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_phase1_summary.py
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

from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
import resvg_py

import build

OUT_DIR = build.HERE.parent.parent / "slides"
OUT_PPTX = OUT_DIR / "phase1_summary_options.pptx"
OUT_PNG_A = OUT_DIR / "phase1_summary_A_table.png"
OUT_PNG_B = OUT_DIR / "phase1_summary_B_diagrams.png"
CACHE_DIR = build.CACHE

TITLE = "Phase 1 summary"

# Colors matching svg_diagrams.py & build.py
HEX_INK = "#18181B"
HEX_INK2 = "#3F3F46"
HEX_GRAY = "#71717A"
HEX_LIGHT = "#A1A1AA"
HEX_RULE = "#E4E4E7"
HEX_BG_N = "#F4F4F5"
HEX_GREEN = "#2F7D18"
HEX_GREEN_BG = "#EFF7EC"
HEX_GREEN_BD = "#4D9A2A"
HEX_RED = "#DC2626"
HEX_RED_BG = "#FEF2F2"

NOTES = [
    "Quick 45-second recap of what Phase 1 solved on the GPU and memory side — details are in the midpoint deck, design doc, and appendix for this afternoon's whiteboard.",
    "First, keeping the same CUDA graphs: instead of recapturing (~40 s), failover rewrites three fixed-address structures in place while survivors are idle — the active rank mask, a pinned-host abort flag, and EPLB's expert-to-slot table.",
    "Second, unbacked spare slots and a host-RAM ring backup: healthy serving keeps no standby experts so the KV cache stays full; on failure, survivors borrow KV pages behind spare slots via CUDA VMM and copy only the lost experts from the neighbor node's host copy.",
    "Third, fencing late NVLink writes: a removed rank may still be alive and writing, so survivors remap all-to-all buffers onto fresh physical pages at the same virtual addresses, isolating late writes.",
    "With that in place, here is what Phase 2 had to build on the coordination and startup side to bring failed ranks back.",
    build.EXTRA,
    "Full Phase 1 diagrams are in the appendix / whiteboard deck (Keeping the same CUDA graphs, Spare expert slots, Ring backup in host RAM, Late NVLink writes).",
    "Unbacked spare slots map shared scratch tiles while healthy (at most 42 MiB/GPU); fresh all-to-all pages borrow 3.77 GB/survivor from KV cache on DeepSeek-R1 until the old process exits.",
]


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_svg_png(svg_str: str, out_path: Path, zoom: float = 3.0) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    png = resvg_py.svg_to_bytes(
        svg_string=svg_str,
        zoom=zoom,
        font_dirs=[str(build.FIG_FONTS)],
        font_family=build.FONT,
    )
    out_path.write_bytes(bytes(png))
    return out_path


def arrow_defs() -> str:
    return (
        "<defs>"
        f'<marker id="ah-ink" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{HEX_INK2}"/></marker>'
        f'<marker id="ah-grn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{HEX_GREEN}"/></marker>'
        f'<marker id="ah-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{HEX_RED}"/></marker>'
        "</defs>"
    )


def mini_svg_graphs() -> str:
    """Mini diagram 1: Fixed-address tables under the same CUDA graph (viewBox 440 x 320)."""
    W, H = 440, 320
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
         f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>', arrow_defs()]

    # Left: CUDA Graph box
    p.append(f'<rect x="12" y="42" width="128" height="214" rx="10" fill="{HEX_BG_N}" stroke="{HEX_INK}" stroke-width="2"/>')
    p.append(f'<text x="76" y="138" text-anchor="middle" font-family="{build.FONT}" font-size="21" font-weight="600" fill="{HEX_INK}">CUDA</text>')
    p.append(f'<text x="76" y="164" text-anchor="middle" font-family="{build.FONT}" font-size="21" font-weight="600" fill="{HEX_INK}">graph</text>')
    p.append(f'<text x="76" y="194" text-anchor="middle" font-family="{build.FONT}" font-size="14" fill="{HEX_GRAY}">fixed addresses</text>')

    # Right: 3 fixed-address structures
    rows = [
        (46, "Rank mask", "1  1  0  1", True),
        (124, "Abort flag", "pinned host", False),
        (202, "Slot table", "E4 in spare", False),
    ]
    for i, (y, label, val, is_mask) in enumerate(rows):
        cy = y + 28
        p.append(f'<line x1="140" y1="{cy}" x2="188" y2="{cy}" stroke="{HEX_INK2}" stroke-width="2" marker-end="url(#ah-ink)"/>')
        fill = HEX_GREEN_BG if i == 2 else "#FFFFFF"
        bd = HEX_GREEN_BD if i == 2 else HEX_INK
        p.append(f'<rect x="194" y="{y}" width="234" height="56" rx="8" fill="{fill}" stroke="{bd}" stroke-width="1.8"/>')
        p.append(f'<text x="210" y="{y+24}" font-family="{build.FONT}" font-size="17" font-weight="600" fill="{HEX_INK}">{esc(label)}</text>')
        if is_mask:
            # Draw 1 1 0 1 with 0 in red
            bits = [("1", HEX_INK2), ("1", HEX_INK2), ("0", HEX_RED), ("1", HEX_INK2)]
            bx = 210
            for b, col in bits:
                fw = "700" if b == "0" else "500"
                p.append(f'<text x="{bx}" y="{y+46}" font-family="{build.MONO}" font-size="15" font-weight="{fw}" fill="{col}">{b}</text>')
                bx += 26
        else:
            vc = HEX_GREEN if i == 2 else HEX_GRAY
            p.append(f'<text x="210" y="{y+45}" font-family="{build.MONO}" font-size="14" fill="{vc}">{esc(val)}</text>')

    p.append(f'<text x="{W/2:.0f}" y="296" text-anchor="middle" font-family="{build.FONT}" font-size="16" fill="{HEX_GRAY}">Rewritten in place while idle</text>')
    p.append("</svg>")
    return "".join(p)


def mini_svg_spares() -> str:
    """Mini diagram 2: Unbacked spare slots + host-RAM ring backup (viewBox 440 x 320)."""
    W, H = 440, 320
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
         f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>', arrow_defs()]

    # Left container: GPU HBM
    p.append(f'<rect x="12" y="28" width="212" height="236" rx="10" fill="#FFFFFF" stroke="{HEX_LIGHT}" stroke-width="1.6"/>')
    p.append(f'<text x="26" y="54" font-family="{build.MONO}" font-size="14" font-weight="600" fill="{HEX_GRAY}">GPU HBM</text>')

    # KV cache box
    p.append(f'<rect x="28" y="68" width="180" height="66" rx="8" fill="{HEX_BG_N}" stroke="{HEX_INK}" stroke-width="1.8"/>')
    p.append(f'<text x="118" y="107" text-anchor="middle" font-family="{build.FONT}" font-size="19" font-weight="600" fill="{HEX_INK}">KV cache</text>')

    # Arrow KV -> Spare slots (borrow pages)
    p.append(f'<line x1="118" y1="134" x2="118" y2="176" stroke="{HEX_GREEN}" stroke-width="2.2" marker-end="url(#ah-grn)"/>')
    p.append(f'<text x="128" y="160" font-family="{build.FONT}" font-size="13.5" fill="{HEX_GREEN}">borrow pages</text>')

    # Spare slots box
    p.append(f'<rect x="28" y="182" width="180" height="66" rx="8" fill="{HEX_GREEN_BG}" stroke="{HEX_GREEN_BD}" stroke-width="2" stroke-dasharray="6 4"/>')
    p.append(f'<text x="118" y="212" text-anchor="middle" font-family="{build.FONT}" font-size="18" font-weight="600" fill="{HEX_GREEN}">Spare slots</text>')
    p.append(f'<text x="118" y="234" text-anchor="middle" font-family="{build.FONT}" font-size="13.5" fill="{HEX_INK2}">unbacked if healthy</text>')

    # Right box: Host RAM ring backup
    p.append(f'<rect x="284" y="168" width="144" height="94" rx="10" fill="{HEX_BG_N}" stroke="{HEX_INK}" stroke-width="1.8"/>')
    p.append(f'<text x="356" y="206" text-anchor="middle" font-family="{build.FONT}" font-size="18" font-weight="600" fill="{HEX_INK}">Host RAM</text>')
    p.append(f'<text x="356" y="230" text-anchor="middle" font-family="{build.FONT}" font-size="14.5" fill="{HEX_GRAY}">ring backup</text>')

    # Arrow Host RAM -> Spare slots
    p.append(f'<line x1="284" y1="215" x2="214" y2="215" stroke="{HEX_GREEN}" stroke-width="2.2" marker-end="url(#ah-grn)"/>')
    p.append(f'<text x="249" y="203" text-anchor="middle" font-family="{build.FONT}" font-size="13.5" fill="{HEX_GREEN}">weights</text>')

    p.append(f'<text x="{W/2:.0f}" y="296" text-anchor="middle" font-family="{build.FONT}" font-size="16" fill="{HEX_GRAY}">Backed via CUDA VMM only on failover</text>')
    p.append("</svg>")
    return "".join(p)


def mini_svg_late_writes() -> str:
    """Mini diagram 3: Fresh physical pages behind fixed VA (viewBox 440 x 320)."""
    W, H = 440, 320
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
         f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>', arrow_defs()]

    # Top left: Fixed VA
    p.append(f'<rect x="18" y="34" width="194" height="66" rx="8" fill="{HEX_BG_N}" stroke="{HEX_INK}" stroke-width="2"/>')
    p.append(f'<text x="115" y="64" text-anchor="middle" font-family="{build.FONT}" font-size="18" font-weight="600" fill="{HEX_INK}">All-to-all buffer</text>')
    p.append(f'<text x="115" y="86" text-anchor="middle" font-family="{build.MONO}" font-size="13.5" fill="{HEX_GRAY}">same virtual addr</text>')

    # Arrow down to Fresh pages
    p.append(f'<line x1="115" y1="100" x2="115" y2="176" stroke="{HEX_GREEN}" stroke-width="2.2" marker-end="url(#ah-grn)"/>')
    p.append(f'<text x="125" y="143" font-family="{build.FONT}" font-size="14" fill="{HEX_GREEN}">remap</text>')

    # Bottom left: Fresh pages
    p.append(f'<rect x="18" y="182" width="194" height="72" rx="8" fill="{HEX_GREEN_BG}" stroke="{HEX_GREEN_BD}" stroke-width="2"/>')
    p.append(f'<text x="115" y="213" text-anchor="middle" font-family="{build.FONT}" font-size="18" font-weight="600" fill="{HEX_GREEN}">Fresh pages</text>')
    p.append(f'<text x="115" y="237" text-anchor="middle" font-family="{build.FONT}" font-size="14" fill="{HEX_INK2}">live survivors read</text>')

    # Top right: Removed / hung rank
    p.append(f'<rect x="248" y="34" width="174" height="66" rx="8" fill="{HEX_RED_BG}" stroke="{HEX_RED}" stroke-width="1.8" stroke-dasharray="6 4"/>')
    p.append(f'<text x="335" y="64" text-anchor="middle" font-family="{build.FONT}" font-size="17.5" font-weight="600" fill="{HEX_RED}">Removed rank</text>')
    p.append(f'<text x="335" y="86" text-anchor="middle" font-family="{build.FONT}" font-size="13.5" fill="{HEX_GRAY}">wakes up late</text>')

    # Red dashed arrow down to Old pages
    p.append(f'<line x1="335" y1="100" x2="335" y2="176" stroke="{HEX_RED}" stroke-width="2.2" stroke-dasharray="6 4" marker-end="url(#ah-red)"/>')
    p.append(f'<text x="346" y="143" font-family="{build.FONT}" font-size="14" fill="{HEX_RED}">late write</text>')

    # Bottom right: Old pages (isolated)
    p.append(f'<rect x="248" y="182" width="174" height="72" rx="8" fill="{HEX_BG_N}" stroke="{HEX_LIGHT}" stroke-width="1.8" stroke-dasharray="6 4"/>')
    p.append(f'<text x="335" y="213" text-anchor="middle" font-family="{build.FONT}" font-size="18" font-weight="600" fill="{HEX_GRAY}">Old pages</text>')
    p.append(f'<text x="335" y="237" text-anchor="middle" font-family="{build.FONT}" font-size="14" fill="{HEX_LIGHT}">nobody reads</text>')

    p.append(f'<text x="{W/2:.0f}" y="296" text-anchor="middle" font-family="{build.FONT}" font-size="16" fill="{HEX_GRAY}">Same addresses, isolated physical memory</text>')
    p.append("</svg>")
    return "".join(p)


def build_both():
    d = build.Deck()

    # --- Slide 1: Option A (Minimal 3-row table) ---
    d.table(
        TITLE,
        ["Goal", "Phase 1 solution", "Payoff"],
        [
            ["Same CUDA graphs", "Rewrite rank mask, abort flag, and slot table in place", "No ~40 s recapture"],
            ["No standby experts", "Unbacked spare slots (CUDA VMM) + host-RAM ring backup", "Full KV while healthy"],
            ["Fence late writes", "Remap all-to-all buffers to fresh pages at fixed addresses", "Woken rank isolated"],
        ],
        NOTES,
        widths=[8.5, 18.0, 9.5],
        size=46,
        pitch=2.9,
        quiet_col=2,
    )

    # --- Slide 2: Option B (3 purpose-built mini-diagrams side by side) ---
    s = d.titled(TITLE)
    cols = [
        ("Same CUDA graphs", mini_svg_graphs(), "p1_mini_graphs", "No ~40 s recapture"),
        ("Unbacked spare slots", mini_svg_spares(), "p1_mini_spares", "Full KV cache while healthy"),
        ("Fresh pages for late writes", mini_svg_late_writes(), "p1_mini_late", "Woken rank can't corrupt peers"),
    ]
    gap = 1.35
    cw = (build.CONTENT_W - 2 * gap) / 3.0  # 11.1 in
    y_head = 5.4
    y_diag = 7.1
    diag_h = cw * (320.0 / 440.0)           # 8.07 in
    y_pay = y_diag + diag_h + 0.9

    for i, (head, svg_str, key, payoff) in enumerate(cols):
        x = build.MARGIN_X + i * (cw + gap)
        png = render_svg_png(svg_str, CACHE_DIR / f"{key}.png", zoom=4.0)
        build.text_box(s, x, y_head, cw, 1.2, [head], 46, color=build.INK, bold=True)
        s.shapes.add_picture(str(png), Inches(x), Inches(y_diag), Inches(cw), Inches(diag_h))
        build.hairline(s, x, y_pay - 0.35, x + cw, build.RULE, 1.5)
        build.text_box(s, x, y_pay, cw, 2.2, [payoff], 38, color=build.GRAY)
    build.set_notes(s, NOTES)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    d.prs.save(str(OUT_PPTX))
    print(f"wrote {OUT_PPTX}")

    # --- Render exact PNG previews of both slides ---
    S = 48.0  # 1920 x 1080
    W, H = int(build.SLIDE_W * S), int(build.SLIDE_H * S)
    px = lambda inches: inches * S
    pt = lambda p: p * (S / 72.0)

    # Preview A (Table)
    widths = [8.5, 18.0, 9.5]
    scale = build.CONTENT_W / sum(widths)
    widths = [w * scale for w in widths]
    rows = [
        ["Same CUDA graphs", "Rewrite rank mask, abort flag, and slot table in place", "No ~40 s recapture"],
        ["No standby experts", "Unbacked spare slots (CUDA VMM) + host-RAM ring backup", "Full KV while healthy"],
        ["Fence late writes", "Remap all-to-all buffers to fresh pages at fixed addresses", "Woken rank isolated"],
    ]
    pitch = 2.9
    size = 46
    y = build.Deck.body_y(1.55 + pitch * len(rows))
    pA = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="{px(build.MARGIN_X):.1f}" y="{px(build.TITLE_Y) + pt(build.TITLE_PT)*0.85:.1f}" '
        f'font-family="{build.FONT}" font-size="{pt(build.TITLE_PT):.1f}" fill="{HEX_INK}">{esc(TITLE)}</text>',
    ]
    x = build.MARGIN_X
    for h_txt, w in zip(["Goal", "Phase 1 solution", "Payoff"], widths):
        pA.append(f'<text x="{px(x):.1f}" y="{px(y) + pt(size-8)*0.85:.1f}" font-family="{build.FONT}" font-size="{pt(size-8):.1f}" fill="{HEX_GRAY}">{esc(h_txt)}</text>')
        x += w
    y += 1.2
    pA.append(f'<line x1="{px(build.MARGIN_X):.1f}" y1="{px(y):.1f}" x2="{px(build.MARGIN_X+build.CONTENT_W):.1f}" y2="{px(y):.1f}" stroke="{HEX_INK}" stroke-width="{pt(1.25):.2f}"/>')
    y += 0.35
    # Word wrap helper for middle column preview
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

    for r in rows:
        x = build.MARGIN_X
        for j, (cell, w) in enumerate(zip(r, widths)):
            col = HEX_GRAY if j == 2 else HEX_INK
            lines = wrap_lines(cell, 40 if j == 1 else 26)
            for li, ln in enumerate(lines):
                pA.append(
                    f'<text x="{px(x):.1f}" y="{px(y) + pt(size)*(0.9 + li*1.25):.1f}" '
                    f'font-family="{build.FONT}" font-size="{pt(size):.1f}" fill="{col}">{esc(ln)}</text>'
                )
            x += w
        y += pitch
        pA.append(f'<line x1="{px(build.MARGIN_X):.1f}" y1="{px(y-0.3):.1f}" x2="{px(build.MARGIN_X+build.CONTENT_W):.1f}" y2="{px(y-0.3):.1f}" stroke="{HEX_RULE}" stroke-width="{pt(1.5):.2f}"/>')
    pA.append("</svg>")
    render_svg_png("".join(pA), OUT_PNG_A, zoom=1.0)
    print(f"wrote {OUT_PNG_A}")

    # Preview B (3 mini-diagrams embedded as nested <svg>)
    pB = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="{px(build.MARGIN_X):.1f}" y="{px(build.TITLE_Y) + pt(build.TITLE_PT)*0.85:.1f}" '
        f'font-family="{build.FONT}" font-size="{pt(build.TITLE_PT):.1f}" fill="{HEX_INK}">{esc(TITLE)}</text>',
    ]
    for i, (head, svg_str, _, payoff) in enumerate(cols):
        x = build.MARGIN_X + i * (cw + gap)
        pB.append(
            f'<text x="{px(x):.1f}" y="{px(y_head) + pt(46)*0.85:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(46):.1f}" font-weight="600" fill="{HEX_INK}">{esc(head)}</text>'
        )
        # Nest the mini SVG at exact position/size with unique marker ids
        inner = svg_str.replace('id="ah-', f'id="ah{i}-').replace('url(#ah-', f'url(#ah{i}-')
        inner = inner.replace('<svg ', f'<svg x="{px(x):.1f}" y="{px(y_diag):.1f}" width="{px(cw):.1f}" height="{px(diag_h):.1f}" ', 1)
        # strip outer width/height on inner svg so nested placement uses the x/y/width/height we just added
        import re
        inner = re.sub(r'width="440" height="320"', '', inner, count=1)
        pB.append(inner)
        pB.append(
            f'<line x1="{px(x):.1f}" y1="{px(y_pay-0.35):.1f}" x2="{px(x+cw):.1f}" y2="{px(y_pay-0.35):.1f}" '
            f'stroke="{HEX_RULE}" stroke-width="{pt(1.5):.2f}"/>'
        )
        for li, ln in enumerate(wrap_lines(payoff, 36)):
            pB.append(
                f'<text x="{px(x):.1f}" y="{px(y_pay) + pt(38)*(0.9 + li*1.28):.1f}" '
                f'font-family="{build.FONT}" font-size="{pt(38):.1f}" fill="{HEX_GRAY}">{esc(ln)}</text>'
            )
    pB.append("</svg>")
    render_svg_png("".join(pB), OUT_PNG_B, zoom=1.0)
    print(f"wrote {OUT_PNG_B}")


if __name__ == "__main__":
    build_both()
