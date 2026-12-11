"""Generate a standalone 1-slide PPTX (and exact PNG preview) for Slide 8:
'What breaks when a rank fails' split into Phase 1 (Keep serving) and Phase 2 (Restart + rejoin).

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_slide08_problems.py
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
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt
import resvg_py

import build

OUT_DIR = build.HERE.parent.parent / "slides"
OUT_PPTX = OUT_DIR / "slide08_problems_p1_p2.pptx"
OUT_PNG = OUT_DIR / "slide08_problems_p1_p2.png"

TITLE = "What breaks when a rank fails"

GROUPS = [
    (
        "PHASE 1",
        "Keep serving",
        build.GRAY,
        build.LIGHT,
        False,
        [
            ("Every collective waits on the dead rank", "The whole deployment stalls"),
            ("CUDA graphs fix every buffer address", "New memory means recapture"),
        ],
    ),
    (
        "PHASE 2",
        "Restart + rejoin",
        build.GREEN,
        build.GREEN,
        True,
        [
            ("Communicators have fixed membership", "A restarted rank can't rejoin"),
            ("Startup runs collectives with every rank", "A restart stalls the survivors"),
        ],
    ),
]

# Layout in inches (40 x 22.5 canvas, matching build.py)
X0 = build.MARGIN_X               # 2.0
W_TOTAL = build.CONTENT_W         # 36.0
W_PHASE = 6.8
W_PROB = 17.4
W_CONS = W_TOTAL - W_PHASE - W_PROB  # 11.8
X_PHASE = X0
X_PROB = X0 + W_PHASE
X_CONS = X_PROB + W_PROB

HEADER_PT = 40
CELL_PT = 48
PHASE_PT = 38
SUB_PT = 34
ROW_H = 2.55
GROUP_GAP = 0.85

# Vertical layout centered in [BODY_TOP=4.3, BODY_BOTTOM=21.0]
HDR_H = 1.15
TOTAL_H = HDR_H + 0.45 + 4 * ROW_H + GROUP_GAP
Y_TOP = build.Deck.body_y(TOTAL_H, title=True)


def rgb_hex(c: RGBColor) -> str:
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def build_pptx():
    d = build.Deck()
    s = d.titled(TITLE)

    y = Y_TOP
    # Column headers
    build.text_box(s, X_PHASE, y, W_PHASE - 0.4, 0.9, [("Phase", build.GRAY)], HEADER_PT)
    build.text_box(s, X_PROB, y, W_PROB - 0.4, 0.9, [("Problem", build.GRAY)], HEADER_PT)
    build.text_box(s, X_CONS, y, W_CONS - 0.4, 0.9, [("Consequence", build.GRAY)], HEADER_PT)
    y += HDR_H
    build.hairline(s, X0, y, X0 + W_TOTAL, build.INK, 1.5)
    y += 0.45

    for gi, (tag, sub, tag_col, sub_col, bold_tag, rows) in enumerate(GROUPS):
        if gi > 0:
            # Stronger divider between Phase 1 and Phase 2, balanced spacing above & below
            div_y = y + 0.05
            build.hairline(s, X0, div_y, X0 + W_TOTAL, build.LIGHT, 1.5)
            y = div_y + 0.55
        # Phase label aligned with the first row of its group
        tb = s.shapes.add_textbox(Inches(X_PHASE), Inches(y + 0.08), Inches(W_PHASE - 0.6), Inches(2.0))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p0 = tf.paragraphs[0]
        p0.space_after = Pt(6)
        r0 = p0.add_run()
        r0.text = tag
        r0.font.name = build.MONO
        r0.font.size = Pt(PHASE_PT)
        r0.font.bold = bold_tag
        r0.font.color.rgb = tag_col

        p1 = tf.add_paragraph()
        r1 = p1.add_run()
        r1.text = sub
        r1.font.name = build.FONT
        r1.font.size = Pt(SUB_PT)
        r1.font.color.rgb = sub_col

        for ri, (prob, cons) in enumerate(rows):
            build.text_box(s, X_PROB, y, W_PROB - 0.5, ROW_H, [prob], CELL_PT, color=build.INK)
            build.text_box(s, X_CONS, y, W_CONS - 0.2, ROW_H, [cons], CELL_PT, color=build.GRAY)
            y += ROW_H
            if ri < len(rows) - 1:
                build.hairline(s, X_PROB, y - 0.45, X0 + W_TOTAL, build.RULE, 1.5)
            elif gi == len(GROUPS) - 1:
                build.hairline(s, X0, y - 0.45, X0 + W_TOTAL, build.RULE, 1.5)

    build.set_notes(s, [
        "One dead rank breaks four things — two we solved in Phase 1 to keep serving, and two new ones in Phase 2 to bring failed ranks back.",
        "Phase 1 (midpoint): every step runs both GPU all-to-alls across the MoE layers and host collectives to hand out requests — one dead rank stalls both; and CUDA graphs fix every buffer address, so loading experts into new memory would force a ~40 s recapture.",
        "Phase 2 (new): standard communicators (MPI, NCCL) have fixed membership, so a restarted process can't rejoin; and startup itself runs collectives with every rank for 4-6 minutes, which would stall the survivors.",
        "I'll briefly recap how Phase 1 solved the first two, then focus the Design section on how Phase 2 solves the second two.",
        build.EXTRA,
        "In Phase 1, Open MPI ULFM could shrink a job to survivors, but in Open MPI 5 it could not admit a restarted process (respawn hung across nodes, connect/accept failed) — forcing the communicator-free authority + MNNVL host exchange.",
        "Hangs (wait-for graph) and late NVLink writes (fresh pages at fixed addresses) are additional challenges covered briefly or in the whiteboard session.",
    ])

    d.prs.save(str(OUT_PPTX))
    print(f"wrote {OUT_PPTX}")


def build_preview_png():
    # 1 inch = 48 px -> 1920 x 1080 preview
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
        f'font-family="{build.FONT}" font-size="{pt(build.TITLE_PT):.1f}" fill="{rgb_hex(build.INK)}">{esc(TITLE)}</text>',
    ]

    y = Y_TOP
    for x, label in ((X_PHASE, "Phase"), (X_PROB, "Problem"), (X_CONS, "Consequence")):
        parts.append(
            f'<text x="{px(x):.1f}" y="{px(y) + pt(HEADER_PT)*0.85:.1f}" '
            f'font-family="{build.FONT}" font-size="{pt(HEADER_PT):.1f}" fill="{rgb_hex(build.GRAY)}">{esc(label)}</text>'
        )
    y += HDR_H
    parts.append(
        f'<line x1="{px(X0):.1f}" y1="{px(y):.1f}" x2="{px(X0+W_TOTAL):.1f}" y2="{px(y):.1f}" '
        f'stroke="{rgb_hex(build.INK)}" stroke-width="{pt(1.5):.2f}"/>'
    )
    y += 0.45

    for gi, (tag, sub, tag_col, sub_col, bold_tag, rows) in enumerate(GROUPS):
        if gi > 0:
            div_y = y + 0.05
            parts.append(
                f'<line x1="{px(X0):.1f}" y1="{px(div_y):.1f}" x2="{px(X0+W_TOTAL):.1f}" y2="{px(div_y):.1f}" '
                f'stroke="{rgb_hex(build.LIGHT)}" stroke-width="{pt(1.5):.2f}"/>'
            )
            y = div_y + 0.55

        fw = "700" if bold_tag else "500"
        ty = px(y + 0.08) + pt(PHASE_PT) * 0.9
        parts.append(
            f'<text x="{px(X_PHASE):.1f}" y="{ty:.1f}" font-family="{build.MONO}" '
            f'font-size="{pt(PHASE_PT):.1f}" font-weight="{fw}" fill="{rgb_hex(tag_col)}">{esc(tag)}</text>'
        )
        parts.append(
            f'<text x="{px(X_PHASE):.1f}" y="{ty + pt(SUB_PT)*1.35:.1f}" font-family="{build.FONT}" '
            f'font-size="{pt(SUB_PT):.1f}" fill="{rgb_hex(sub_col)}">{esc(sub)}</text>'
        )

        for ri, (prob, cons) in enumerate(rows):
            cy = px(y) + pt(CELL_PT) * 0.9
            parts.append(
                f'<text x="{px(X_PROB):.1f}" y="{cy:.1f}" font-family="{build.FONT}" '
                f'font-size="{pt(CELL_PT):.1f}" fill="{rgb_hex(build.INK)}">{esc(prob)}</text>'
            )
            parts.append(
                f'<text x="{px(X_CONS):.1f}" y="{cy:.1f}" font-family="{build.FONT}" '
                f'font-size="{pt(CELL_PT):.1f}" fill="{rgb_hex(build.GRAY)}">{esc(cons)}</text>'
            )
            y += ROW_H
            if ri < len(rows) - 1:
                parts.append(
                    f'<line x1="{px(X_PROB):.1f}" y1="{px(y-0.45):.1f}" x2="{px(X0+W_TOTAL):.1f}" y2="{px(y-0.45):.1f}" '
                    f'stroke="{rgb_hex(build.RULE)}" stroke-width="{pt(1.5):.2f}"/>'
                )
            elif gi == len(GROUPS) - 1:
                parts.append(
                    f'<line x1="{px(X0):.1f}" y1="{px(y-0.45):.1f}" x2="{px(X0+W_TOTAL):.1f}" y2="{px(y-0.45):.1f}" '
                    f'stroke="{rgb_hex(build.RULE)}" stroke-width="{pt(1.5):.2f}"/>'
                )

    parts.append("</svg>")
    png = resvg_py.svg_to_bytes(
        svg_string="".join(parts),
        zoom=1,
        font_dirs=[str(build.FIG_FONTS)],
        font_family=build.FONT,
    )
    OUT_PNG.write_bytes(bytes(png))
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    build_pptx()
    build_preview_png()
