"""Build the Wide-EP fault-tolerance talk on the NVIDIA template.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env:/tmp/font_env python3 -W ignore build.py
Writes deck.pptx next to this file. Figures come from ../figures/*.svg or from figures.py (slide
variants), rendered in the slide fonts. Style rules: .claude/skills/slides/SKILL.md.
"""
import importlib
from pathlib import Path

import pymupdf as fitz
import resvg_py
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

import figures

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
FIG_FONTS = HERE / "fonts_fig"
CACHE = HERE / "render" / "figures_nv"
TEMPLATE = HERE / "NVIDIA_PPT_Light_External_v2.pptx"
OUT = HERE / "deck.pptx"
NOTES = HERE / "render" / "notes.txt"

L_TITLE, L_AGENDA, L_TRANSITION, L_BLANK = 0, 1, 2, 43
INK = RGBColor(0x18, 0x18, 0x1B)
GRAY = RGBColor(0x71, 0x71, 0x7A)
LIGHT = RGBColor(0xA1, 0xA1, 0xAA)
RULE = RGBColor(0xE4, 0xE4, 0xE7)
GREEN = RGBColor(0x2F, 0x7D, 0x18)
FONT = "NVIDIA Sans"
MONO = "Roboto Mono"

SLIDE_W, SLIDE_H = 40.0, 22.5
MARGIN_X = 2.0
CONTENT_W = SLIDE_W - 2 * MARGIN_X
TITLE_PT, TITLE_Y, TITLE_H = 88, 1.7, 1.6
SAFE_TOP, BODY_TOP, BODY_BOTTOM = 1.2, 4.3, 21.0


# --- Rendering ---------------------------------------------------------------

def svg_to_png(svg, out, zoom=6):
    """Render an SVG string in the slide fonts (NVIDIA Sans, Roboto Mono) to a PNG file."""
    svg = svg.replace('font-family="Inter"', f'font-family="{FONT}"')
    svg = svg.replace('font-family="JetBrains Mono"', f'font-family="{MONO}"')
    png = resvg_py.svg_to_bytes(svg_string=svg, zoom=zoom, font_dirs=[str(FIG_FONTS)],
                                font_family=FONT)
    out.write_bytes(bytes(png))
    return out


def fig_png(name):
    """PNG for a doc figure (../figures/<name>.svg), a slide variant (figures.FIGURES[name]) or
    a slide redraw ("figs.<module>", whose svg() returns the SVG)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{name}.png"
    if name.startswith("figs."):
        return svg_to_png(importlib.import_module(name).svg(), out)
    if name in figures.FIGURES:
        return svg_to_png(figures.FIGURES[name](), out)
    src = FIG / f"{name}.svg"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        svg_to_png(src.read_text(), out)
    return out


# --- Primitives --------------------------------------------------------------

def text_box(slide, x, y, w, h, paras, size, color=INK, bold=False, font=FONT,
             anchor=MSO_ANCHOR.TOP, space_after=0):
    """Add a text box; paras is a list of paragraphs, each a str or (str, color)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(paras):
        text, c = (para, color) if isinstance(para, str) else para
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = text
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = c
    return tb


def hairline(slide, x0, y, x1, color=RULE, width_pt=1.5):
    ln = slide.shapes.add_connector(1, Inches(x0), Inches(y), Inches(x1), Inches(y))
    ln.line.color.rgb = color
    ln.line.width = Pt(width_pt)


EXTRA = "Extra notes:"


def set_notes(slide, bullets):
    """Script bullets, then backup bullets after an EXTRA marker under an "Extra notes:" heading."""
    lines = []
    for b in bullets:
        lines.append(f"\n\n{EXTRA}" if b == EXTRA else f"- {b}")
    slide.notes_slide.notes_text_frame.text = "\n".join(lines)


def write_notes(prs, path):
    """Every slide's notes under its number, the first line of its title and the script's word count."""
    blocks = []
    for number, slide in enumerate(prs.slides, 1):
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        script = notes.split(EXTRA)[0]
        words = sum(len(line[2:].split()) for line in script.splitlines() if line.startswith("- "))
        title = next((sh.text_frame.text.strip().splitlines()[0] for sh in slide.shapes
                      if sh.has_text_frame and sh.text_frame.text.strip()), "")
        blocks.append(f"=== {number}. {title} ({words} words)\n{notes.strip()}\n")
    path.write_text("\n".join(blocks))


def clear_slides(prs):
    ids = prs.slides._sldIdLst
    for sld in list(ids):
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)


class Deck:
    def __init__(self):
        self.prs = Presentation(str(TEMPLATE))
        clear_slides(self.prs)
        self.appendix = 0

    def blank(self, label=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[L_BLANK])
        if self.appendix:
            text_box(s, SLIDE_W - MARGIN_X - 3.0, 1.0, 3.0, 0.8, [(f"A{self.appendix}", LIGHT)],
                     28, anchor=MSO_ANCHOR.TOP).text_frame.paragraphs[0].alignment = 3
            self.appendix += 1
        return s

    def title(self, title, speaker, event, notes):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[L_TITLE])
        ph = {p.placeholder_format.idx: p for p in s.placeholders}
        t = ph[10]
        t.text = title
        t.left, t.top, t.width, t.height = Inches(1.9), Inches(7.5), Inches(22.0), Inches(9.19)
        ph[11].text = speaker
        ph[11].text_frame.paragraphs[0].runs[0].font.bold = True
        ph[12].text = event
        set_notes(s, notes)

    def agenda(self, items, notes):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[L_AGENDA])
        ph = {p.placeholder_format.idx: p for p in s.placeholders}
        ph[10].text = "\n".join(items)
        set_notes(s, notes)

    def section(self, word, notes, start_appendix=False):
        """The template's Transition slide, as in the midpoint."""
        s = self.prs.slides.add_slide(self.prs.slide_layouts[L_TRANSITION])
        ph = {p.placeholder_format.idx: p for p in s.placeholders}
        ph[11].text = word
        set_notes(s, notes)
        if start_appendix:
            self.appendix = 1

    def titled(self, title):
        """A content slide with its title at the one fixed position every slide shares."""
        s = self.blank()
        if title:
            text_box(s, MARGIN_X, TITLE_Y, CONTENT_W, TITLE_H, [title], TITLE_PT)
        return s

    @staticmethod
    def body_y(height, title=True):
        """Top of a block of the given height, centered in the area below the title."""
        top = BODY_TOP if title else SAFE_TOP
        return top + max(0.0, (BODY_BOTTOM - top - height) / 2)

    def figure(self, title, figure, notes, width=CONTENT_W):
        """Fixed title; the figure is as large as fits and centered in the area below it."""
        s = self.titled(title)
        path = fig_png(figure)
        pix = fitz.Pixmap(str(path))
        aspect = pix.width / pix.height
        top = BODY_TOP if title else SAFE_TOP
        w = width
        h = w / aspect
        if h > BODY_BOTTOM - top:
            h = BODY_BOTTOM - top
            w = h * aspect
        y = self.body_y(h, bool(title))
        s.shapes.add_picture(str(path), Inches((SLIDE_W - w) / 2), Inches(y), Inches(w), Inches(h))
        set_notes(s, notes)

    def statement(self, paras, notes, size=72, width=CONTENT_W):
        """One idea, no title: a line or two at title size, left on the margin, centered."""
        s = self.blank()
        line_h = size / 72 * 1.2
        h = line_h * len(paras) + 0.4 * (len(paras) - 1)
        text_box(s, MARGIN_X, (SLIDE_H - h) / 2, width, h, paras, size, space_after=28)
        set_notes(s, notes)

    def lines(self, title, items, notes, size=64, pitch=2.5, width=CONTENT_W):
        """Fixed title over short lines; each item is a str or (str, color)."""
        s = self.titled(title)
        y = self.body_y(pitch * len(items) - (pitch - size / 72 * 1.2))
        for it in items:
            text_box(s, MARGIN_X, y, width, pitch, [it], size)
            y += pitch
        set_notes(s, notes)
        return s

    def columns(self, title, cols, notes, size=52, pitch=2.1):
        """Fixed title over side-by-side columns: [(heading, [line, ...]), ...]."""
        s = self.titled(title)
        n = max(len(c[1]) for c in cols)
        y0 = self.body_y(1.7 + pitch * n)
        cw = CONTENT_W / len(cols)
        for k, (head, lines) in enumerate(cols):
            x = MARGIN_X + k * cw
            text_box(s, x, y0, cw - 1.0, 1.0, [(head.upper(), GRAY)], 34, font=MONO)
            y = y0 + 1.7
            for ln in lines:
                text_box(s, x, y, cw - 1.0, pitch, [ln], size)
                y += pitch
        set_notes(s, notes)

    def table(self, title, header, rows, notes, widths, size=44, pitch=2.0, accent_col=None,
              quiet_col=None):
        """Minimal table: gray header, hairline rules, no fills, left edge on the margin.

        accent_col gets a bold ink header (this work); quiet_col's cells are gray.
        """
        s = self.titled(title)
        scale = CONTENT_W / sum(widths)
        widths = [w * scale for w in widths]
        total = CONTENT_W
        x0 = MARGIN_X
        y = self.body_y(1.55 + pitch * len(rows))
        x = x0
        for j, (h, w) in enumerate(zip(header, widths)):
            c = INK if j == accent_col else GRAY
            text_box(s, x, y, w - 0.4, 1.0, [(h, c)], size - 8, bold=(j == accent_col))
            x += w
        y += 1.2
        hairline(s, x0, y, x0 + total, INK, 1.25)
        y += 0.35
        for r in rows:
            x = x0
            for j, (cell, w) in enumerate(zip(r, widths)):
                text_box(s, x, y, w - 0.4, pitch, [(cell, GRAY if j == quiet_col else INK)],
                         size)
                x += w
            y += pitch
            hairline(s, x0, y - 0.3, x0 + total)
        set_notes(s, notes)

    def code(self, title, text, notes, size=44):
        s = self.titled(title)
        n = text.count("\n") + 1
        body = n * size / 72 * 1.25
        text_box(s, MARGIN_X, self.body_y(body), CONTENT_W, body, text.split("\n"), size,
                 font=MONO)
        set_notes(s, notes)

    def save(self):
        self.prs.save(str(OUT))
        write_notes(self.prs, NOTES)
        print(f"wrote {OUT} ({len(self.prs.slides)} slides) and {NOTES}")


# --- Entry point -------------------------------------------------------------

def build():
    import talk
    d = Deck()
    talk.talk(d)
    d.save()


if __name__ == "__main__":
    build()
