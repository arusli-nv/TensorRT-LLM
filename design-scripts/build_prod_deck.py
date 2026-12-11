# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end technical presentation builder: Wide-EP Fault Tolerance in TRT-LLM.

- Uses latest high-res figures and NVIDIA template layouts from wideep-ft-trtllmfinal.pptx
- Merges Phase 1 + Phase 2 design into one coherent execution narrative
- Next steps grouped by core architectural idea using svg_diagrams.py grammar (prod_figs.py)
- Zero speaker notes embedded inside deck_prod.pptx (saved separately to render/notes.txt)

Usage:
  PYTHONPATH=/tmp/pptx_env:/tmp/svg_env:/tmp/font_env python3 -W ignore \
    .wideep-ft-runs/claude/design/slides_prod/build_prod_deck.py
"""
from pathlib import Path
import math
import sys

from PIL import Image, ImageDraw, ImageFont
import resvg_py
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
DESIGN_DIR = HERE.parent
OLD_SLIDES = DESIGN_DIR / "slides"
FONTS_FIG = OLD_SLIDES / "fonts_fig"
TEMPLATE = OLD_SLIDES / "NVIDIA_PPT_Light_External_v2.pptx"
REF_PPTX = Path(
    "/home/arusli/.cursor/projects/lustre-fs1-portfolios-coreai-projects-coreai-comparch-trtllm-users-arusli-src-TensorRT-LLM"
    "/uploads/3fb605d5-5278-4e64-897a-32e82a206dcb/wideep-ft-trtllmfinal.pptx"
)
REF_SLIDE01_PNG = OLD_SLIDES / "render" / "slide01.png"
REF_SLIDE02_PNG = OLD_SLIDES / "render" / "slide02.png"
REF_DIR = HERE / "ref_final_pptx"
REF_IMGS = REF_DIR / "extracted_imgs"
TPL_BG = REF_DIR / "template_bg"

RENDER_DIR = HERE / "render"
SLIDES_PNG_DIR = RENDER_DIR / "slides"
FIGS_NV_DIR = RENDER_DIR / "figs_nv"
OUT_PPTX = HERE / "deck_prod.pptx"
OUT_NOTES = RENDER_DIR / "notes.txt"

sys.path.insert(0, str(HERE))
import prod_figs

# Palette
INK = (0x18, 0x18, 0x1B)
INK2 = (0x3F, 0x3F, 0x46)
GRAY = (0x71, 0x71, 0x7A)
LIGHT = (0xA1, 0xA1, 0xAA)
RULE = (0xE4, 0xE4, 0xE7)
GREEN = (0x2F, 0x7D, 0x18)
RED = (0xC8, 0x28, 0x29)
NV_GREEN = (0x76, 0xB9, 0x00)
WHITE = (0xFF, 0xFF, 0xFF)

FONT_REG = str(FONTS_FIG / "NVIDIASans-Regular.ttf")
FONT_MED = str(FONTS_FIG / "NVIDIASans-Medium.ttf")
FONT_BOLD = str(FONTS_FIG / "NVIDIASans-Bold.ttf")
FONT_MONO = str(FONTS_FIG / "RobotoMono-Regular.ttf")
FONT_MONO_MED = str(FONTS_FIG / "RobotoMono-Medium.ttf")

SLIDE_W_IN, SLIDE_H_IN = 40.0, 22.5
PX_PER_IN = 32.0
PW, PH = int(SLIDE_W_IN * PX_PER_IN), int(SLIDE_H_IN * PX_PER_IN)

MARGIN_X = 2.0
CONTENT_W = SLIDE_W_IN - 2 * MARGIN_X
TITLE_PT, TITLE_Y, TITLE_H = 88, 1.7, 1.6
SAFE_TOP, BODY_TOP, BODY_BOTTOM = 1.2, 4.3, 21.0


def rgb(c):
    return RGBColor(c[0], c[1], c[2])


def px(inches):
    return int(round(inches * PX_PER_IN))


def pt_to_px(pt):
    return max(9, int(round(pt * PX_PER_IN / 72.0)))


def pil_font(pt, bold=False, medium=False, mono=False):
    path = FONT_MONO_MED if (mono and (bold or medium)) else (
        FONT_MONO if mono else (FONT_BOLD if bold else (FONT_MED if medium else FONT_REG))
    )
    return ImageFont.truetype(path, pt_to_px(pt))


def sanitize(s):
    return s.replace("\u2192", "->").replace("\u2248", "about ").replace("\u2014", " - ")


# ==============================================================================
# Step 1: Render prod_figs SVGs in NVIDIA Sans + Roboto Mono
# ==============================================================================
def render_prod_figs():
    FIGS_NV_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in prod_figs.PROD_FIGS.items():
        svg_str = sanitize(fn())
        svg_str = svg_str.replace('font-family="Inter"', 'font-family="NVIDIA Sans"')
        svg_str = svg_str.replace('font-family="JetBrains Mono"', 'font-family="Roboto Mono"')
        png = resvg_py.svg_to_bytes(
            svg_string=svg_str,
            zoom=4,
            font_dirs=[str(FONTS_FIG)],
            font_family="NVIDIA Sans",
        )
        (FIGS_NV_DIR / f"{name}.png").write_bytes(bytes(png))

    # Also render fig03a_host_exchange_mech.svg from design/figures/ in NVIDIA Sans + Roboto Mono
    f03a = DESIGN_DIR / "figures" / "fig03a_host_exchange_mech.svg"
    if f03a.exists():
        svg_str = sanitize(f03a.read_text())
        svg_str = svg_str.replace('font-family="Inter"', 'font-family="NVIDIA Sans"')
        svg_str = svg_str.replace('font-family="JetBrains Mono"', 'font-family="Roboto Mono"')
        png = resvg_py.svg_to_bytes(
            svg_string=svg_str,
            zoom=5,
            font_dirs=[str(FONTS_FIG)],
            font_family="NVIDIA Sans",
        )
        (FIGS_NV_DIR / "fig03a_host_exchange_mech.png").write_bytes(bytes(png))


def resolve_fig(name):
    p1 = FIGS_NV_DIR / f"{name}.png"
    if p1.exists():
        return p1
    p2 = REF_IMGS / f"{name}.png"
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Figure not found: {name}")


# ==============================================================================
# Step 2: Unified Slide Renderer (PNG + PPTX, NO notes embedded in PPTX)
# ==============================================================================
def wrap_pil(draw, text, font, max_w_px):
    lines = []
    for raw in text.split("\n"):
        words = raw.split(" ")
        cur = ""
        for w in words:
            cand = (cur + " " + w).strip() if cur else w
            if draw.textlength(cand, font=font) <= max_w_px or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def draw_wrapped(draw, x, y, w, text, font, color, line_mult=1.22):
    lines = wrap_pil(draw, sanitize(text), font, w)
    lh = int(font.size * line_mult)
    cy = y
    for ln in lines:
        draw.text((x, cy), ln, font=font, fill=color)
        cy += lh
    return cy - y


def clear_slides(prs, keep_first=0):
    ids = prs.slides._sldIdLst
    for sld in list(ids)[keep_first:]:
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)


class ProdDeck:
    def __init__(self):
        # Reuse wideep-ft-trtllmfinal.pptx verbatim as base so Slides 1 & 2 keep exact NVIDIA master/art/fonts!
        self.prs = Presentation(str(REF_PPTX if REF_PPTX.exists() else TEMPLATE))
        self.reused_intro = REF_PPTX.exists()
        clear_slides(self.prs, keep_first=2 if self.reused_intro else 0)
        self.slides_meta = []
        self.appendix_idx = 0

    def _next_label(self, is_appendix_start=False):
        if is_appendix_start:
            self.appendix_idx = 1
            return None
        if self.appendix_idx > 0:
            lbl = f"A{self.appendix_idx}"
            self.appendix_idx += 1
            return lbl
        return None

    def _new_canvas(self, app_label=None):
        img = Image.new("RGB", (PW, PH), WHITE)
        draw = ImageDraw.Draw(img)
        if app_label:
            f = pil_font(28)
            tw = draw.textlength(app_label, font=f)
            draw.text((px(SLIDE_W_IN - MARGIN_X) - tw, px(1.0)), app_label, font=f, fill=LIGHT)
        return img, draw

    def _load_bg(self, name):
        p = TPL_BG / f"{name}.jpg"
        if p.exists():
            return Image.open(p).convert("RGB").resize((PW, PH), Image.LANCZOS)
        return Image.new("RGB", (PW, PH), WHITE)

    def _new_pptx_blank(self, app_label=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[43])
        if app_label:
            tb = s.shapes.add_textbox(Inches(SLIDE_W_IN - MARGIN_X - 3.0), Inches(1.0), Inches(3.0), Inches(0.8))
            p = tb.text_frame.paragraphs[0]
            p.alignment = 3
            r = p.add_run()
            r.text = app_label
            r.font.name = "NVIDIA Sans"
            r.font.size = Pt(28)
            r.font.color.rgb = rgb(LIGHT)
        return s

    def _add_pptx_title(self, s, title):
        if not title:
            return
        tb = s.shapes.add_textbox(Inches(MARGIN_X), Inches(TITLE_Y), Inches(CONTENT_W), Inches(TITLE_H))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        r = tf.paragraphs[0].add_run()
        r.text = sanitize(title)
        r.font.name = "NVIDIA Sans"
        r.font.size = Pt(TITLE_PT)
        r.font.color.rgb = rgb(INK)

    def _finish_slide(self, img, title, notes, app_label=None):
        n = len(self.slides_meta) + 1
        out = SLIDES_PNG_DIR / f"slide{n:02d}.png"
        img.save(out)
        self.slides_meta.append((n, app_label or str(n), title or "", out, notes))

    def title_slide(self, title, speaker, event, notes):
        if REF_SLIDE01_PNG.exists():
            # Pixel-exact Slide 1 from wideep-ft-trtllmfinal.pptx: keep NVIDIA logo, title, speaker, Mentor & Manager
            # untouched; seamlessly replace ONLY the top event date line ("Internship Final Presentation - Dec 7, 2026")
            img = Image.open(REF_SLIDE01_PNG).convert("RGB").resize((PW, PH), Image.LANCZOS)
            bg = self._load_bg("title_bg")
            # Replicate the exact Layout 0 white left gradient on the narrow band y = 18.45..19.25, x = 1.9..14.0
            x0, y0, x1, y1 = px(1.9), px(18.45), px(14.5), px(19.25)
            # Sample exact luminance from slide01 immediately above & below the band for an invisible seam!
            import numpy as np
            s_arr = np.array(img, dtype=np.float32)
            bg_arr = np.array(bg.crop((x0, y0, x1, y1)), dtype=np.float32)
            ref_top = s_arr[y0 - 2, x0:x1, :]
            ref_bot = s_arr[y1 + 2, x0:x1, :]
            # Fit per-column blend alpha between title_bg and pure white matching slide01's exact gradient
            bg_top = np.array(bg, dtype=np.float32)[y0 - 2, x0:x1, :]
            denom = np.maximum(255.0 - bg_top, 1.0)
            alpha = np.clip((ref_top - bg_top) / denom, 0.0, 1.0).mean(axis=1)[None, :, None]
            blended = np.clip(bg_arr * (1.0 - alpha) + 255.0 * alpha, 0, 255).astype(np.uint8)
            img.paste(Image.fromarray(blended), (x0, y0))
            draw = ImageDraw.Draw(img)
            draw.text((px(2.0), px(18.58)), sanitize(event), font=pil_font(38), fill=INK)
        else:
            img = self._load_bg("title_bg")
            draw = ImageDraw.Draw(img)
            draw_wrapped(draw, px(1.9), px(7.5), px(22.0), title, pil_font(112, medium=True), INK, 1.15)
            draw.text((px(2.0), px(17.5)), sanitize(speaker), font=pil_font(44, bold=True), fill=INK)
            draw_wrapped(draw, px(2.0), px(18.5), px(18.0), event, pil_font(38), INK2, 1.25)

        if self.reused_intro:
            # Keep Slide 1 from wideep-ft-trtllmfinal.pptx verbatim (including Mentor & Manager lines!);
            # update ONLY paragraph 0 ("Internship Final Presentation - Dec 7, 2026" -> "Dec 10, 2026")!
            s = self.prs.slides[0]
            for sh in s.shapes:
                if sh.is_placeholder and sh.placeholder_format.idx == 12:
                    tf = sh.text_frame
                    p0 = tf.paragraphs[0]
                    if p0.runs:
                        p0.runs[0].text = sanitize(event)
                        for r in p0.runs[1:]:
                            r.text = ""
                    else:
                        p0.text = sanitize(event)
        else:
            s = self.prs.slides.add_slide(self.prs.slide_layouts[0])
            ph = {p.placeholder_format.idx: p for p in s.placeholders}
            t = ph[10]
            t.text = sanitize(title)
            t.left, t.top, t.width, t.height = Inches(1.9), Inches(7.5), Inches(22.0), Inches(9.19)
            ph[11].text = sanitize(speaker)
            ph[11].text_frame.paragraphs[0].runs[0].font.bold = True
            ph[12].text = sanitize(event)
        self._finish_slide(img, title.splitlines()[0], notes)

    def agenda(self, items, notes):
        if REF_SLIDE02_PNG.exists():
            # Pixel-exact Slide 2 from wideep-ft-trtllmfinal.pptx, updating ONLY "Conclusion" -> "Next steps"
            img = Image.open(REF_SLIDE02_PNG).convert("RGB").resize((PW, PH), Image.LANCZOS)
            # Clean blank white-mesh patch directly below "Conclusion" (y = 15.2..17.2 in)
            patch = img.crop((px(9.6), px(15.2), px(16.8), px(17.2)))
            img.paste(patch, (px(9.6), px(12.8)))
            draw = ImageDraw.Draw(img)
            draw.text((px(10.0), px(13.15)), sanitize(items[-1]), font=pil_font(54), fill=INK)
        else:
            img = self._load_bg("agenda_bg")
            draw = ImageDraw.Draw(img)
            draw.text((px(2.0), px(9.8)), "Agenda", font=pil_font(84, bold=True), fill=INK)
            y = px(6.5)
            for it in items:
                draw.text((px(10.2), y), sanitize(it), font=pil_font(54), fill=INK)
                y += px(2.6)

        if self.reused_intro:
            # Keep Slide 2 from wideep-ft-trtllmfinal.pptx verbatim; update ONLY item 4 -> "Next steps"!
            s = self.prs.slides[1]
            for sh in s.shapes:
                if sh.is_placeholder and sh.placeholder_format.idx == 10:
                    tf = sh.text_frame
                    for idx, p in enumerate(tf.paragraphs):
                        if idx < len(items):
                            if p.runs:
                                p.runs[0].text = sanitize(items[idx])
                                for r in p.runs[1:]:
                                    r.text = ""
                            else:
                                p.text = sanitize(items[idx])
        else:
            s = self.prs.slides.add_slide(self.prs.slide_layouts[1])
            ph = {p.placeholder_format.idx: p for p in s.placeholders}
            ph[10].text = "\n".join(sanitize(it) for it in items)
        self._finish_slide(img, "Agenda", notes)

    def section(self, word, notes, start_appendix=False):
        self._next_label(is_appendix_start=start_appendix)
        img = self._load_bg("transition_bg")
        draw = ImageDraw.Draw(img)
        draw_wrapped(draw, px(19.8), px(2.7), px(18.2), word, pil_font(96, bold=True), INK, 1.15)

        s = self.prs.slides.add_slide(self.prs.slide_layouts[2])
        ph = {p.placeholder_format.idx: p for p in s.placeholders}
        ph[11].text = sanitize(word)
        self._finish_slide(img, word, notes)

    def statement(self, lines_spec, notes):
        app_label = self._next_label()
        img, draw = self._new_canvas(app_label)
        # Match slide04.png: full 36-inch width at x=2.0 in, 60pt so line 2 NEVER wraps "deployment." onto a 3rd line!
        f = pil_font(60)
        rendered = []
        for item in lines_spec:
            txt, col = item if isinstance(item, tuple) else (item, INK)
            for ln in wrap_pil(draw, sanitize(txt), f, px(CONTENT_W)):
                rendered.append((ln, col))
        lh = int(f.size * 1.48)
        cy = (PH - lh * len(rendered)) // 2
        for ln, col in rendered:
            draw.text((px(MARGIN_X), cy), ln, font=f, fill=col)
            cy += lh

        s = self._new_pptx_blank(app_label)
        tb = s.shapes.add_textbox(Inches(MARGIN_X), Inches(9.4), Inches(CONTENT_W), Inches(4.0))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, item in enumerate(lines_spec):
            txt, col = item if isinstance(item, tuple) else (item, INK)
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(18)
            r = p.add_run()
            r.text = sanitize(txt)
            r.font.name = "NVIDIA Sans"
            r.font.size = Pt(60)
            r.font.color.rgb = rgb(col)
        self._finish_slide(img, "Goal", notes, app_label)

    def _draw_crumb(self, draw, s, crumb):
        if not crumb:
            return
        steps, active_idx = crumb
        # Render subtle top-right progress strip at y = 0.85 in (well above title at y=1.35 and figure at y=4.0)
        f_act = pil_font(22, bold=True, mono=True)
        f_dim = pil_font(22, mono=True)
        sep = "   |   "
        parts = []
        total_w = 0.0
        for idx, label in enumerate(steps):
            if idx > 0:
                sw = draw.textlength(sep, font=f_dim)
                parts.append((sep, f_dim, (0xC8, 0xCC, 0xD4), sw, False))
                total_w += sw
            fnt = f_act if idx == active_idx else f_dim
            col = GREEN if idx == active_idx else (0x9C, 0xA3, 0xAF)
            lw = draw.textlength(label, font=fnt)
            parts.append((label, fnt, col, lw, idx == active_idx))
            total_w += lw
        x_px = px(SLIDE_W_IN - MARGIN_X) - total_w
        y_px = px(0.75)
        cx = x_px
        for txt, fnt, col, w_px, is_act in parts:
            draw.text((cx, y_px), sanitize(txt), font=fnt, fill=col)
            if is_act:
                draw.line([cx, y_px + 30, cx + w_px, y_px + 30], fill=GREEN, width=3)
            cx += w_px

        # Same strip in PPTX (right-aligned single textbox)
        tb = s.shapes.add_textbox(Inches(SLIDE_W_IN - MARGIN_X - 24.0), Inches(0.65), Inches(24.0), Inches(0.7))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = 3  # PP_ALIGN.RIGHT
        for idx, label in enumerate(steps):
            if idx > 0:
                rs = p.add_run()
                rs.text = sep
                rs.font.name = "Roboto Mono"
                rs.font.size = Pt(22)
                rs.font.color.rgb = rgb((0xC8, 0xCC, 0xD4))
            r = p.add_run()
            r.text = sanitize(label)
            r.font.name = "Roboto Mono"
            r.font.size = Pt(22)
            r.font.bold = (idx == active_idx)
            r.font.color.rgb = rgb(GREEN if idx == active_idx else (0x9C, 0xA3, 0xAF))

    def figure(self, title, fig_name, notes, width=CONTENT_W, crumb=None):
        app_label = self._next_label()
        img, draw = self._new_canvas(app_label)
        if title:
            draw.text((px(MARGIN_X), px(TITLE_Y)), sanitize(title), font=pil_font(TITLE_PT), fill=INK)

        fpath = resolve_fig(fig_name)
        fimg = Image.open(fpath).convert("RGBA")
        aspect = fimg.width / fimg.height
        top = BODY_TOP if title else SAFE_TOP
        w_in = width
        h_in = w_in / aspect
        if h_in > BODY_BOTTOM - top:
            h_in = BODY_BOTTOM - top
            w_in = h_in * aspect
        x_in = (SLIDE_W_IN - w_in) / 2
        y_in = top + max(0.0, (BODY_BOTTOM - top - h_in) / 2)

        resized = fimg.resize((px(w_in), px(h_in)), Image.LANCZOS)
        img.paste(resized, (px(x_in), px(y_in)), resized)

        s = self._new_pptx_blank(app_label)
        self._add_pptx_title(s, title)
        self._draw_crumb(draw, s, crumb)
        s.shapes.add_picture(str(fpath), Inches(x_in), Inches(y_in), Inches(w_in), Inches(h_in))
        self._finish_slide(img, title or fig_name, notes, app_label)

    def columns(self, title, cols, notes, size=60, pitch=3.0):
        """Side-by-side columns matching wideep-ft-final.pptx: [(heading, [line, ...]), ...]."""
        app_label = self._next_label()
        img, draw = self._new_canvas(app_label)
        draw.text((px(MARGIN_X), px(TITLE_Y)), sanitize(title), font=pil_font(TITLE_PT), fill=INK)

        n = max(len(c[1]) for c in cols)
        total_h = 1.7 + pitch * n
        y0 = BODY_TOP + max(0.0, (BODY_BOTTOM - BODY_TOP - total_h) / 2)
        cw = CONTENT_W / len(cols)
        f_hdr = pil_font(34, mono=True)
        f_ln = pil_font(size)
        for k, (head, lines) in enumerate(cols):
            x = MARGIN_X + k * cw
            draw.text((px(x), px(y0)), sanitize(head).upper(), font=f_hdr, fill=GRAY)
            y = y0 + 1.7
            for ln in lines:
                draw_wrapped(draw, px(x), px(y), px(cw - 1.0), ln, f_ln, INK, 1.18)
                y += pitch

        s = self._new_pptx_blank(app_label)
        self._add_pptx_title(s, title)
        for k, (head, lines) in enumerate(cols):
            x = MARGIN_X + k * cw
            tb = s.shapes.add_textbox(Inches(x), Inches(y0), Inches(cw - 1.0), Inches(1.0))
            tb.text_frame.word_wrap = True
            r = tb.text_frame.paragraphs[0].add_run()
            r.text = sanitize(head).upper()
            r.font.name = "Roboto Mono"
            r.font.size = Pt(34)
            r.font.color.rgb = rgb(GRAY)
            y = y0 + 1.7
            for ln in lines:
                tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(cw - 1.0), Inches(pitch))
                tb.text_frame.word_wrap = True
                r = tb.text_frame.paragraphs[0].add_run()
                r.text = sanitize(ln)
                r.font.name = "NVIDIA Sans"
                r.font.size = Pt(size)
                r.font.color.rgb = rgb(INK)
                y += pitch
        self._finish_slide(img, title, notes, app_label)

    def code_slide(self, title, code_text, notes, size=54):
        """Clean full-width mono code slide matching wideep-ft-final.pptx (no gray box)."""
        app_label = self._next_label()
        img, draw = self._new_canvas(app_label)
        draw.text((px(MARGIN_X), px(TITLE_Y)), sanitize(title), font=pil_font(TITLE_PT), fill=INK)

        lines = sanitize(code_text).split("\n")
        line_h_in = size / 72.0 * 1.25
        body_h = len(lines) * line_h_in
        y0 = BODY_TOP + max(0.0, (BODY_BOTTOM - BODY_TOP - body_h) / 2)
        f_code = pil_font(size, mono=True)
        for i, ln in enumerate(lines):
            if ln:
                draw.text((px(MARGIN_X), px(y0 + i * line_h_in)), ln, font=f_code, fill=INK)

        s = self._new_pptx_blank(app_label)
        self._add_pptx_title(s, title)
        tb = s.shapes.add_textbox(Inches(MARGIN_X), Inches(y0), Inches(CONTENT_W), Inches(body_h + 0.5))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            r = p.add_run()
            r.text = ln
            r.font.name = "Roboto Mono"
            r.font.size = Pt(size)
            r.font.color.rgb = rgb(INK)
        self._finish_slide(img, title, notes, app_label)

    def table(self, title, header, rows, notes, widths, size=44, pitch=3.0,
              accent_col=None, quiet_col=None, bold_col0=True, group_col0=False, crumb=None):
        app_label = self._next_label()
        img, draw = self._new_canvas(app_label)
        if title:
            draw.text((px(MARGIN_X), px(TITLE_Y)), sanitize(title), font=pil_font(TITLE_PT), fill=INK)

        scale = CONTENT_W / sum(widths)
        widths = [w * scale for w in widths]
        x0 = MARGIN_X
        total_h = 1.45 + pitch * len(rows)
        y = BODY_TOP + max(0.0, (BODY_BOTTOM - BODY_TOP - total_h) / 2)

        hdr_pt = min(max(size - 12, 26), 34)
        x = x0
        f_hdr = pil_font(hdr_pt, bold=True, mono=True)
        for j, (h, w) in enumerate(zip(header, widths)):
            col = GREEN if j == accent_col else GRAY
            draw.text((px(x), px(y)), sanitize(h).upper(), font=f_hdr, fill=col)
            x += w
        y += 1.05
        draw.line([px(x0), px(y), px(x0 + CONTENT_W), px(y)], fill=INK, width=2)
        y += 0.40

        f_cell = pil_font(size)
        f_bold = pil_font(size, bold=True)
        prev_c0 = None
        for idx, r in enumerate(rows):
            x = x0
            c0_val = r[0][0] if isinstance(r[0], tuple) else r[0]
            next_c0 = (rows[idx + 1][0][0] if isinstance(rows[idx + 1][0], tuple) else rows[idx + 1][0]) if idx + 1 < len(rows) else None
            for j, (cell, w) in enumerate(zip(r, widths)):
                col = GRAY if j == quiet_col else INK
                font_use = f_bold if (j == 0 and bold_col0) else f_cell
                txt = cell[0] if isinstance(cell, tuple) else cell
                if isinstance(cell, tuple):
                    col = cell[1]
                if group_col0 and j == 0 and c0_val == prev_c0:
                    txt = ""
                if txt:
                    draw_wrapped(draw, px(x), px(y), px(w - 0.55), txt, font_use, col, 1.18)
                x += w
            prev_c0 = c0_val
            y += pitch
            rule_x0 = (x0 + widths[0]) if (group_col0 and next_c0 == c0_val) else x0
            rule_w = 2 if (group_col0 and next_c0 is not None and next_c0 != c0_val) else 1
            rule_col = (185, 192, 202) if (group_col0 and next_c0 is not None and next_c0 != c0_val) else RULE
            draw.line([px(rule_x0), px(y - 0.35), px(x0 + CONTENT_W), px(y - 0.35)], fill=rule_col, width=rule_w)

        s = self._new_pptx_blank(app_label)
        self._add_pptx_title(s, title)
        self._draw_crumb(draw, s, crumb)
        py = BODY_TOP + max(0.0, (BODY_BOTTOM - BODY_TOP - total_h) / 2)
        x = x0
        for j, (h, w) in enumerate(zip(header, widths)):
            col = GREEN if j == accent_col else GRAY
            tb = s.shapes.add_textbox(Inches(x), Inches(py), Inches(w - 0.4), Inches(1.0))
            tb.text_frame.word_wrap = True
            r0 = tb.text_frame.paragraphs[0].add_run()
            r0.text = sanitize(h).upper()
            r0.font.name = "Roboto Mono"
            r0.font.size = Pt(hdr_pt)
            r0.font.bold = True
            r0.font.color.rgb = rgb(col)
            x += w
        py += 1.05
        ln = s.shapes.add_connector(1, Inches(x0), Inches(py), Inches(x0 + CONTENT_W), Inches(py))
        ln.line.color.rgb = rgb(INK)
        ln.line.width = Pt(1.5)
        py += 0.40
        prev_c0 = None
        for idx, r in enumerate(rows):
            x = x0
            c0_val = r[0][0] if isinstance(r[0], tuple) else r[0]
            next_c0 = (rows[idx + 1][0][0] if isinstance(rows[idx + 1][0], tuple) else rows[idx + 1][0]) if idx + 1 < len(rows) else None
            for j, (cell, w) in enumerate(zip(r, widths)):
                col = GRAY if j == quiet_col else INK
                txt = cell[0] if isinstance(cell, tuple) else cell
                if isinstance(cell, tuple):
                    col = cell[1]
                if group_col0 and j == 0 and c0_val == prev_c0:
                    txt = ""
                if txt:
                    tb = s.shapes.add_textbox(Inches(x), Inches(py), Inches(w - 0.55), Inches(pitch))
                    tf = tb.text_frame
                    tf.word_wrap = True
                    for li, line in enumerate(sanitize(txt).split("\n")):
                        p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                        r0 = p.add_run()
                        r0.text = line
                        r0.font.name = "NVIDIA Sans"
                        r0.font.size = Pt(size)
                        r0.font.bold = (j == 0 and bold_col0)
                        r0.font.color.rgb = rgb(col)
                x += w
            prev_c0 = c0_val
            py += pitch
            rule_x0 = (x0 + widths[0]) if (group_col0 and next_c0 == c0_val) else x0
            ln = s.shapes.add_connector(1, Inches(rule_x0), Inches(py - 0.35), Inches(x0 + CONTENT_W), Inches(py - 0.35))
            ln.line.color.rgb = rgb(RULE)
            ln.line.width = Pt(1.0)

        self._finish_slide(img, title, notes, app_label)

    def save_all(self):
        # Ensure zero speaker notes exist on any slide (including reused Slides 1 & 2 from reference PPTX)
        for sl in self.prs.slides:
            if sl.has_notes_slide:
                sl.notes_slide.notes_text_frame.text = ""
        self.prs.save(str(OUT_PPTX))
        out_pdf = OUT_PPTX.with_suffix(".pdf")
        pages = [Image.open(p).convert("RGB") for _, _, _, p, _ in self.slides_meta]
        if pages:
            pages[0].save(out_pdf, save_all=True, append_images=pages[1:], resolution=150.0)
            print(f"wrote {out_pdf} ({len(pages)} pages)")
        blocks = []
        for num, lbl, title, _, notes in self.slides_meta:
            body = "\n".join(f"- {sanitize(b)}" for b in notes)
            blocks.append(f"=== {lbl}. {title}\n{body}\n")
        OUT_NOTES.write_text("\n".join(blocks))

        def make_sheet(items, out_path, cols=5, thumb_w=460):
            if not items:
                return
            thumb_h = int(round(thumb_w * PH / PW))
            pad = 20
            lbl_h = 26
            rows = math.ceil(len(items) / cols)
            sw = cols * (thumb_w + pad) + pad
            sh = rows * (thumb_h + lbl_h + pad) + pad
            sheet = Image.new("RGB", (sw, sh), (0xEC, 0xEC, 0xF0))
            draw = ImageDraw.Draw(sheet)
            f_lbl = ImageFont.truetype(FONT_MONO_MED, 15)
            for idx, (num, lbl, title, png_path, _) in enumerate(items):
                r, c = divmod(idx, cols)
                x = pad + c * (thumb_w + pad)
                y = pad + r * (thumb_h + lbl_h + pad)
                t = title[:36] + ("..." if len(title) > 36 else "")
                draw.text((x + 2, y), f"{lbl}. {sanitize(t)}", font=f_lbl, fill=INK)
                im = Image.open(png_path).convert("RGB").resize((thumb_w, thumb_h), Image.LANCZOS)
                sheet.paste(im, (x, y + lbl_h))
                draw.rectangle([x, y + lbl_h, x + thumb_w, y + lbl_h + thumb_h], outline=(0xC4, 0xC4, 0xCC), width=2)
            sheet.save(out_path)
            print(f"wrote {out_path} ({sw}x{sh}, {len(items)} slides)")

        make_sheet(self.slides_meta, RENDER_DIR / "sheet_all.png", cols=5, thumb_w=460)
        main_items = [m for m in self.slides_meta if not m[1].startswith("A") and m[2] != "Appendix"]
        app_items = [m for m in self.slides_meta if m[1].startswith("A") or m[2] == "Appendix"]
        make_sheet(main_items, RENDER_DIR / "sheet_main.png", cols=5, thumb_w=460)
        make_sheet(app_items, RENDER_DIR / "sheet_appendix.png", cols=4, thumb_w=540)
        print(f"wrote {OUT_PPTX} ({len(self.slides_meta)} slides, notes stripped) and {OUT_NOTES}")


# ==============================================================================
# Step 3: Full Unified Technical Deck (Generate all -> trim together)
# ==============================================================================
def build_talk(d: ProdDeck):
    # ==========================================================================
    # PART 1: BACKGROUND & OVERVIEW (5 - 7 min)
    # ==========================================================================
    d.title_slide(
        "Wide Expert Parallelism\nFault Tolerance in TRT-LLM",
        "Andrew Rusli",
        "Dec 10, 2026",
        ["Full technical walkthrough (~45 min): problem & goal, unified design, GB200 results, and next steps to production."],
    )

    d.agenda(
        ["Background", "Design", "Results", "Next steps"],
        ["Four sections: background, unified design, GB200 results, and next steps to production."],
    )

    d.section("Background", ["Motivation, failure mechanics, and the four things that break when a Wide-EP rank fails."])

    d.statement(
        [
            "Keep Wide-EP deployments serving through process failures,",
            ("while failed ranks restart in the background and then rejoin the deployment.", GRAY),
        ],
        ["One-sentence goal: survive crashes and hangs without a cluster restart, serve degraded at N-K, restart in isolation, rejoin automatically."],
    )

    d.figure(None, "s05_img1", [
        "DeepSeek-R1 DEP16 on GB200 NVL72. Default TRT-LLM drops to 0 tok/s for ~4 min; Wide-EP FT recovers in ~2-3 s, serves degraded at N-1, and rejoins automatically to N.",
    ])

    d.figure(None, "s06_img1", [
        "Healthy Wide-EP: every MoE layer executes a synchronous all-to-all across all active ranks; each rank keeps a local copy of the full [ranks, slots] expert placement table.",
    ])

    d.figure(None, "s07_img1", [
        "When a single rank dies or hangs, all 15 to 71 peers stall at the next MoE all-to-all and standard MPI/Slurm tears down the whole deployment.",
    ])

    d.table(
        "What breaks when a rank fails",
        ["Phase", "What breaks", "How we handle it"],
        [
            [
                "Phase 0: Detect and pause",
                "Dead ranks hang collectives\nHung ranks stall all-to-all",
                "Cancelable NVLink host collectives\nWait-for graph + host abort flag",
            ],
            [
                "Phase 1: Repair and serve at N-K",
                "Lost experts\nFrozen CUDA graphs\nLost in-flight requests",
                "Virtual-memory spare slots + host-RAM ring\nFixed virtual addresses + rank mask\nKV recompute + Rank 0 replay",
            ],
            [
                "Phase 2: Restart and rejoin to N",
                "Full restart stalls serving\nCascading failures",
                "Solo restart + step-boundary rejoin\nNew epoch preempts recovery",
            ],
        ],
        ["Three simple, intuitive phases (Phase 0, Phase 1, Phase 2) mapped 1-to-1 to the Design section."],
        widths=[11.2, 9.8, 15.0],
        size=46,
        pitch=4.4,
        accent_col=0,
    )

    # ==========================================================================
    # PART 2: DESIGN — CHRONOLOGICAL WITH 3-STAGE KEYNOTE SPOTLIGHT ANCHORS
    # ==========================================================================
    d.section("Design", ["Walk through one failure in three stages: detect and coordinate, keep serving at N-K, and restart and rejoin."])

    d.figure("Design overview", "p_design_overview", [
        "One failure on a time axis, divided into three stages — we spotlight this map as we enter each stage:",
        "1 Detect & coordinate: Authority + 1-rank MPI, HostExchange, socket close / wait-for-graph, failover barriers.",
        "2 Keep serving at N-K: fixed virtual addresses, backend contract, unbacked VMM spare slots, host-RAM ring, late-write buffer remap, and request recovery.",
        "3 Restart & rejoin: isolated 1-rank StartupReplay, clean step-boundary rejoin, spare unbacking, and cascading epoch supersede.",
    ])

    # --- 1. DETECT & PAUSE ---
    d.figure("Control plane and host-side communication", "p_control_plane", [
        "Every process and communication plane in one map (verified against membership.py, _llmapi_node_supervisor.py, host_exchange.py):",
        "- Node 0 CPU hosts the Authority (separate non-MPI CPU process spawned by Rank 0); each node runs one Node Supervisor that spawns and restarts all 4 local GPU ranks.",
        "- TCP control plane (off hot path): BOTH every Rank (heartbeats, wait-for reports, socket-close crash detect, PROPOSE/INSTALL/COMMITTED barriers) AND every Supervisor (NodeView restart commands) connect directly to the Authority over TCP.",
        "- Two NVLink planes below: GPU MoE All-to-All stays on frozen CUDA graphs via active_rank_mask + host abort_flag; HostExchange runs ms-cancel host collectives over MNNVL fabric segments via GPU copy engines (zero SMs).",
        "Spoken vLLM/SGLang comparison: SGLang uses Mooncake PG (10 s timeout + 30 s reconcile); vLLM uses Gloo + NIXL EP. Neither gives ms crash cancel with cut-round agreement, though both avoid our Node-0 SPOF.",
    ])

    d.figure("HostExchange", "p_hostexchange", [
        "Each rank owns one MNNVL fabric segment with one row per sender; senders write their row to live peers over NVLink via GPU copy engines and each rank polls only its local segment, skipping Rank 2 via Authority's live mask.",
    ])

    d.figure("Finding a hung rank", "s45_img1", [
        "Process crashes close the rank's TCP socket to Authority in milliseconds; hangs close nothing, so MoE barriers stall healthy peers behind the hung rank.",
        "Authority builds a wait-for graph from waited_flag + progress counters and evicts the unique sink (waited on, waits on nobody outside a wait cycle, flat progress for HANG_TIMEOUT_S: 30 s in latest code, 60 s in the evaluated 52-min run).",
        "Spoken vLLM/SGLang comparison: vLLM nixl_ep uses kernel timeout (30 s default / 5 s test); SGLang uses 1 s GPU + 10 s PG timeout. Neither traces wait chains.",
    ])

    # --- 2. FROZEN GRAPHS & VMM (INSIDE INSTALL) ---
    d.figure("Phase 1: Repair and serve at N-K", "p_design_focus_2", [
        "Quick map check: we just detected the failure — next we walk through the two-barrier Failover protocol and zoom into how we keep the exact same CUDA graphs with zero standby HBM.",
    ])

    d.figure("Failover", "p_failover_sym", [
        "Once Authority detects either a crash or a hang, it drives Pause -> Repair -> Resume (PROPOSE -> INSTALL -> COMMITTED) with monotonically increasing generation/epoch numbers:",
        "1. PROPOSE -> Barrier 1 (Pause): cancel HostExchange collectives, set pinned host abort_flag so delayed-poll all-to-all exits without __trap(), agree on cut-round, and publish lowest survivor's placement view.",
        "2. INSTALL -> Barrier 2 (Repair): compute deterministic placement + SHA-256 digest, shrink VMM KV cache pool, back spare VAs and stream lost experts from host RAM, VMM-remap both MNNVL planes and update GPU control tables / rank mask, report INSTALLED(digest) to Authority.",
        "3. Barrier 2 -> COMMITTED (Resume): Authority checks every survivor's digest matches before committing; survivors resume into the exact same CUDA graph + KV recompute + Frontend request recovery.",
    ])

    d.figure("Keeping the same CUDA graphs", "s46_img1", [
        "CUDA graphs bake raw virtual addresses, and recapturing takes ~40 s on DeepSeek-R1 plus GBs of HBM.",
        "Every graph-visible virtual address stays fixed across failovers and rejoins: control tables (slot table, active_rank_mask, host abort_flag), spare weight VAs, and all-to-all workspace VAs.",
    ])

    d.table(
        "Backend contract",
        ["Backend", "Hooks", "Purpose"],
        [
            ["All-to-all", "Active rank mask", "Skip dead peers in frozen graphs"],
            ["All-to-all", "Delayed host abort poll", "Exit cleanly without trapping"],
            ["All-to-all", "Peer wait state + drain flag", "Find hung rank + drain layers"],
            ["All-to-all", "Fixed-address workspace", "Cut off late NVLink or RDMA writes"],
            ["MoE compute", "Spare slots + active-slot tuning", "Zero healthy HBM, same healthy tactics"],
        ],
        [
            "Minimal contract for DeepEP, NVSHMEM, NIXL-EP, NCCL-EP, TRTLLM-Gen, DeepGEMM, and MegaMoE.",
            "Delayed poll starts past kAbortPollCycles (~100k cycles) so healthy steps never read sysmem; FT off compiles to identical SASS.",
            "tuner_num_local_experts = active_slot_count prevents synthetic tokens from spreading across empty spares (+5% slowdown in Phase 1).",
            "Spoken vLLM comparison: vLLM deepep_v2 and flashinfer trap on timeout and kill survivors; only nixl_ep masks peers without trapping, without host abort_flag or wait-evidence.",
        ],
        widths=[6.8, 14.4, 14.8],
        size=46,
        pitch=2.95,
        accent_col=1,
        group_col0=True,
    )

    d.figure("Spare expert slots", "s42_img1", [
        "Healthy: unbacked spare VAs map to one tiny shared scratch chunk (<=42 MiB/GPU) -> zero dedicated standby HBM (~0.02 ms/step idle helper CTAs).",
        "Failover: shrink VMM KV cache pool and back spare VAs in place; replay the exact same CUDA graphs.",
        "Limits: trades KV headroom on failover (preemption loop unit-tested only; DEP4 rejected -19.5 GB short; fixed-slot Mamba/sliding-window regions cannot shrink).",
        "Spoken vLLM/SGLang comparison: both rely on permanently resident redundant slots (burning HBM while healthy) or RDMA DRAM / disk copies into pre-allocated slots.",
    ])

    d.figure("Ring backup in host RAM", "s43_img1", [
        "Each node stores a pinned host-RAM backup copy of its neighbor's experts (~92 GiB/node on 4 nodes DEP16, ~46 GiB/node on 8 nodes DEP32; online EPLB holds 366 GiB/node full copy), zero GPU HBM cost.",
        "Every rank keeps a local copy of the full [ranks, slots] placement table in MoeLoadBalancer (Authority does not persist placement).",
    ])

    d.figure("Where lost experts go", "p_placement", [
        "Survivors gather live slots, run deterministic placement, compare SHA-256 digest against the lowest active rank before writing, and stream lost experts from host RAM into newly backed VMM spare slots.",
    ])

    d.figure("Late NVLink writes", "s47_img1", [
        "Every surviving rank's receive buffer (not just Rank 0's) must be isolated from an evicted hung/partitioned rank that still holds fabric handles.",
        "NVLink (implemented): VMM page remap on both planes; old physical pages quarantine late writes until the evicted process exits or resets. InfiniBand cross-rack equivalent: revoke NIC RKey / QP.",
    ])

    # --- 3. REQUESTS (AFTER COMMITTED) ---
    d.figure("Requests across a failure", "p_requests_simple", [
        "Because the frontend on Node 0 holds prompts and streamed tokens and Rank 0 broadcasts batches per step, standard text requests recover automatically:",
        "- Surviving ranks recompute their KV in place without duplicating streamed tokens.",
        "- Requests from the crashed rank are resubmitted by the frontend and rerun or resumed on survivors (full case matrix in Appendix).",
    ])

    # --- 4. RESTART, REJOIN & CASCADING FAILURES ---
    d.figure("Phase 2: Restart and rejoin to N", "p_design_focus_4", [
        "Phase 2 of the failure lifecycle: while survivors serve at N-K, the failed rank restarts in isolation and rejoins in place (plus what happens if another rank fails mid-flight).",
    ])

    d.figure("Restarting a failed rank", "s13_img1", [
        "Isolated 1-rank startup completely off the serving path (3.8-4.4 min: 265 s on DeepSeek-R1, 229 s on MiniMax-M3.1-Flash): replays Rank-0 startup collectives from log, skips KV sizing warmup, adopts predecessor tactics, loads weights, captures CUDA graphs.",
    ])

    d.figure("Rejoin", "p_rejoin_sym", [
        "Same symmetric PROPOSE -> INSTALL -> COMMITTED protocol at a clean step boundary (no abort):",
        "0. Isolated boot (3.8-4.4 min off the serving path): survivors keep serving N-1 with zero stall while the replacement runs 1-rank startup replay, captures CUDA graphs, and sends READY.",
        "1. PROPOSE -> Barrier 1: survivors finish the active step cleanly at a step boundary (no abort).",
        "2. INSTALL -> Barrier 2: map MNNVL/IMEX handles for HostExchange + all-to-all, Rank 0 publishes waiting queue & next epoch to Rank 2, update slot tables back to Rank 2 (no weight copies with EPLB off/offline; diff copies if online EPLB) + restore active_rank_mask, report INSTALLED(digest) to Authority.",
        "3. Barrier 2 -> COMMITTED: Authority verifies every rank's digest matches (mismatched joiner left out) -> resume Serve N; survivors free emptied spare slots at the next step boundary to return physical pages to the KV pool.",
        "Spoken vLLM/SGLang comparison: vLLM achieves 0.82 s planned scale-up via background prep; SGLang rejoins in 4-15 s.",
    ])

    d.figure("Failure during a failover", "p_cascade_sym", [
        "Representative cascading failure in the exact same symmetric layout showing why monotonic epochs + cancelable PROPOSE/INSTALL compose cleanly without state explosion:",
        "While Rank 2's failover is mid-INSTALL in epoch 2, Rank 3 dies. Authority bumps to epoch 3, cancels epoch 2's HostExchange collective, pauses survivors {0, 1}, and runs a fresh deterministic INSTALL(3) -> COMMITTED(3) to serve at N-2.",
        "The same epoch-superseding rule covers failures during rejoin, a joiner dying mid-admission, and incoming joins queuing behind an active failover.",
    ])

    # ==========================================================================
    # PART 3: BENCHMARK RESULTS (10 min)
    # ==========================================================================
    d.section("Results", ["GB200 NVL72 DEP16 measurements across DeepSeek-R1 and MiniMax-M3.1, client-visible timelines, and degraded throughput."])

    d.figure(None, "s18_img1", [
        "Median kill-to-first-token (EPLB off): DeepSeek-R1 2.2 s rank crash / 3.0 s node-process loss (rejoin 0.3 s / 0.6 s); MiniMax-M3.1-Flash 1.6 s / 1.8 s (rejoin 0.5 s / 0.6 s) vs. 3.9-4.0 min full restart.",
    ])

    d.figure("Where failover time goes", "s19_img1", [
        "Median of n=3 failures across EPLB off/offline/online: DeepSeek-R1 2.0-2.5 s rank crash, 3.0-3.2 s node-process loss; MiniMax-M3.1-Flash 1.4-2.1 s rank crash, 2.2-2.6 s node-process loss (KV cache & buffer remap, spare-slot backing, weight copies, coordination).",
    ])

    d.figure("Pipelining failover", "p_pipe_failover", [
        "Overlap spare-slot backing and weight copies with VMM remap, and replace post-commit full KV recompute with 1-step rewind.",
    ])

    d.figure("Where the rejoin pause goes", "s20_img1", [
        "Rejoin serving pause (n=3 medians): DeepSeek-R1 0.3-1.1 s rank rejoin / 0.7-1.4 s node rejoin; MiniMax-M3.1-Flash 0.3-0.7 s / 0.7-1.0 s. Online EPLB is slightly longer because placement planning + diff weight copies run during the pause.",
    ])

    d.figure("Pipelining rejoin", "p_pipe_rejoin", [
        "Pre-stage placement and NVLink handle mapping while survivors keep serving N-1, flip the rank mask on one step, and free spare slots asynchronously in the background.",
    ])

    d.figure("Where replacement startup goes", "s21_img1", [
        "Isolated off-path startup (EPLB off, medians of n=3): DeepSeek-R1 265 s (4.4 min) vs 237 s full restart; MiniMax-M3.1-Flash 229 s (3.8 min) vs 236 s full restart (Relaunch, Load weights, KV cache & CUDA graphs). Zero serving impact until the brief rejoin pause.",
        "Q&A on snapshot for faster restart: because our replacement boots as an isolated 1-rank MPI process with fixed VAs and attaches peer MNNVL/IMEX handles only later during INSTALL, a warmed pre-fabric-attach snapshot (CRIU + cuda-checkpoint) or GMS on software crashes can skip weight load + graph capture without breaking multi-node handles.",
    ])

    d.figure(None, "s22_img1", [
        "Healthy throughput vs default TRT-LLM on the same all-to-all path: 0% to -1.8% across DeepSeek-R1 (-1.3% to -0.1% off/offline, -1.8% to -1.3% online) and MiniMax-M3.1-Flash (-0.7% to +0.5%). FT off compiles to identical SASS.",
    ])

    d.figure("Throughput while degraded", "s23_img1", [
        "Degraded throughput share of healthy (DEP16, 1 to 4 ranks lost across EPLB off/offline/online): DeepSeek-R1 tracks close to surviving GPU share (~90-95% at 15/16, ~75-77% at 12/16); MiniMax-M3.1-Flash stays slightly above GPU share (~95% at 15/16, ~77-79% at 12/16).",
    ])

    d.figure("Cascading failures", "s24_img1", [
        "DeepSeek-R1 DEP16 open-loop run: three ranks crashed 1 minute apart (Rank 5, Rank 9, Rank 13 -> serving drops 16 -> 15 -> 14 -> 13 GPUs) while earlier replacements restart in parallel, then each rejoins automatically (13 -> 14 -> 15 -> 16) with 0 failed requests.",
    ])

    # ==========================================================================
    # PART 4: NEXT STEPS IN SCOPE (Overview -> 3 focused deep-dive figures)
    # ==========================================================================
    d.section("Next steps", ["Scope expansion to production: linear and hybrid models, disaggregated serving with NVIDIA Dynamo, replicated authority, Attention TP > 1, and backends."])

    d.table(
        "Next steps",
        ["Area", "Today", "Next"],
        [
            ["Model state", "Attention KV cache", "Linear and hybrid recurrent state"],
            ["Decoding", "Fixed-length, attention TP = 1", "Variable-length MTP, attention TP > 1"],
            ["Serving", "Aggregated, Rank 0 frontend", "Disaggregated decode, external router"],
            ["Control and restart", "Node 0 authority, same GPU", "Replicated authority, spare GPU rejoin"],
            ["Backends", "NVLink fence, CUTLASS, CuTeDSL", "NVLink sentinel, DeepEP, DeepGEMM"],
        ],
        [
            "Five focused next-step areas for production (multi-rack, expert backup tiers, and owner tables in Appendix).",
        ],
        widths=[8.4, 12.2, 15.4],
        size=44,
        pitch=2.95,
        accent_col=0,
    )

    d.figure("KV cache, recurrent state, and speculative decoding", "p_rollback", [
        "Unwind only the aborted step t across KV cache (1-step cursor rewind), recurrent state for linear and hybrid models such as Mamba and Kimi Linear (double-buffered shadow state), and speculative decoding / variable-length MTP (discard draft tokens and rewind drafter state).",
    ])

    d.figure("Disaggregated serving", "p_disagg_dynamo", [
        "Prefill -> NIXL KV transfer -> Wide-EP Decode pool with explicit request migration, N-1 health reporting, NIXL transceiver re-registration, and spare-GPU rejoin.",
    ])

    d.figure("Attention tensor parallelism", "p_attn_tp", [
        "When GPU 2 fails under Attention TP > 1, pause TP Group 1's attention without restarting GPU 3 so GPU 3 stays warm and keeps serving its local MoE experts.",
    ])

    d.section("Thank you", ["Open Q&A - Appendix has accuracy, 52-min long-run trace, Multi-rack & Replicated Authority, MVP PRs, launch config, and component delta tables."])

    # ==========================================================================
    # APPENDIX (A1 - A8)
    # ==========================================================================
    d.section("Appendix", ["Backup slides for deep-dive Q&A: GSM8K accuracy, 52-minute continuous run, Multi-rack & Replicated Authority, PRs, launch config, and component deltas."], start_appendix=True)

    d.figure(None, "s33_img1", [
        "GSM8K accuracy across Healthy, Degraded, and Rejoined on both DeepSeek-R1 (95.3 / 95.2 / 95.3%) and MiniMax-M3.1-Flash (90.2 / 89.5 / 91.0%): passes -0.5 pp non-inferiority with 0 corrupt and 0 failed requests.",
    ])

    d.figure(None, "s32_img1", [
        "52-minute continuous open-loop run on DeepSeek-R1 DEP16 covering Rank crash -> Rejoin -> Node-process loss -> Rejoin -> Hard hang -> Rejoin (7/7 windows valid).",
    ])

    d.figure("Request recovery cases", "p_requests", [
        "Detailed per-case breakdown of request recovery in the MVP vs. production Dynamo path:",
        "- On surviving ranks: recomputed on the same rank via TRT-LLM's KV recompute path (no duplicate tokens); production moves to 1-step KV rewind.",
        "- On the lost rank, nothing streamed yet or plain text streaming: automatically rerun or resumed on a survivor from prompt + streamed tokens held on Node 0; production moves this to Dynamo Request Migration.",
        "- Narrow edge case: mid-stream requests carrying grammar, logits-processor, or multimodal state return a retryable error since prompt + streamed tokens do not hold that state.",
    ])

    d.figure("Expert backup tiers", "p_backup_tiers", [
        "Decouple restore into 3 clean tiers under one placement + SHA-256 contract (can mention verbally on Ring backup in host RAM):",
        "1. Peer GPU (~0.1 s est.): zero-copy if already replicated on a survivor under online EPLB, or fast NVLink copy from a surviving peer.",
        "2. Host / CPU RAM (0.1 - 2.3 s measured today): ~92 GiB/node on 4 nodes (DEP16), ~46 GiB/node on 8 nodes (DEP32); production rebuilds ring asynchronously to cover cascading X + X+1 loss.",
        "3. Disk (~10 - 30 s est. raw safetensors + swizzle): 0 host RAM when KVBM claims DRAM.",
    ])

    d.figure("Multi-rack collectives and replicated authority", "p_multirack", [
        "Inside 1 NVL72: MnnvlDist is 2.5x faster than MPI (517-941 us) but cannot cross racks and slows 32-GPU bursts 3x.",
        "Multi-rack: intra-rack NVLink + inter-rack RDMA/IB tree (handling interior-node loss), avoiding flat O(N^2) RDMA writes.",
        "Control plane: move Authority off GPU Node 0 with an epoch log + monotonic leader terms (next slide); external router removes Rank-0 request-payload broadcast while keeping per-step DP token-count allgather.",
    ])

    d.table(
        "Replicated authority",
        ["Requirement", "Why a Kubernetes Lease is not enough"],
        [
            ["Write-ahead epoch log", "Distinguish never-proposed from half-installed"],
            ["Monotonic leader terms", "Block stale paused leader from committing"],
            ["Idempotent install", "Partial VMM remaps cannot roll back; roll forward"],
            ["Replicated replay store", "torch TCPStore cannot reconnect; replicate records"],
        ],
        ["What eliminating the single-node Authority failure point requires in production."],
        widths=[11.5, 24.5],
        size=46,
        pitch=3.3,
        accent_col=0,
    )

    d.columns(
        "PRs to feat/wide-ep-ft-mvp",
        [
            ("Kernels and memory", ["#22600 All-to-all", "#22674 Spare slots", "#22676 MNNVL memory"]),
            ("Coordination", ["#22675 Membership", "#22729 Rank startup"]),
            ("Executor and serving", ["#22730 Failover, rejoin", "#22731 Serving, docs", "#23193 MiniMax-M3"]),
        ],
        ["Complete PR breakdown on feat/wide-ep-ft-mvp (identical layout to the MVP deck)."],
        size=60,
        pitch=3.0,
    )

    d.code_slide(
        "How to use it",
        "# config.yaml\n"
        "enable_wide_ep_fault_tolerance: true\n"
        "enable_attention_dp: true\n"
        "kv_cache_config:\n"
        "  use_kv_cache_manager_v2: true\n\n"
        "# one supervisor per node\n"
        "mpirun --enable-recovery --map-by ppr:1:node \\\n"
        "  trtllm-llmapi-launch trtllm-serve <model> --config config.yaml",
        ["Exact MVP launch configuration from feat/wide-ep-ft-mvp (identical to the MVP deck)."],
        size=54,
    )

    d.table(
        "Data plane changes by owner",
        ["Owner", "Keep", "Add / Change", "Remove"],
        [
            ["Comm kernels", "FT-off SASS; fixed VAs", "4 hooks on sentinel, DeepEP, NIXL-EP; IB RKey", "Fence-only; trap-on-wait"],
            ["MoE & runtime", "VMM spare slots; frozen graphs", "TRTLLM-Gen, DeepGEMM, MegaMoE; TP > 1", "Cutlass-only limit"],
            ["EPLB & backup", "Slot gather + digest", "Peer GPU -> rebuilt ring -> disk fallback", "Static-only ring"],
            ["Executor & KV", "Deferred prefix commit", "1-step rewind + MTP/Mamba; disagg NIXL", "Full recompute; Rank 0 replay"],
        ],
        ["Reference keep / add / remove delta for kernel, MoE, EPLB, and PyExecutor owners."],
        widths=[6.5, 8.0, 14.0, 7.5],
        size=40,
        pitch=3.45,
        accent_col=2,
        quiet_col=3,
    )

    d.table(
        "Control plane changes by owner",
        ["Owner", "Keep", "Add / Change", "Remove"],
        [
            ["Host collectives", "ms cancel + cut-round", "Tree RDMA over NIXL/UCX; external router", "Rank 0 payload broadcast"],
            ["Control & hang", "Off-hot-path Authority", "Replicated authority; 5-10 s hang detect", "Node-0 authority; TCPStore"],
            ["Dynamo & K8s", "Solo restart; N-K mode", "K8s node replacement + NVML gate; IMEX swap", "Node Supervisor on K8s"],
        ],
        ["Reference keep / add / remove delta for Distributed, Control Plane, Dynamo, and K8s owners."],
        widths=[6.5, 8.0, 14.0, 7.5],
        size=40,
        pitch=4.2,
        accent_col=2,
        quiet_col=3,
    )


if __name__ == "__main__":
    SLIDES_PNG_DIR.mkdir(parents=True, exist_ok=True)
    render_prod_figs()
    deck = ProdDeck()
    build_talk(deck)
    deck.save_all()
