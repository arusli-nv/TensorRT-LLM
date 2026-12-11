# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export DESIGN_DOC.md and its 3x PNG figures to a Google-Docs-ready DESIGN_DOC.docx.

Run: PYTHONPATH=/tmp/docx_env python3 .wideep-ft-runs/claude/design/export_docx.py
"""
import os
import re

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(HERE, "DESIGN_DOC.md")
OUT_PATH = os.path.join(HERE, "DESIGN_DOC.docx")

BODY_FONT = "Inter"
CODE_FONT = "JetBrains Mono"

INK = RGBColor(0x18, 0x18, 0x1B)
INK2 = RGBColor(0x3F, 0x3F, 0x46)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LINK_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
CODE_FG = RGBColor(0x1E, 0x29, 0x3B)

# Inline markdown tokenizer: links, bold, inline code, italic
INLINE_RE = re.compile(
    r"(\[[^\]]+\]\([^)]+\))"
    r"|(\*\*[^*]+\*\*)"
    r"|(`[^`]+`)"
    r"|(\*[^*]+\*)"
)


def set_run_font(run, name=BODY_FONT, size_pt=10.5, bold=False, italic=False, color=INK):
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)


def add_run_shading(run, fill_hex="F1F5F9"):
    rPr = run._r.get_or_add_rPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    rPr.append(shd)


def add_hyperlink(paragraph, text, url, size_pt=10.5):
    part = paragraph.part
    r_id = part.relate_to(
        url,
        docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK,
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), BODY_FONT)
    rPr.append(rFonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1D4ED8")
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size_pt * 2)))
    rPr.append(sz)
    szCs = OxmlElement("w:szCs")
    szCs.set(qn("w:val"), str(int(size_pt * 2)))
    rPr.append(szCs)
    new_run.append(rPr)

    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_inline(p, text, size_pt=10.5, base_color=INK, base_bold=False, base_italic=False):
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            set_run_font(r, BODY_FONT, size_pt, base_bold, base_italic, base_color)
        tok = m.group(0)
        if m.group(1):  # [label](url)
            lm = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tok)
            add_hyperlink(p, lm.group(1), lm.group(2), size_pt=size_pt)
        elif m.group(2):  # **bold** (may contain inline `code`)
            inner = tok[2:-2]
            if "`" in inner:
                add_inline(p, inner, size_pt=size_pt, base_color=base_color, base_bold=True, base_italic=base_italic)
            else:
                r = p.add_run(inner)
                set_run_font(r, BODY_FONT, size_pt, True, base_italic, base_color)
        elif m.group(3):  # `code`
            r = p.add_run(tok[1:-1])
            set_run_font(r, CODE_FONT, max(size_pt - 1.0, 8.5), base_bold, False, CODE_FG)
            add_run_shading(r, "F1F5F9")
        elif m.group(4):  # *italic*
            r = p.add_run(tok[1:-1])
            set_run_font(r, BODY_FONT, size_pt, base_bold, True, base_color)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, BODY_FONT, size_pt, base_bold, base_italic, base_color)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_borders(table, border_hex="E2E8F0", header_border_hex="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{header_border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{header_border_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_code_block(doc, code_lines):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.8)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.8)
    set_cell_shading(cell, "F8FAFC")
    set_cell_margins(cell, top=110, bottom=110, left=160, right=160)
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.25
    r = p.add_run("\n".join(code_lines))
    set_run_font(r, CODE_FONT, 9.0, False, False, CODE_FG)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def add_md_table(doc, lines):
    parsed = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        parsed.append(cells)
    # Drop separator row (second row with ---)
    header = parsed[0]
    body = [r for r in parsed[2:] if any(c for c in r)]
    ncols = len(header)
    tint_cols = {j for j, text in enumerate(header) if text.strip() == "This work"}

    tbl = doc.add_table(rows=1 + len(body), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))
    for j, text in enumerate(header):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "DCEFD3" if j in tint_cols else "F4F5F7")
        set_cell_margins(cell, top=90, bottom=90, left=110, right=110)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.18
        add_inline(p, text, size_pt=9.5, base_color=INK, base_bold=True)

    # Body rows
    for i, row_vals in enumerate(body):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j in range(ncols):
            val = row_vals[j] if j < len(row_vals) else ""
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_margins(cell, top=80, bottom=80, left=110, right=110)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.2
            if j in tint_cols:
                set_cell_shading(cell, "EEF6EA")
            add_inline(p, val, size_pt=9.5, base_color=INK2)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def add_bullet(doc, text, level=0, num_prefix=None):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.28 + 0.24 * level)
    p.paragraph_format.first_line_indent = Inches(-0.18 if num_prefix else -0.16)
    p.paragraph_format.space_before = Pt(1.5)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.28
    if num_prefix:
        r_bul = p.add_run(f"{num_prefix} ")
        set_run_font(r_bul, BODY_FONT, 10.5, True, False, INK2)
    else:
        glyph = "\u2022  " if level == 0 else "\u25E6  "
        r_bul = p.add_run(glyph)
        set_run_font(r_bul, BODY_FONT, 10.5, False, False, MUTED)
    add_inline(p, text, size_pt=10.5, base_color=INK)
    return p


def build():
    doc = docx.Document()

    # Page setup: US Letter, clean editorial margins (6.8 in content width)
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        sec.top_margin = Inches(0.80)
        sec.bottom_margin = Inches(0.80)

    # Normal & Heading style defaults (gives Google Docs a clean Document Outline)
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    for st_name, sz in (("Heading 1", 21.0), ("Heading 2", 14.5), ("Heading 3", 11.8)):
        st = doc.styles[st_name]
        st.font.name = BODY_FONT
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = INK

    with open(MD_PATH, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    i = 0
    n = len(lines)
    img_count = 0

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            add_code_block(doc, code_lines)
            continue

        # Headings (real Heading 1/2/3 styles so Google Docs builds an outline)
        if stripped.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.keep_with_next = True
            add_inline(p, stripped[2:].strip(), size_pt=21.0, base_color=INK, base_bold=True)
            i += 1
            continue

        if stripped.startswith("## "):
            p = doc.add_paragraph(style="Heading 2")
            p.paragraph_format.space_before = Pt(16)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            add_inline(p, stripped[3:].strip(), size_pt=14.5, base_color=INK, base_bold=True)
            i += 1
            continue

        if stripped.startswith("### "):
            p = doc.add_paragraph(style="Heading 3")
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_inline(p, stripped[4:].strip(), size_pt=11.8, base_color=INK, base_bold=True)
            i += 1
            continue

        # Image line: ![alt](path)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if im:
            rel_path = im.group(2)
            abs_path = os.path.join(HERE, rel_path)
            assert os.path.exists(abs_path), f"Missing image: {abs_path}"
            with Image.open(abs_path) as img:
                w_px, h_px = img.size
            # Optically uniform scaling: 2400 px (800 px @ 3x) -> 6.50 in;
            # narrower charts (720 px -> 5.85 in, 640 px -> 5.20 in) keep identical label size.
            width_in = min(6.50, 6.50 * (w_px / 2400.0))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            run = p.add_run()
            run.add_picture(abs_path, width=Inches(width_in))
            img_count += 1
            i += 1
            continue

        # Figure caption line: *Figure N. ...*
        if re.match(r"^\*Figure\s+\d+\.", stripped):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.22
            p.paragraph_format.left_indent = Inches(0.15)
            p.paragraph_format.right_indent = Inches(0.15)
            add_inline(p, stripped, size_pt=9.2, base_color=MUTED, base_italic=False)
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|---"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            add_md_table(doc, tbl_lines)
            continue

        # Bullets (level 0 or nested level 1)
        bm = re.match(r"^(\s*)-\s+(.*)$", ln)
        if bm:
            level = 1 if len(bm.group(1)) >= 2 else 0
            add_bullet(doc, bm.group(2).strip(), level=level)
            i += 1
            continue

        # Numbered list items (level 0 or nested level 1)
        nm = re.match(r"^(\s*)(\d+\.)\s+(.*)$", ln)
        if nm:
            level = 1 if len(nm.group(1)) >= 2 else 0
            add_bullet(doc, nm.group(3).strip(), level=level, num_prefix=nm.group(2))
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(7)
        p.paragraph_format.line_spacing = 1.32
        add_inline(p, stripped, size_pt=10.5, base_color=INK)
        i += 1

    doc.save(OUT_PATH)
    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"Wrote {OUT_PATH} ({size_mb:.2f} MB, {img_count} embedded figures)")


if __name__ == "__main__":
    build()
