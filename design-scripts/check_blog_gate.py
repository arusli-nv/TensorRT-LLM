#!/usr/bin/env python3
"""Automated anti-regression quality + micro-typography gate for DESIGN_DOC.md, active SVGs/PNGs, and DOCX.

Must exit 0 before ANY doc/figure iteration round is accepted.
Enforces the figures and writing skills (.claude/skills/), SVG micro-spacing/overlap/pill/card checks,
and generates a side-by-side contact sheet (figures/all_figures_grid.png) for cross-figure consistency review.
"""
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
DOC = ROOT / "DESIGN_DOC.md"
FIGS = ROOT / "figures"
DOCX = ROOT / "DESIGN_DOC.docx"

BANNED_PHRASES = (
    "in this mvp",
    "follow-up pr",
    "off python's gil",
    "two-phase recovery transaction",
    "not just ",
    "delve",
    "pivotal",
    "tapestry",
    "testament to",
    "fostering",
    "garner",
    "showcase",
    "vibrant",
    "boasts",
    "serves as",
    "stands as",
    "utilize",
    "leverage",
    "facilitate",
    "north star",
    "flywheel",
    "gold-plating",
    "it is important to note",
    "due to the fact that",
    "in order to",
    "proves that accuracy is unchanged",
    "theoretical lower bound",
    "mailbox",
    "non-inferiority",
    "this post walks through",
    "picture four gpus",
)


def _approx_text_w(s: str, size: float, weight: int, mono: bool) -> float:
    if mono:
        return len(s) * size * 0.60
    scale = 1.04 if weight >= 600 else 1.0
    wide, narrow = "MWQG@", "ilIjtfr1.,:;!|()[]' "
    w = 0.0
    for ch in s:
        if ch in narrow:
            w += 0.34
        elif ch in wide:
            w += 0.84
        elif ch.isupper():
            w += 0.68
        else:
            w += 0.54
    return w * size * scale


def check_doc() -> tuple[list[str], list[str]]:
    errs = []
    text = DOC.read_text()
    lines = text.splitlines()

    in_code = False
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue

        non_ascii = [c for c in line if ord(c) >= 128]
        if non_ascii:
            errs.append(f"DESIGN_DOC.md:{idx}: non-ASCII chars {non_ascii!r}")
        if "\u2014" in line or "\u2013" in line:
            errs.append(f"DESIGN_DOC.md:{idx}: em/en dash")
        if "`**" in line or "**`" in line:
            errs.append(f"DESIGN_DOC.md:{idx}: malformed backtick+bold markup: {s[:80]}")

        if in_code or not s:
            continue

        low = line.lower()
        for phrase in BANNED_PHRASES:
            if phrase in low:
                errs.append(f"DESIGN_DOC.md:{idx}: banned phrase {phrase!r}")

        if not s.startswith(("#", "![", "*Figure ", "|", ">")):
            cleaned = re.sub(r"`[^`]+`", "", s)
            cleaned = re.sub(r"https?://\S+", "", cleaned)
            cleaned = re.sub(r"\b\d+:\d+\b", "", cleaned)
            cleaned = re.sub(r"\barXiv:\d+\.\d+\b", "", cleaned)
            if ":" in cleaned:
                errs.append(f"DESIGN_DOC.md:{idx}: prose colon: {s[:90]}")

    refs = re.findall(r"!\[[^\]]*\]\((figures/[^)]+\.png)\)", text)
    if not (13 <= len(refs) <= 18):
        errs.append(f"DESIGN_DOC.md: expected 13..18 active figure refs, found {len(refs)}")
    words = len(text.split())
    if words > 4600:
        errs.append(f"DESIGN_DOC.md: word count {words} exceeds hard conciseness ceiling (4600 words — cut bloat & defensive hedges!)")
    active_stems = []
    for ref in refs:
        p = ROOT / ref
        active_stems.append(p.stem)
        if not p.exists() or p.stat().st_size < 10_000:
            errs.append(f"Missing or tiny PNG: {ref}")
    return errs, active_stems


def check_svgs(active_stems: list[str]) -> tuple[list[str], list[str]]:
    errs, warns = [], []
    for stem in active_stems:
        svg_path = FIGS / f"{stem}.svg"
        if not svg_path.exists():
            errs.append(f"Missing active SVG: {svg_path.name}")
            continue
        s = svg_path.read_text()
        name = svg_path.name
        if "\u2014" in s or "\u2013" in s:
            errs.append(f"{name}: contains em/en dash")
        if "drop-shadow" in s or "<filter" in s:
            errs.append(f"{name}: forbidden drop shadow")

        try:
            root = ET.fromstring(s)
        except ET.ParseError as e:
            errs.append(f"{name}: invalid XML ({e})")
            continue

        vb = root.attrib.get("viewBox", "0 0 800 300").split()
        cw, ch = float(vb[2]), float(vb[3])
        is_diagram = stem.startswith(("fig01", "fig02", "fig03", "fig04", "fig05", "fig06", "fig07", "fig08", "fig09"))

        grey_pills = 0
        text_boxes = []
        rect_boxes = []
        bold_count = 0

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "rect":
                rx_pos = float(elem.attrib.get("x", "0"))
                ry_pos = float(elem.attrib.get("y", "0"))
                w = float(elem.attrib.get("width", "0"))
                h = float(elem.attrib.get("height", "0"))
                rx = float(elem.attrib.get("rx", "0"))
                fill = elem.attrib.get("fill", "").upper()
                stroke = elem.attrib.get("stroke", "none").lower()
                if stroke not in ("none", "") and w > 12 and h > 12 and w < cw - 20:
                    rect_boxes.append((rx_pos, ry_pos, rx_pos + w, ry_pos + h))
                # Forbid dark slide-deck header banners
                if w > 200 and fill in ("#18181B", "#111827", "#0F172A"):
                    errs.append(f"{name}: forbidden dark slide-deck banner rect ({w:.0f}x{h:.0f})")
                # Forbid large grey outer dashboard wrapper cards on diagrams
                if is_diagram and w > 250 and h > 140 and fill in ("#F6F7F9", "#F4F4F5", "#F8FAFC"):
                    errs.append(f"{name}: forbidden large grey dashboard wrapper card ({w:.0f}x{h:.0f})")
                # Warn on dashed/dotted boxes with shaded/grey backgrounds on diagrams
                if is_diagram and elem.attrib.get("stroke-dasharray") and fill not in ("", "NONE", "#FFFFFF", "WHITE"):
                    warns.append(f"{name}: shaded dashed rect ({w:.0f}x{h:.0f}, fill={fill})")
                # Detect grey pill spam
                if is_diagram and rx >= 8 and 16 <= h <= 30 and fill in ("#F4F4F5", "#F6F7F9", "#F1F5F9"):
                    grey_pills += 1
            elif tag == "line":
                x1, y1 = float(elem.attrib.get("x1", "0")), float(elem.attrib.get("y1", "0"))
                x2, y2 = float(elem.attrib.get("x2", "0")), float(elem.attrib.get("y2", "0"))
                stroke = elem.attrib.get("stroke", "").upper()
                if abs(x1 - x2) < 1.0 and abs(y2 - y1) > 180 and 350 <= x1 <= 450 and stroke in (
                    "#E4E4E7", "#CBD5E1", "#D4D4D8"
                ):
                    errs.append(f"{name}: forbidden tall vertical center divider line at x={x1:.0f}")
            elif tag == "text":
                txt = "".join(elem.itertext()).strip()
                if not txt:
                    continue
                x = float(elem.attrib.get("x", "0"))
                y = float(elem.attrib.get("y", "0"))
                size = float(elem.attrib.get("font-size", "11"))
                weight = int(elem.attrib.get("font-weight", "400"))
                anchor = elem.attrib.get("text-anchor", "start")
                fam = elem.attrib.get("font-family", "")
                mono = "Mono" in fam
                if weight >= 600:
                    bold_count += 1
                tw = _approx_text_w(txt, size, weight, mono)
                x0 = x if anchor == "start" else (x - tw if anchor == "end" else x - tw / 2)
                x1 = x0 + tw
                y0, y1 = y - size * 0.80, y + size * 0.22
                if x0 < 3.0 or x1 > cw - 3.0 or y0 < 1.0 or y1 > ch - 1.0:
                    errs.append(f"{name}: text near/outside canvas edge: {txt!r} ({x0:.1f}..{x1:.1f}, {y0:.1f}..{y1:.1f})")
                text_boxes.append((x0, y0, x1, y1, txt))

        if grey_pills > 0:
            warns.append(f"{name}: {grey_pills} grey rounded pill(s) — prefer open typography or bespoke geometry")
        if text_boxes and bold_count / len(text_boxes) > 0.55:
            warns.append(f"{name}: {bold_count}/{len(text_boxes)} labels bold/semibold — check typographic hierarchy")

        # Micro-spacing check: flag overlaps AND cramped same-row gaps (< 8 px between distinct labels)
        for i, (ax0, ay0, ax1, ay1, sa) in enumerate(text_boxes):
            for bx0, by0, bx1, by1, sb in text_boxes[i + 1:]:
                y_ov = min(ay1, by1) - max(ay0, by0)
                if y_ov <= 2.0:
                    continue
                x_ov = min(ax1, bx1) - max(ax0, bx0)
                if x_ov > 1.0:
                    errs.append(f"{name}: text overlap {sa!r} vs {sb!r} ({x_ov:.1f}px)")
                else:
                    h_gap = max(bx0 - ax1, ax0 - bx1)
                    if 0 <= h_gap < 8.0 and not (sa.endswith(",") or sb.startswith(",")):
                        warns.append(f"{name}: cramped horizontal gap ({h_gap:.1f}px) between {sa!r} and {sb!r}")

        # Text-vs-rect-border collision check on diagrams: flag external label clipping a stroked box edge
        if is_diagram:
            for (tx0, ty0, tx1, ty1, stxt) in text_boxes:
                tcx, tcy = (tx0 + tx1) / 2.0, (ty0 + ty1) / 2.0
                for (rx0, ry0, rx1, ry1) in rect_boxes:
                    # Skip if text center is cleanly inside the box (internal label)
                    if rx0 + 1 <= tcx <= rx1 - 1 and ry0 + 1 <= tcy <= ry1 - 1:
                        continue
                    # Flag if text bbox crosses or clips the box boundary
                    if tx0 < rx1 - 1.0 and tx1 > rx0 + 1.0 and ty0 < ry1 - 1.0 and ty1 > ry0 + 1.0:
                        errs.append(f"{name}: label {stxt!r} clips stroked box ({rx0:.0f},{ry0:.0f}..{rx1:.0f},{ry1:.0f})")
                        break

    return errs, warns


def build_contact_sheet(active_stems: list[str]) -> str:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return "skipped contact sheet (PIL unavailable)"
    imgs = []
    for stem in active_stems:
        p = FIGS / f"{stem}.png"
        if p.exists():
            imgs.append((stem, Image.open(p).convert("RGB")))
    if not imgs:
        return "no PNGs"
    cols = 3
    cell_w = 520
    rows_n = (len(imgs) + cols - 1) // cols
    scaled = []
    for stem, im in imgs:
        scale = cell_w / im.width
        nh = int(im.height * scale)
        scaled.append((stem, im.resize((cell_w, nh), Image.LANCZOS)))
    row_hs = []
    for r in range(rows_n):
        row_hs.append(max(im.height for _, im in scaled[r * cols:(r + 1) * cols]) + 36)
    pad = 20
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, sum(row_hs) + (rows_n + 1) * pad), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    y = pad
    for r in range(rows_n):
        x = pad
        for stem, im in scaled[r * cols:(r + 1) * cols]:
            draw.text((x + 4, y + 4), stem, fill=(24, 24, 27))
            canvas.paste(im, (x, y + 24))
            x += cell_w + pad
        y += row_hs[r] + pad
    out_p = FIGS / "all_figures_grid.png"
    canvas.save(out_p)
    return f"wrote {out_p.name} ({len(imgs)} figs)"


def check_docx() -> list[str]:
    errs = []
    if not DOCX.exists() or DOCX.stat().st_size < 100_000:
        errs.append("DESIGN_DOC.docx missing or suspiciously small")
    elif DOCX.stat().st_mtime < DOC.stat().st_mtime - 5:
        errs.append("DESIGN_DOC.docx is older than DESIGN_DOC.md (re-run export_docx.py)")
    return errs


def main() -> int:
    doc_errs, active_stems = check_doc()
    svg_errs, svg_warns = check_svgs(active_stems)
    errs = doc_errs + svg_errs + check_docx()
    grid_msg = build_contact_sheet(active_stems)
    if svg_warns:
        print(f"MICRO-TYPOGRAPHY WARNINGS ({len(svg_warns)}):")
        for w in svg_warns:
            print(f"  ! {w}")
    if errs:
        print(f"BLOG GATE FAILED ({len(errs)} issues) [{grid_msg}]:")
        for e in errs:
            print(f"  - {e}")
        return 1
    words = len(DOC.read_text().split())
    print(f"BLOG GATE PASSED ({len(active_stems)} active figures, 0 errors, {len(svg_warns)} warnings, {words} words) [{grid_msg}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
