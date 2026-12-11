---
name: slides
description: Build, render and review the Wide-EP fault-tolerance talk (design/slides/build.py) to frontier quality. Read before any slide work or slide feedback; the single source of truth for slide style.
---

# Slides

The deck is the 30-minute internship final talk plus a hidden-in-spirit appendix for the whiteboard
session. The figures and numbers come from `design/DESIGN_DOC.md`; the slides add no claims.

## Pipeline
- `design/slides/build.py` defines every slide as data and writes `deck.pptx` on the NVIDIA template.
  Build from `design/slides` with `PYTHONPATH=/tmp/pptx_env:/tmp/svg_env:/tmp/font_env python3 build.py`
  (python-pptx and pymupdf, resvg_py, fontTools; node-local envs on oci-hsg-cs-001-vscode-02).
- `bash .wideep-ft-runs/claude/tools/render_deck.sh` renders through LibreOffice on a CPU node with
  the real NVIDIA Sans (`slides/fonts`, instanced from nvidia.com's variable web font) and prints every
  rendered text line. Read that list: every line break must be one you chose.
- Figures come from `design/figures/*.svg`, re-rendered for slides in NVIDIA Sans; slide-only redraws
  live in `design/slides/figures.py` and reuse the doc's drawing code and data.
- The font lacks the glyphs for the right arrow and almost-equal; never put them on a slide.
- Show the user each slide as an image with a direct file link.

## Style (user rulings, 2026-12-02)
- Slide 1 is the midpoint's title slide word for word, with "Midpoint" -> "Final" and the date.
- Titles are plain noun phrases everyone understands ("Time to serve again", "Restarting a failed
  rank", "Accuracy"). Never a slogan, a contrast pair ("X in seconds, Y in minutes"), a colon, a
  metaphor or a teaching line. Sentence case, one line.
- A slide gets a title only when it names a concept the audience must hold (each design mechanism,
  two look-alike charts, tables, text slides). No title when the figure's own labels already say
  what it is (hero, time-to-serve bars, degraded sweep, long-run timeline, accuracy) or when the
  slide is a build of the previous one (healthy then failed Wide-EP).
- Every title sits at one fixed position (left margin, 1.7 in from the top, 88 pt, as in the
  midpoint); content is as large as fits and centered in the area below it.
- No subtitles, no in-figure titles, no captions, no footers, no logo on content slides. Detail goes
  in the speaker notes, as short bullets.
- One font: NVIDIA Sans everywhere, figures included.
- Color: green for restored, red only for the fault, gray for everything else.
- Figures as large as the slide allows; redraw freely at slide scale (split, enlarge, crop, build-ups,
  new diagrams) with the same data and style. Figure text must be readable from the back of a room.
- Section breaks are plain white slides with one short word or phrase.
- No internship-reflection slide; that part is spoken.
- Only appendix slides are numbered (A1, A2, ...), small and gray, so the whiteboard session can jump.
- Minimal: question every element; if the slide reads without it, cut it.

## References
The design set is `design/.recovered/preview/ref_design_set.png`: Jason Wei (structure, few words),
Andrew Lampinen (one diagram, one annotation), Apple M3 bars (only the new result in color), Apple M4
callout (one hairline leader), OpenAI o3 frontier (one colored line among gray), Vercel fluid compute
(a mechanism as one tiny timeline).

## Review
- Before showing the user: render, read every slide image yourself, check the line list, and check
  every number on slides and in notes against the doc.
- Blind judges (other model families) get the contact sheet and the reference board and name the
  weakest slides with specific fixes; fix those, then re-render.
