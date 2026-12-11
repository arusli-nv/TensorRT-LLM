---
name: figures
description: Design, draw and review the Wide-EP fault-tolerance blog figures (svg_diagrams.py, svg_charts.py) to frontier-lab quality. Read before any figure work or figure feedback; the single source of truth for figure style.
---
# Figures
Aim: the clarity and polish of the refs below, not their look. D = `.wideep-ft-runs/claude/design/`.

## Principles
1. Show the whole system if it gives context, but highlight one path or one change; everything else is thin, gray or dotted. The eye needs one place to land.
2. Find the surprising idea and show it, often as a contrast; don't inventory the mechanism. One story per figure, sayable in one sentence, and the figures read in order tell the post's story alone. Test: hide any element; if the story still reads, delete it. Two side-by-side panels become two figures unless the comparison is the point. When two panels share content, draw it once and split only where they differ. Show the problem beside the fix only when the contrast is the insight and prose alone won't convince; otherwise explain the problem in prose and draw the solution.
3. Shape carries meaning, and the same shape means the same thing in every figure. Memory is a strip of cells along an address, time is an axis with lanes, a protocol is a sequence, experts are circles. Use an outline only for a real boundary (GPU, node, process), and group by whitespace. Readers decode shape before text. The same process uses the same stage names and order in every figure and in the prose, taken from the code.
4. Labels have one to four words. Test: a label that needs a verb, or a legend that could be a direct label, moves to the caption. No subtitles: a label is one line, and a second-line qualifier (units, counts, "reused", "3 per slice") goes in the caption or is shown by the geometry, unless the figure cannot be read without it. Every unlabelled mark must be obvious to a stranger. Draw a mechanism's shape (convergence, fan-out, before/after) rather than naming it in a label. Geometry is deliberate: short horizontal and vertical arrows on a shared grid, aligned edges, no diagonals and no crossings, and everything quiet except the one point. Choose the lightest form that works (a sentence, a table, then a chart or diagram), and use only existing data; say what is missing rather than filling it.
5. Use two fonts, each in one role, in every figure. Mono caps is for structure (containers, edges, axes, events) and Inter is for the names of things. A font that changes role looks accidental.
6. Type is quiet but readable where it lands. Test: once embedded, the smallest label is at least three quarters of body text, as in the OpenAI refs. That is 13.5 px on our 800 px canvas, which the doc shows at 6.5 in beside 10.5 pt body text. Get there with fewer labels, not bigger boxes. Gaps between siblings are equal, siblings align on centers and strokes have one weight. Readers notice details before they notice ideas.
7. Color is information. Green marks active or restored state; red marks only the failed element and its direct effect, in two or three marks. Dashed means inactive in every figure. Everything else is black, white and gray, with no fills except a light tint on the one highlighted element. Color that means nothing dilutes color that does.
8. Each chart makes one claim. Label lines and events in place, show values only where the claim needs them, and give paired panels the same scale.

## Defaults
These come from issues that kept recurring. Use judgment and break one when it makes a figure clearer, and say when you do.
- Labels name things; the caption and prose explain. Cut any label that is a sentence ("each rank polls only its own memory", "all ready") or repeats the caption, a header or another label. Fewer, well-placed labels beat more.
- One text system: mono caps for structure, sans for names. No lowercase tags beside mono titles, no "X, Y" labels, nothing that reads as generated.
- Attach each label to what it names, placed the same way everywhere; nothing floats or wedges between arrows.
- A stranger can read every mark: no unexplained blocks, empty boxes, chips, abbreviations or colors. Label once, not in every cell.
- Show the mechanism and the one surprising idea, not only the effect. Put problem beside fix only when the contrast is the insight; then the panels mirror exactly, with a clear gap.
- Short straight arrows, no diagonals or crossings, things aligned under what they map to.
- Group with lanes or whitespace, not nested boxes with labels cut into borders, unless a frame marks a real scope or state. No in-figure titles or subtitles.
- Color means one thing in every figure: green restored, red failed, gray otherwise. Quiet ink on ordinary marks, strong ink only on the point.
- Sizes, positions and order are true to the code and data (a small scratch buffer, real offsets, step order, the measured n). Units of memory carry the doc's one name: GPU HBM, host RAM, pinned host RAM only where pinning matters.
- Figure, caption, prose and code agree; terms match the doc's (a 60 s detection window is not a timeout).
- Clarity beats compactness: detail is welcome when it explains and is labelled. Labels get room, tighter within a group, looser between groups.
- Before finishing, walk each figure's mechanism against the code and data in a line or two.

## Method
1. Write the story sentence and the code mechanism it shows, checked in the code and the final data, and pick the primary ref for its kind.
2. Render: `cd D && PYTHONPATH=/tmp/svg_env:/tmp/docx_env python3 svg_diagrams.py` (charts: `svg_charts.py`); `verify()` must pass.
3. Run `/usr/bin/python3 -B contact_sheet.py pair figures/<fig>.png <ref>` and view that one image. Where does ours read worse?
4. Fix, then repeat steps 2-3 once.
5. Build the doc (`export_docx.py`), run `contact_sheet.py sheet`, and check every figure together, taken from the built doc. Use the same primitives (`Svg`, palette, `cpu_chip`, `ortho_arrow`) and the same terms (Rank N, GPU N, host RAM) everywhere.

## Feedback
Turn each comment into a one-line principle and apply it to every figure it touches in the same pass. Add it here only if it is general; one-off fixes stay in the code. A figure the user approved keeps its design; restyle it, don't redesign it. When a rule here conflicts with an explicit user instruction, follow the instruction and flag the conflict. Per-figure history is in `D/USER_FEEDBACK_DIGEST.md` section 3.

## Refs (D/frontier_corpus/figures/)
Primary, one per kind:
- Highlight one path: `openai/oai_mrc_Diagram_2_-_desktop_-_light.png`
- Memory and addresses: `openai/oai_mrc_Diagram_4_-_desktop_-_light.png`
- Protocol over time: `openai/oai_voice_Sequence_web_light__1_.png`
- Components: `openai/oai_voice_Relay_web_light.png`
- Chart: `openai/oai_mrc_Diagram_5_-_desktop_-_light.png`

Secondary, consult only if the primary doesn't fit: `openai/openai_git_1_*`, `openai_git_2_*` (chart), `openai_git_3_*`, `oai_pg_3_cascading_replication`, `oai_triton_gpu_architecture`, `oai_k8s2500_disk_latency` (chart); `systems/stripe_dual_writing`, `cf_1118_5xx_chart` (chart), `anth_postmortem_timeline`.
