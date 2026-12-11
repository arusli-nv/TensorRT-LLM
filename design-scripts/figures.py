"""Slide-only figures: variants, crops and splits of the doc figures.

Each function returns an SVG string. They reuse the doc's drawing primitives and data so the slides
and the doc stay one source; nothing here writes into ../figures.
"""
import re
import sys
from pathlib import Path

DESIGN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DESIGN))

import svg_diagrams as D  # noqa: E402
from svg_diagrams import (DASH, DASH_FINE, G1, G4, G5, INK, INK2, MUTED, N2, N3, R4, R5,  # noqa: E402
                          WHITE, BORDER, Svg, baseline, centred)

FIG = DESIGN / "figures"


def doc_svg(name):
    return (FIG / f"{name}.svg").read_text()


def _size(svg):
    m = re.search(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', svg)
    return float(m.group(1)), float(m.group(2))


def stack(svg, bands, gap=0.0):
    """Stack horizontal bands [(y0, y1), ...] of one SVG into a new SVG, top to bottom."""
    w, _ = _size(svg)
    body = re.sub(r"^<svg[^>]*>", "", svg.strip())
    body = re.sub(r"</svg>\s*$", "", body)
    parts, y = [], 0.0
    for y0, y1 in bands:
        h = y1 - y0
        parts.append(f'<svg x="0" y="{y:.1f}" width="{w}" height="{h:.1f}" '
                     f'viewBox="0 {y0:.1f} {w} {h:.1f}" overflow="hidden">{body}</svg>')
        y += h + gap
    total = y - gap
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {total:.1f}" '
            f'width="{w}" height="{total:.1f}"><rect width="{w}" height="{total:.1f}" '
            f'fill="#FFFFFF"/>' + "".join(parts) + "</svg>")


def fig04_failover():
    return stack(doc_svg("fig04_recovery_protocol"), [(0, 262), (515, 557)])


def fig04_rejoin():
    return stack(doc_svg("fig04_recovery_protocol"), [(0, 32), (286, 557)])


def fig01_wide_ep(dead=None):
    """One MoE layer on four GPUs (DEP4); dead=2 is the doc's Figure 1, dead=None is healthy."""
    head, name = 13.5, 14.0
    lx0, lw, gap = 150.0, 626.0, 20.0
    lane_w = (lw - 3 * gap) / 4.0
    lxs = [lx0 + i * (lane_w + gap) for i in range(4)]
    lcs = [x + lane_w / 2.0 for x in lxs]
    cx_mid = lx0 + lw / 2.0
    link = N3

    req_y = 18.0
    sched_w, sched_h, sched_y = 160.0, 38.0, 40.0
    fan_y = 102.0
    box_y = 118.0
    attn_y, attn_h = box_y + 44.0, 40.0
    er, row1, row2 = 20.0, box_y + 196.0, box_y + 248.0
    box_h = row2 + er + 18.0 - box_y
    g = Svg(D.W, box_y + box_h + 8.0)

    g.text(cx_mid, baseline(req_y, head), "REQUESTS", head, 500, INK, "middle", mono=True,
           tracking=0.4)
    g.arrow(cx_mid, req_y + 10, cx_mid, sched_y - 2, link, 1.2)
    g.rect(cx_mid - sched_w / 2, sched_y, sched_w, sched_h, WHITE, INK, sw=1.3, rx=6)
    centred(g, cx_mid - sched_w / 2, sched_y, sched_w, sched_h, "Scheduler", name, 500, INK)

    g.line(cx_mid, sched_y + sched_h, cx_mid, fan_y, link, 1.2)
    g.line(lcs[0], fan_y, lcs[3], fan_y, link, 1.2)
    for i, cx in enumerate(lcs):
        if i != dead:
            g.arrow(cx, fan_y, cx, attn_y - 2, link, 1.2)

    for i, x in enumerate(lxs):
        d = (i == dead)
        g.rect(x, box_y, lane_w, box_h, WHITE, R4 if d else BORDER, sw=1.3 if d else 1.1,
               rx=8, dash=DASH if d else None)
        g.text(x + 12, baseline(box_y + 20, head), f"GPU {i}", head, 500, R5 if d else INK,
               mono=True, tracking=0.4)
        ax, aw = x + 14, lane_w - 28
        g.rect(ax, attn_y, aw, attn_h, WHITE, N3 if d else INK, sw=1.2 if d else 1.3, rx=6,
               dash=DASH if d else None)
        centred(g, ax, attn_y, aw, attn_h, f"DP Attn {i}", name, 500, MUTED if d else INK)

    top, bot = attn_y + attn_h + 3.0, row1 - er - 8.0
    live = [i for i in range(4) if i != dead]
    for s in live:
        for t in live:
            if s == t and dead is not None and s != 3:
                g.arrow(lcs[s], top, lcs[s], row2 - er - 3, G4, 1.4)
                continue
            step = 0.0 if s == t else 11.0 * (t - s)
            g.arrow(lcs[s] + step, top, lcs[t] - step, bot, link, 1.2)
    mid = (top + bot) / 2.0
    for y, row in ((mid, "ALL-TO-ALL"), (row1, "EXPERTS"), (row2, "SPARE SLOTS")):
        g.text(24, baseline(y, head), row, head, 500, INK2, mono=True, tracking=0.4)

    specs = ((("E0", "E1"), "E4"), (("E2", "E3"), "E5"), (("E4", "E5"), None),
             (("E6", "E7"), None))
    for i, (own, spare) in enumerate(specs):
        xs = (lcs[i] - 32.0, lcs[i] + 32.0)
        for j, e in enumerate(own):
            if i == dead:
                g.circle(xs[j], row1, er, WHITE, N3, sw=1.2, dash=DASH)
                centred(g, xs[j] - er, row1 - er, 2 * er, 2 * er, e, name, 500, MUTED)
            else:
                g.circle(xs[j], row1, er, WHITE, INK, sw=1.3)
                centred(g, xs[j] - er, row1 - er, 2 * er, 2 * er, e, name, 500, INK)
        if spare and dead is not None:
            g.circle(lcs[i], row2, er, G1, G4, sw=1.6)
            centred(g, lcs[i] - er, row2 - er, 2 * er, 2 * er, spare, name, 600, G5)
        else:
            g.circle(lcs[i], row2, er, WHITE, N2, sw=1.0, dash=DASH_FINE)
    return g.render()


FIGURES = {
    "s_fig01_healthy": lambda: fig01_wide_ep(None),
    "s_fig01_failed": lambda: fig01_wide_ep(2),
    "s_fig04_failover": fig04_failover,
    "s_fig04_rejoin": fig04_rejoin,
    **{name: (lambda n=name: (DESIGN / "whiteboard" / f"{n}.svg").read_text())
       for name in ("ov2_failure_during_failover", "ov3_failure_during_rejoin",
                    "ov4_joiner_fails", "ov5_join_waits")},
}
