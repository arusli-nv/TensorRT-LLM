#!/usr/bin/env python3
"""Generate the 9 system diagrams for DESIGN_DOC.md (clean, headerless editorial SVG).

Unified visual grammar across every figure:
  - Palette: neutral charcoal/gray + emerald green (active/restored/healthy) + rose red (failure only).
  - Shapes:
      * Sharp rectangles (rx=0): memory, buffers, tables, physical HBM, KV cache, physical pages.
      * Capsules (rx=12): virtual address spaces / virtual slots.
      * Rounded rectangles (rx=6): processes, worker CPUs, kernels, protocol stages, nodes.
      * Compact blocks (rx=2): MoE experts.
      * Solid hairline white frames: logical boundaries (never tinted dashed containers).
  - Zero subtitles inside cards or lanes; zero prose sentences inside diagrams.
"""
from html import escape
from pathlib import Path
import math
import re
import resvg_py
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures"
FONT_DIR = ROOT / "fonts"

W = 800

# Unified 2-accent editorial palette (neutrals + emerald green + rose red)
INK = "#18181B"
INK2 = "#3F3F46"
MUTED = "#71717A"
BORDER = "#D4D4D8"
ARROW_INK = "#52525B"
RULE = "#E4E4E7"
SURFACE = "#F6F7F9"
WHITE = "#FFFFFF"

# Emerald (healthy / active / FT / restored)
G1 = "#EAF5E4"
G2 = "#CCE9BE"
G4 = "#2F7D18"
G5 = "#1B4D0E"

# Rose (fault / evicted / hang / stale write only)
R1 = "#FDF2F2"
R2 = "#FAD4D4"
R4 = "#C83E3E"
R5 = "#A32828"

# Neutral grays (pure zinc neutrals — zero blue tint!)
N1 = "#F4F4F5"
N2 = "#D4D4D8"
N3 = "#A1A1AA"
N4 = "#71717A"
N5 = "#3F3F46"

SANS = "Inter"
MONO = "JetBrains Mono"
DASH = "4.5 3.5"
DASH_FINE = "3 3"
FS = 13.5  # label size shared by fig03 to fig09


def text_width(s, size, weight=400, mono=False):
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


def baseline(cy, size):
    return cy + size * 0.35


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.parts = []
        self.defs = []

    def add(self, s):
        self.parts.append(s)

    raw = add

    def rect(self, x, y, w, h, fill=WHITE, stroke=INK2, sw=1.15, rx=6, dash=None):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ' stroke="none"'
        da = f' stroke-dasharray="{dash}"' if dash else ""
        r = f' rx="{rx}"' if rx else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                 f'fill="{fill}"{st}{r}{da}/>')

    def circle(self, cx, cy, r, fill=WHITE, stroke=INK2, sw=1.3, dash=None):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ' stroke="none"'
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"{st}{da}/>')

    def line(self, x1, y1, x2, y2, stroke=RULE, sw=1.0, dash=None, cap="round"):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}"{da}/>')

    def chevron(self, x, y, dx, dy, stroke=INK2, sw=1.35, size=5.0):
        px, py = -dy, dx
        ax, ay = x - dx * size + px * (size * 0.72), y - dy * size + py * (size * 0.72)
        bx, by = x - dx * size - px * (size * 0.72), y - dy * size - py * (size * 0.72)
        self.add(f'<path d="M {ax:.1f} {ay:.1f} L {x:.1f} {y:.1f} L {bx:.1f} {by:.1f}" '
                 f'fill="none" stroke="{stroke}" stroke-width="{sw}" '
                 f'stroke-linecap="round" stroke-linejoin="round"/>')

    def arrow(self, x1, y1, x2, y2, stroke=INK2, sw=1.35, dash=None, head=True):
        self.line(x1, y1, x2, y2, stroke, sw, dash=dash)
        if head:
            dx, dy = x2 - x1, y2 - y1
            d = math.hypot(dx, dy) or 1.0
            self.chevron(x2, y2, dx / d, dy / d, stroke, sw)

    def quad_arrow(self, x1, y1, cx, cy, x2, y2, stroke=INK2, sw=1.35, dash=None, head=True):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}" '
                 f'fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}/>')
        if head:
            dx, dy = x2 - cx, y2 - cy
            d = math.hypot(dx, dy) or 1.0
            self.chevron(x2, y2, dx / d, dy / d, stroke, sw)

    def ortho_arrow(self, pts, stroke=INK2, sw=1.35, r=7.0, dash=None, head=True):
        if len(pts) < 2:
            return
        d_parts = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for i in range(1, len(pts) - 1):
            p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
            v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            rr = min(r, l1 / 2.0, l2 / 2.0)
            if rr > 0.5:
                ax, ay = p1[0] - v1x / l1 * rr, p1[1] - v1y / l1 * rr
                bx, by = p1[0] + v2x / l2 * rr, p1[1] + v2y / l2 * rr
                d_parts.append(f"L {ax:.1f} {ay:.1f} Q {p1[0]:.1f} {p1[1]:.1f} {bx:.1f} {by:.1f}")
            else:
                d_parts.append(f"L {p1[0]:.1f} {p1[1]:.1f}")
        d_parts.append(f"L {pts[-1][0]:.1f} {pts[-1][1]:.1f}")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{" ".join(d_parts)}" fill="none" stroke="{stroke}" '
                 f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{da}/>')
        if head:
            dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
            d = math.hypot(dx, dy) or 1.0
            self.chevron(pts[-1][0], pts[-1][1], dx / d, dy / d, stroke, sw)

    def text(self, x, y, s, size=11.5, weight=400, fill=INK, anchor="start",
             mono=False, tracking=None):
        fam = MONO if mono else SANS
        wt = 500 if (mono and weight < 600) else weight
        tr = f' letter-spacing="{tracking}"' if tracking else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
                 f'font-weight="{wt}" fill="{fill}" text-anchor="{anchor}"{tr}>'
                 f'{escape(s)}</text>')

    def render(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'width="{self.w}" height="{self.h}">'
                f'<rect width="{self.w}" height="{self.h}" fill="{WHITE}"/>'
                + "".join(self.parts) + "</svg>")


def centred(g, x, y, w, h, s, size=11.5, weight=500, fill=INK, mono=False):
    g.text(x + w / 2, baseline(y + h / 2, size), s, size, weight, fill, "middle", mono=mono)


def save(svg, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s = svg.render()
    (OUT_DIR / f"{name}.svg").write_text(s)
    png = resvg_py.svg_to_bytes(svg_string=s, zoom=3,
                                font_dirs=[str(FONT_DIR)], font_family="Inter")
    (OUT_DIR / f"{name}.png").write_bytes(bytes(png))
    print(f"wrote {name}.svg / .png")


# ==========================================================================
# fig01: one MoE layer on four GPUs after GPU 2 crashes
# ==========================================================================
def fig01_architecture():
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
    g = Svg(W, box_y + box_h + 8.0)

    g.text(cx_mid, baseline(req_y, head), "REQUESTS", head, 500, INK, "middle", mono=True, tracking=0.4)
    g.arrow(cx_mid, req_y + 10, cx_mid, sched_y - 2, link, 1.2)
    g.rect(cx_mid - sched_w / 2, sched_y, sched_w, sched_h, WHITE, INK, sw=1.3, rx=6)
    centred(g, cx_mid - sched_w / 2, sched_y, sched_w, sched_h, "Scheduler", name, 500, INK)

    g.line(cx_mid, sched_y + sched_h, cx_mid, fan_y, link, 1.2)
    g.line(lcs[0], fan_y, lcs[3], fan_y, link, 1.2)
    for i, cx in enumerate(lcs):
        if i != 2:
            g.arrow(cx, fan_y, cx, attn_y - 2, link, 1.2)

    for i, x in enumerate(lxs):
        dead = (i == 2)
        g.rect(x, box_y, lane_w, box_h, WHITE, R4 if dead else BORDER, sw=1.3 if dead else 1.1,
               rx=8, dash=DASH if dead else None)
        g.text(x + 12, baseline(box_y + 20, head), f"GPU {i}", head, 500, R5 if dead else INK,
               mono=True, tracking=0.4)
        ax, aw = x + 14, lane_w - 28
        g.rect(ax, attn_y, aw, attn_h, WHITE, N3 if dead else INK, sw=1.2 if dead else 1.3, rx=6,
               dash=DASH if dead else None)
        centred(g, ax, attn_y, aw, attn_h, f"DP Attn {i}", name, 500, MUTED if dead else INK)

    top, bot = attn_y + attn_h + 3.0, row1 - er - 8.0
    live = (0, 1, 3)
    for s in live:
        for d in live:
            if s == d and s != 3:
                g.arrow(lcs[s], top, lcs[s], row2 - er - 3, G4, 1.4)
                continue
            step = 0.0 if s == d else 11.0 * (d - s)
            g.arrow(lcs[s] + step, top, lcs[d] - step, bot, link, 1.2)
    mid = (top + bot) / 2.0
    for y, row in ((mid, "ALL-TO-ALL"), (row1, "EXPERTS"), (row2, "SPARE SLOTS")):
        g.text(24, baseline(y, head), row, head, 500, INK2, mono=True, tracking=0.4)

    specs = ((("E0", "E1"), "E4"), (("E2", "E3"), "E5"), (("E4", "E5"), None), (("E6", "E7"), None))
    for i, (own, spare) in enumerate(specs):
        xs = (lcs[i] - 32.0, lcs[i] + 32.0)
        for j, e in enumerate(own):
            if i == 2:
                g.circle(xs[j], row1, er, WHITE, N3, sw=1.2, dash=DASH)
                centred(g, xs[j] - er, row1 - er, 2 * er, 2 * er, e, name, 500, MUTED)
            else:
                g.circle(xs[j], row1, er, WHITE, INK, sw=1.3)
                centred(g, xs[j] - er, row1 - er, 2 * er, 2 * er, e, name, 500, INK)
        if spare:
            g.circle(lcs[i], row2, er, G1, G4, sw=1.6)
            centred(g, lcs[i] - er, row2 - er, 2 * er, 2 * er, spare, name, 600, G5)
        else:
            g.circle(lcs[i], row2, er, WHITE, N2, sw=1.0, dash=DASH_FINE)
    save(g, "fig01_architecture")


# ==========================================================================
# fig03: each sender writes its row into every live peer's host RAM; zoom on one packet
# ==========================================================================
def mono_tracked(g, x, y, s, col=INK, anchor="start"):
    g.text(x, baseline(y, FS), s, FS, 500, col, anchor, mono=True, tracking=0.4)


def masked(g, x, y, s, col):
    lw = text_width(s, FS, mono=True) + 14.0
    g.rect(x - lw / 2, y - 10, lw, 20, WHITE, None, rx=0)
    mono_tracked(g, x, y, s, col, "middle")


def cross(g, cx, cy, r=6.5):
    g.line(cx - r, cy - r, cx + r, cy + r, R4, 1.6)
    g.line(cx - r, cy + r, cx + r, cy - r, R4, 1.6)


def fig03a_host_exchange_mech():
    lx, right, ranks, dead = 28.0, W - 28.0, 4, 2
    auth_y, rh, ch, gap = 16.0, 30.0, 24.0, 34.0
    bus_y = auth_y + rh + 20.0
    rank_y = bus_y + 20.0
    strip_y = rank_y + rh + gap
    cys = [strip_y + (k + 0.5) * ch for k in range(ranks)]
    x0 = lx + measured_width("R0", FS, mono=True) + 24.0
    auth = "Authority"
    members = "{0, 1, 3}"
    aw = measured_width(auth, FS, 500) + measured_width(members, FS, mono=True) + 0.4 * len(members) + 38
    col_gap = 56.0
    pitch = (right - x0 + col_gap) / ranks
    cw = pitch - col_gap
    xs = [x0 + i * pitch for i in range(ranks)]
    g = Svg(W, strip_y + ranks * ch + 16.0)

    for k, cy in enumerate(cys):
        g.text(lx, baseline(cy, FS), f"R{k}", FS, fill=N3 if k == dead else MUTED, mono=True)
    for i, x in enumerate(xs):
        gone = i == dead
        g.rect(x, rank_y, cw, rh, WHITE, N3 if gone else INK2, sw=1.2, rx=6, dash=DASH if gone else None)
        centred(g, x, rank_y, cw - (20 if gone else 0), rh, f"Rank {i}", FS, 500, N4 if gone else INK)
        if gone:
            cross(g, x + cw - 16, rank_y + rh / 2, r=5.0)
        for k in range(ranks):
            y = strip_y + k * ch
            if gone or k == dead:
                g.rect(x, y, cw, ch, WHITE, N3, sw=1.1, rx=0, dash=DASH_FINE)
            else:
                g.rect(x, y, cw, ch, N1, N4, sw=1.2, rx=0)
        if not gone:
            g.arrow(x + cw / 2, strip_y - 3, x + cw / 2, rank_y + rh + 4, INK2, 1.4)

    cxs = [x + cw / 2 for x in xs]
    ac = (cxs[0] + cxs[-1]) / 2
    ax = ac - aw / 2
    g.rect(ax, auth_y, aw, rh, WHITE, INK2, sw=1.2, rx=6)
    g.text(ax + 14, baseline(auth_y + rh / 2, FS), auth, FS, 500, INK)
    g.text(ax + aw - 14, baseline(auth_y + rh / 2, FS), members, FS, 500, N4, "end", mono=True,
           tracking=0.4)
    live = [i for i in range(ranks) if i != dead]
    g.line(ac, auth_y + rh, ac, bus_y, INK2, 1.4, cap="butt")
    g.line(cxs[live[0]], bus_y, cxs[live[-1]], bus_y, INK2, 1.4)
    for i in live:
        g.arrow(cxs[i], bus_y, cxs[i], rank_y - 3, INK2, 1.4)
    save(g, "fig03a_host_exchange_mech")


# ==========================================================================
# fig03b: the captured CUDA graph reads fixed tables; failover rewrites the highlighted cells
# ==========================================================================
FIG06_SLOTS_PER_RANK = 3
# Global slot of each expert after failover: GPU g holds E(2g), E(2g + 1) in local slots 0 and 1,
# and the survivors load E4 and E5 into the spare local slot 2 of GPU 0 and GPU 1.
FIG06_SLOT_OF_EXPERT = [0, 1, 3, 4, 0 * FIG06_SLOTS_PER_RANK + 2, 1 * FIG06_SLOTS_PER_RANK + 2, 9, 10]


def fig03b_gpu_tables():
    restored, mask, failed, abort = {4, 5}, [1, 1, 0, 1], 2, 1
    left, t0, right = 28.0, 72.0, W - 28.0
    loop_y, ky, kh = 20.0, 40.0, 40.0
    head_y = ky + kh + 26
    title_y = head_y + 26
    key_y = title_y + 26
    cw, ch = 36.0, 32.0
    cell_y = key_y + 14
    cpu_y = cell_y + ch + 40
    g = Svg(W, cpu_y + 20)

    slot_x = t0 + 16
    mask_x = slot_x + len(FIG06_SLOT_OF_EXPERT) * cw + 32
    divider = mask_x + len(mask) * cw + 20
    host_w = measured_width("PINNED HOST RAM", FS, mono=True) + 0.4 * 15
    abort_c = divider + 14 + host_w / 2
    slot_c = slot_x + len(FIG06_SLOT_OF_EXPERT) * cw / 2
    mask_c = mask_x + len(mask) * cw / 2

    def lane_label(y, s):
        g.text(left, baseline(y, FS), s, FS, fill=MUTED, mono=True)
        assert left + measured_width(s, FS, mono=True) < t0 - 8, s

    gemm_w = 74.0
    a2a_x = slot_c + 152
    stages = [(t0, a2a_x - 24 - t0, "Expert routing"), (a2a_x, right - gemm_w - 24 - a2a_x, "All-to-all"),
              (right - gemm_w, gemm_w, "GEMMs")]
    assert stages[0][0] + stages[0][1] > slot_c + 24
    assert a2a_x + 24 < mask_c and abort_c + 20 < stages[1][0] + stages[1][1]
    for i, (x, w, s) in enumerate(stages):
        g.rect(x, ky, w, kh, WHITE, N3, sw=1.2, rx=6)
        centred(g, x, ky, w, kh, s, FS, 500, N4)
        assert measured_width(s, FS, 500) + 20 < w, s
        if i + 1 < len(stages):
            g.arrow(x + w + 4, ky + kh / 2, stages[i + 1][0] - 4, ky + kh / 2, N3, 1.2)
    first, last = stages[0][0] + stages[0][1] / 2, stages[2][0] + stages[2][1] / 2
    g.ortho_arrow([(last, ky - 3), (last, loop_y), (first, loop_y), (first, ky - 4)], N3, 1.2, r=6)
    masked(g, (first + last) / 2, loop_y, "REPLAY EVERY STEP", N4)
    lane_label(ky + kh / 2, "GPU")

    def drop(cx, title):
        g.circle(cx, ky + kh, 3.2, WHITE, N3, 1.2)
        g.line(cx, ky + kh + 3.2, cx, title_y - 12, N3, 1.2)
        mono_tracked(g, cx, title_y, title, INK, "middle")

    def strip(x0, keys, values, changed, kind):
        fill, st, col = (G1, G4, G5) if kind == "green" else (R1, R4, R5)
        for k, (key, v) in enumerate(zip(keys, values)):
            x, hot = x0 + k * cw, k in changed
            if key is not None:
                g.text(x + cw / 2, baseline(key_y, FS), key, FS, 600 if hot else 500,
                       INK if hot else MUTED, "middle")
            if not hot:
                g.rect(x, cell_y, cw, ch, WHITE, N2, sw=1.2, rx=0)
                centred(g, x, cell_y, cw, ch, str(v), FS, 500, N4, mono=True)
        for k in changed:
            x = x0 + k * cw
            g.rect(x, cell_y, cw, ch, fill, st, sw=1.3, rx=0)
            centred(g, x, cell_y, cw, ch, str(values[k]), FS, 600, col, mono=True)
        return [x0 + k * cw + cw / 2 for k in sorted(changed)]

    g.line(divider, head_y + 12, divider, cell_y + ch, BORDER, 1.0, cap="butt")
    drop(slot_c, "SLOT TABLE")
    hot = strip(slot_x, [f"E{e}" for e in range(len(FIG06_SLOT_OF_EXPERT))], FIG06_SLOT_OF_EXPERT,
                restored, "green")
    drop(mask_c, "RANK MASK")
    hot += strip(mask_x, [str(r) for r in range(len(mask))], mask, {failed}, "red")
    drop(abort_c, "ABORT FLAG")
    hot += strip(abort_c - cw / 2, [None], [abort], {0}, "red")

    def region(x1, x2, label):
        g.line(x1, head_y + 6, x1, head_y, N3, 1.1, cap="butt")
        g.line(x1, head_y, x2, head_y, N3, 1.1, cap="butt")
        g.line(x2, head_y, x2, head_y + 6, N3, 1.1, cap="butt")
        masked(g, (x1 + x2) / 2, head_y, label, MUTED)

    region(slot_x, mask_x + len(mask) * cw, "GPU HBM")
    assert abort_c - host_w / 2 > divider + 8 and abort_c + host_w / 2 < right
    region(divider + 12, right, "PINNED HOST RAM")

    lane_label(cpu_y, "CPU")
    g.line(t0, cpu_y, hot[-1], cpu_y, N4, 1.2)
    for x in hot:
        g.arrow(x, cpu_y, x, cell_y + ch + 4, N4, 1.2)
    save(g, "fig03b_gpu_tables")


# ==========================================================================
# fig04: two barriers at the authority, drawn as bars across every lane
# ==========================================================================
def mono(g, x, y, s, col=INK, anchor="start"):
    g.text(x, baseline(y, FS), s, FS, 500, col, anchor, mono=True)


def trimmed_arrow(g, a, b, stroke, sw, start_gap=0.0, end_gap=0.0, head=True):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy) or 1.0
    ux, uy = dx / d, dy / d
    g.arrow(a[0] + ux * start_gap, a[1] + uy * start_gap,
            b[0] - ux * end_gap, b[1] - uy * end_gap, stroke, sw, head=head)


def fig04_recovery_protocol():
    lx, x0, x1 = 24.0, 112.0, 776.0
    bh, pitch, ch = 26.0, 40.0, 22.0
    pre_end, r2_end, p_start, x_b1, chip_x = 240.0, 228.0, 282.0, 374.0, 405.0
    cw = text_width("7C1E", FS, mono=True) + 14
    r_start = chip_x + cw + 18
    x_b2, s_start = 681.0, 699.0
    p_end = {0: 330.0, 1: 342.0, 2: 336.0, 3: 356.0}
    r_end = {0: 620.0, 1: 642.0, 2: 630.0, 3: 663.0}
    t_fail, t_trig = 236.0, 252.0
    tops = (48.0, 300.0)
    y_axis = tops[1] + 30 + 4 * pitch + bh / 2 + 30
    g = Svg(W, y_axis + 24.0)
    survivors = (0, 1, 3)

    for xb, s in ((x_b1, "BARRIER 1"), (x_b2, "BARRIER 2")):
        mono(g, xb, 16.0, s, INK, "middle")

    def panel(top, rejoin):
        y_auth = top + 30
        lanes = {r: y_auth + pitch * (r + 1) for r in range(4)}
        y_bot = lanes[3] + bh / 2
        live = (0, 1, 2, 3) if rejoin else survivors

        g.text(lx, baseline(top, FS), "REJOIN" if rejoin else "FAILOVER", FS, 700, INK,
               mono=True)
        mono(g, (x0 + pre_end) / 2, top, "SERVE", MUTED, "middle")
        mono(g, (p_start + max(p_end.values())) / 2, top, "PAUSE", MUTED, "middle")
        mono(g, (r_start + max(r_end.values())) / 2, top, "RESTORE EXPERTS", MUTED, "middle")
        mono(g, chip_x + cw / 2, top, "DIGEST", MUTED, "middle")
        mono(g, (s_start + x1) / 2, top, "SERVE", MUTED, "middle")

        g.line(x0, y_auth, x1, y_auth, N3, 1.2)
        mono(g, lx, y_auth, "AUTHORITY")
        for r, y in lanes.items():
            g.line(x0, y, x1 if (rejoin or r != 2) else t_fail, y, RULE, 1.2)
            mono(g, lx, y, f"RANK {r}", INK if (rejoin or r != 2) else N3)

        def box(xa, xb, r, fill=WHITE, stroke=N4):
            g.rect(xa, lanes[r] - bh / 2, xb - xa, bh, fill, stroke, sw=1.2, rx=5)

        def chip(x, r, s):
            g.rect(x, lanes[r] - ch / 2, cw, ch, WHITE, INK2, sw=1.1, rx=4)
            mono(g, x + 7, lanes[r], s)

        def barrier(xb, ends, stop):
            for r in live:
                g.line(ends[r] + 3, lanes[r], stop - 3, lanes[r], N3, 1.2, dash=DASH_FINE)
            g.line(xb, y_auth, xb, y_bot, N4, 1.4, cap="butt")
            g.circle(xb, y_auth, 4.5, WHITE, N4, 1.4)

        for r in survivors:
            box(x0, pre_end, r, G1, G4)
        trig = G4 if rejoin else R4
        if rejoin:
            box(x0, pre_end, 2)
            centred(g, x0, lanes[2] - bh / 2, pre_end - x0, bh, "Off-path startup", FS, 500, INK2)
            box(p_start, p_end[2], 2)
            centred(g, p_start, lanes[2] - bh / 2, p_end[2] - p_start, bh, "Ready", FS, 500, INK2)
        else:
            box(x0, r2_end, 2, G1, G4)
            k = 6.0
            g.line(t_fail - k, lanes[2] - k, t_fail + k, lanes[2] + k, R4, 2.0)
            g.line(t_fail - k, lanes[2] + k, t_fail + k, lanes[2] - k, R4, 2.0)
        g.line(t_trig, y_auth, t_trig, lanes[3], trig, 1.2)
        for r in survivors:
            g.arrow(t_trig, lanes[r], p_start - 3, lanes[r], trig, 1.2)
        g.circle(t_trig, y_auth, 4.0, trig, WHITE, 1.2)
        if rejoin:
            g.circle(t_trig, lanes[2], 4.0, trig, WHITE, 1.2)
        for r in survivors:
            box(p_start, p_end[r], r)
        barrier(x_b1, p_end, x_b1)
        for r in live:
            chip(chip_x, r, "A93F" if rejoin else "7C1E")
            box(r_start, r_end[r], r)
        barrier(x_b2, r_end, x_b2)
        for r in live:
            box(s_start, x1, r, G1, G4)

    panel(tops[0], False)
    panel(tops[1], True)
    g.arrow(x0, y_axis, x1, y_axis, N3, 1.1)
    mono(g, x1, y_axis + 16, "TIME", MUTED, "end")
    save(g, "fig04_recovery_protocol")


# ==========================================================================
# fig05: wait-for graph over eight ranks with Rank 7 hung
# ==========================================================================
def fig05_hang_chain():
    r, fs = 29.0, 13.5
    rows = [40.0 + i * 72.0 for i in range(4)]
    mid = (rows[1] + rows[2]) / 2.0
    a, b, c = 180.0, 400.0, 600.0
    lab_y = rows[3] + r + 32.0
    g = Svg(W, lab_y + 18.0)

    def mono(x, y, s, col, anchor="middle"):
        g.text(x, baseline(y, fs), s, fs, 500, col, anchor, mono=True)

    def node(pt, name, sink=False):
        if sink:
            g.circle(pt[0], pt[1], r, R1, R4, sw=1.4, dash=DASH)
            g.text(pt[0], baseline(pt[1], fs), name, fs, 600, R5, "middle")
        else:
            g.circle(pt[0], pt[1], r, WHITE, N4, sw=1.2)
            g.text(pt[0], baseline(pt[1], fs), name, fs, 500, INK2, "middle")

    def link(p, q):
        dx, dy = q[0] - p[0], q[1] - p[1]
        d = math.hypot(dx, dy) or 1.0
        g.arrow(p[0] + dx / d * (r + 2), p[1] + dy / d * (r + 2),
                q[0] - dx / d * (r + 3), q[1] - dy / d * (r + 3), N4, 1.2)

    pts = {0: (a, rows[0]), 1: (a, rows[1]), 2: (a, rows[2]),
           3: (b, rows[0]), 4: (b, rows[1]), 5: (b, rows[2]), 6: (b, rows[3]),
           7: (c, mid)}
    for s, d in ((0, 3), (1, 4), (2, 5), (3, 7), (4, 7), (5, 7), (6, 7)):
        link(pts[s], pts[d])
    lw = text_width("WAITS ON", fs, mono=True) + 14.0
    g.rect((a + b) / 2.0 - lw / 2, rows[0] - 10, lw, 20, WHITE, None, rx=0)
    mono((a + b) / 2.0, rows[0], "WAITS ON", N4)
    for k, pt in pts.items():
        node(pt, f"Rank {k}", sink=(k == 7))
    kw = text_width("KEPT", fs, mono=True) + 16.0
    for x in (a - r, b + r):
        g.line(x, lab_y - 6, x, lab_y, N3, 1.1, cap="butt")
    g.line(a - r, lab_y, (a + b) / 2.0 - kw / 2, lab_y, N3, 1.1, cap="butt")
    g.line((a + b) / 2.0 + kw / 2, lab_y, b + r, lab_y, N3, 1.1, cap="butt")
    mono((a + b) / 2.0, lab_y, "KEPT", N4)
    mono(c, lab_y, "EVICTED", R5)

    save(g, "fig05_hang_chain")


# ==========================================================================
# fig06: spare virtual slots over demand-paged physical memory (CUDA VMM)
# ==========================================================================
def fig06_vmm_lifecycle():
    lx, right, pgap = 24.0, 776.0, 24.0
    labels = ("VIRTUAL ADDRESSES", "GPU HBM")
    px0 = lx + max(text_width(s, FS, mono=True) + 0.4 * len(s) for s in labels) + 16.0
    pw = (right - px0 - pgap) / 2.0
    pad, cgap = 12.0, 8.0
    cw = (pw - 2 * pad - 3 * cgap) / 4.0
    fy, va_y, va_h = 16.0, 58.0, 32.0
    ph_y, ph_h, kv_y, kv_h = 124.0, 34.0, 192.0, 32.0
    fh = kv_y + kv_h + 16.0 - fy
    g = Svg(W, fy + fh + 16.0)
    sc_w, sc_in = 12.0, 10.0

    mono_tracked(g, lx, va_y + va_h / 2, labels[0])
    mono_tracked(g, lx, (ph_y + kv_y + kv_h) / 2, labels[1])

    def down(x, y0, y1, col, dash=None):
        g.arrow(x, y0 + 3, x, y1 - 4, col, 1.2, dash=dash)

    for idx, title in enumerate(("HEALTHY", "FAILOVER")):
        px = px0 + idx * (pw + pgap)
        fail = idx == 1
        xs = [px + pad + j * (cw + cgap) for j in range(4)]
        cs = [x + cw / 2 for x in xs]
        g.rect(px, fy, pw, fh, WHITE, BORDER, sw=1.1, rx=10)
        mono_tracked(g, xs[0], fy + 20, title, N4)

        for j in range(2):
            g.rect(xs[j], va_y, cw, va_h, WHITE, N3, sw=1.2, rx=va_h / 2)
            centred(g, xs[j], va_y, cw, va_h, f"E{j}", FS, 500, INK2)
            g.rect(xs[j], ph_y, cw, ph_h, WHITE, N3, sw=1.2, rx=0)
            centred(g, xs[j], ph_y, cw, ph_h, f"E{j}", FS, 500, INK2)
            down(cs[j], va_y + va_h, ph_y, N3)
        spares = (2,) if fail else (2, 3)
        sc = cs[2] if fail else xs[3] - cgap / 2
        for j in spares:
            g.rect(xs[j], va_y, cw, va_h, WHITE, N3, sw=1.2, rx=va_h / 2, dash=DASH_FINE)
            centred(g, xs[j], va_y, cw, va_h, "Spare", FS, 500, N4)
        if fail:
            down(sc, va_y + va_h, ph_y, N3, DASH_FINE)
        else:
            for x0, x1 in ((xs[2] + cw - sc_in, sc - 3), (xs[3] + sc_in, sc + 3)):
                g.arrow(x0, va_y + va_h + 3, x1, ph_y - 4, N3, 1.2, dash=DASH_FINE)
        g.rect(sc - sc_w / 2, ph_y, sc_w, ph_h, WHITE, N3, sw=1.2, rx=0)
        g.text(sc, baseline((ph_y + ph_h + kv_y) / 2, FS), "Scratch", FS, 500, N4, "middle")

        kv_end = xs[2 if fail else 3] + cw
        g.rect(xs[0], kv_y, kv_end - xs[0], kv_h, WHITE, N3, sw=1.2, rx=0)
        centred(g, xs[0], kv_y, kv_end - xs[0], kv_h, "KV cache", FS, 500, INK2)
        if fail:
            g.rect(xs[3], va_y, cw, va_h, G1, G4, sw=1.4, rx=va_h / 2)
            centred(g, xs[3], va_y, cw, va_h, "E4", FS, 600, G5)
            down(cs[3], va_y + va_h, kv_y, G4)
            g.rect(xs[3], kv_y, cw, kv_h, G1, G4, sw=1.4, rx=0)
            centred(g, xs[3], kv_y, cw, kv_h, "E4", FS, 600, G5)

    save(g, "fig06_vmm_lifecycle")


# ==========================================================================
# fig07: ring host-RAM backup across four nodes, and the restore after Node 1 fails
# ==========================================================================
def fig07_ring_backup():
    m, gap = 28.0, 32.0
    nw = (W - 2 * m - 3 * gap) / 4.0
    nh, er, step, cell_w, cell_h = 236.0, 19.0, 46.0, 46.0, 30.0
    xs = [m + i * (nw + gap) for i in range(4)]
    cxs = [x + nw / 2.0 for x in xs]
    fs = 13.5
    own = [[f"E{3 * i + k}" for k in range(3)] for i in range(4)]
    ram = [own[(i + 1) % 4] for i in range(4)]

    def mono(x, y, s, col=INK, anchor="start"):
        g.text(x, baseline(y, fs), s, fs, 500, col, anchor, mono=True)

    def masked(x, y, s, col):
        lw = text_width(s, fs, mono=True) + 14.0
        g.rect(x - lw / 2, y - 10, lw, 20, WHITE, None, rx=0)
        mono(x, y, s, col, "middle")

    def geo(ty):
        return ty + 80.0, ty + 128.0, ty + nh - 16.0 - cell_h

    def node(i, ty, lost=False, restored=None, source=False):
        x, cx = xs[i], cxs[i]
        row_a, row_b, sy = geo(ty)
        g.rect(x, ty, nw, nh, WHITE, R4 if lost else BORDER, sw=1.25 if lost else 1.1, rx=8,
               dash=DASH if lost else None)
        mono(x + 14, ty + 20, f"NODE {i}", R5 if lost else INK)
        mono(cx + 1.5 * cell_w, row_a - er - 12, "GPU HBM", N3 if lost else MUTED, "end")
        cols = [cx - step, cx, cx + step]
        for k, name in enumerate(own[i]):
            g.circle(cols[k], row_a, er, WHITE, N3 if lost else N4, sw=1.1,
                     dash=DASH if lost else None)
            centred(g, cols[k] - er, row_a - er, 2 * er, 2 * er, name, fs, 500, MUTED if lost else INK2)
        if restored:
            g.circle(cols[0], row_b, er, G1, G4, sw=1.6)
            centred(g, cols[0] - er, row_b - er, 2 * er, 2 * er, restored, fs, 600, G5)
        sx = cx - 1.5 * cell_w
        mono(sx + 3 * cell_w, sy - 12, "HOST RAM", N3 if lost else MUTED, "end")
        for k, name in enumerate(ram[i]):
            st, col, da = (N3, MUTED, DASH_FINE) if lost else (N4, INK2, None)
            g.rect(sx + k * cell_w, sy, cell_w, cell_h, WHITE, st, sw=1.1, rx=0, dash=da)
            centred(g, sx + k * cell_w, sy, cell_w, cell_h, name, fs, 500, col)

    def failover(ty, inner_y, outer_y):
        node(0, ty, restored="E3")
        node(1, ty, lost=True)
        node(2, ty, restored="E5")
        node(3, ty, restored="E4")
        _, row_b, sy = geo(ty)
        c2c_x = cxs[0] - step
        g.arrow(c2c_x, sy - 3, c2c_x, row_b + er + 4, G4, 1.5)
        mono(c2c_x + 8, row_b + er + 12, "C2C", G5)
        for src, dst, y in ((cxs[0] + step, 2, inner_y), (cxs[0], 3, outer_y)):
            gx = xs[dst] - gap / 2.0
            g.ortho_arrow([(src, sy + cell_h), (src, y), (gx, y), (gx, row_b),
                           (cxs[dst] - step - er - 4, row_b)], G4, 1.5, r=6)
        masked(cxs[1], outer_y, "NVLINK", G5)

    top = 8.0
    inner_y, outer_y = top + nh + 14.0, top + nh + 34.0
    g = Svg(W, outer_y + 18.0)
    failover(top, inner_y, outer_y)
    save(g, "fig07_ring_backup")


# ==========================================================================
# fig08: Rank 2's late write at its old offset lands on Rank 1's rows in the next step
# ==========================================================================
def fig08_fencing_buffer():
    old_m, new_m, failed, ranks = 3, 4, 2, 4
    lx, right, sh, top, drop = 28.0, 772.0, 34.0, 16.0, 56.0
    x0 = lx + max(measured_width(s, FS, mono=True) + 0.4 * len(s) for s in ("LAST STEP", "NEXT STEP")) + 24.0
    u = (right - x0) / (new_m * ranks)
    head = top + 8
    y1 = head + 22
    y2 = y1 + sh + drop
    g = Svg(W, y2 + sh + top)
    mono_tracked(g, x0, head, "RANK 0'S RECEIVE BUFFER", INK2)

    # Sender s writes token t at row s * step_max + t; Rank 2's late write keeps the old max 3.
    hit = (failed * old_m, (failed + 1) * old_m)
    victim = (hit[0] // new_m * new_m, hit[0] // new_m * new_m + new_m)
    assert victim[0] < hit[0] and hit[1] > victim[1], (hit, victim)

    def x(row):
        return x0 + row * u

    def strip(y, m, evicted_strong):
        for r in range(ranks):
            a, b = x(r * m), x((r + 1) * m)
            if r != failed:
                g.rect(a, y, b - a, sh, WHITE, N3, sw=1.1, rx=0)
                if not (y == y2 and r == victim[0] // new_m):
                    centred(g, a, y, b - a, sh, f"Rank {r}", FS, 500, INK2)
            elif evicted_strong:
                g.rect(a, y, b - a, sh, WHITE, INK, sw=1.5, rx=0, dash=DASH)
                centred(g, a, y, b - a, sh, "Rank 2", FS, 600, INK)
            else:
                g.rect(a, y, b - a, sh, WHITE, N3, sw=1.1, rx=0, dash=DASH)

    mono_tracked(g, lx, y1 + sh / 2, "LAST STEP", INK2)
    mono_tracked(g, lx, y2 + sh / 2, "NEXT STEP", INK2)
    strip(y1, old_m, True)
    strip(y2, new_m, False)

    g.rect(x(hit[0]), y2, x(victim[1]) - x(hit[0]), sh, R2, None, rx=0)
    g.rect(x(victim[1]), y2, x(victim[1] + new_m) - x(victim[1]), sh, "none", N3, sw=1.1, rx=0, dash=DASH)
    g.rect(x(victim[0]), y2, x(victim[1]) - x(victim[0]), sh, "none", INK2, sw=1.4, rx=0)
    centred(g, x(victim[0]), y2, x(victim[1]) - x(victim[0]), sh, "Rank 1", FS, 500, INK2)
    centred(g, x(victim[1]), y2, x(victim[1] + new_m) - x(victim[1]), sh, "Rank 2", FS, 400, N3)

    for r in hit:
        g.line(x(r), y1 + sh + 3, x(r), y2 - 3, N3, 1.0, dash=DASH_FINE)
    mid = x((hit[0] + hit[1]) / 2)
    g.arrow(mid, y1 + sh + 4, mid, y2 - 4, INK, 1.5)
    save(g, "fig08_fencing_buffer")


# ==========================================================================
# fig09: the restarted rank replays its startup collectives from the record while survivors decode
# ==========================================================================
_FONTS = {}


def measured_width(s, size, weight=400, mono=False):
    name = "JetBrainsMono-Medium.ttf" if mono else {400: "Inter-Regular.ttf", 500: "Inter-Medium.ttf",
                                                    600: "Inter-SemiBold.ttf"}[weight]
    if name not in _FONTS:
        f = TTFont(str(FONT_DIR / name))
        _FONTS[name] = (f.getBestCmap(), f["hmtx"].metrics, f["head"].unitsPerEm)
    cmap, hmtx, upem = _FONTS[name]
    return sum(hmtx[cmap[ord(ch)]][0] for ch in s) * size / upem


def fig09_offpath_replay():
    stages = ("Relaunch", "Verify hash", "Load weights", "KV cache", "Capture graphs", "Rejoin")
    replayed = ("Load weights", "Capture graphs")
    g = Svg(W, 240)
    left, right = 28.0, 772.0
    t0, pad, gap = 128.0, 8.0, 4.0
    step_pitch, step_gap = 36.0, 6.0
    lane_h = 30.0
    rr_y, sv_y = 52.0, 136.0
    rr_c, sv_c = rr_y + lane_h / 2, sv_y + lane_h / 2

    g.text(left, baseline(rr_c, FS), "REPLACEMENT", FS, fill=MUTED, mono=True)
    g.text(left, baseline(sv_c, FS), "SURVIVORS", FS, fill=MUTED, mono=True)
    assert left + measured_width("REPLACEMENT", FS, mono=True) < t0 - 8

    spans, x = {}, t0
    for name in stages:
        w = measured_width(name, FS, 500) + 2 * pad
        g.rect(x, rr_y, w, lane_h, WHITE, INK2, sw=1.15, rx=6)
        g.text(x + w / 2, baseline(rr_c, FS), name, FS, 500, INK, "middle")
        spans[name] = (x, x + w)
        x += w + gap
    rejoin_start, rejoin_end = spans["Rejoin"]

    n_steps = round((rejoin_start - t0 + step_gap) / step_pitch)
    pitch = (rejoin_start - t0 + step_gap) / n_steps
    cw = pitch - step_gap
    for i in range(n_steps):
        g.rect(t0 + i * pitch, sv_y, cw, lane_h, N1, N3, sw=1.0, rx=3)
    boundary = rejoin_end + gap
    green = 0
    cx = boundary
    while cx + cw <= right + 0.01:
        g.rect(cx, sv_y, cw, lane_h, N1, N3, sw=1.0, rx=3)
        g.rect(cx, rr_y, cw, lane_h, G1, G4, sw=1.0, rx=3)
        green += 1
        cx += pitch
    assert green >= 2, green

    note_y = baseline(sv_y + lane_h + 20, FS)
    g.text(t0, note_y, "DECODE STEPS", FS, fill=MUTED, mono=True)
    g.line(rejoin_start, sv_y + lane_h + 3, rejoin_start, sv_y + lane_h + 11, INK2, 1.15, cap="butt")
    g.text(rejoin_start, note_y, "STEP BOUNDARY", FS, fill=MUTED, anchor="middle", mono=True)
    assert t0 + measured_width("DECODE STEPS", FS, mono=True) + 16 < (
        rejoin_start - measured_width("STEP BOUNDARY", FS, mono=True) / 2)

    b0, b1 = spans[replayed[0]][0], spans[replayed[1]][1]
    by, tick = 34.0, 10.0
    bm = (b0 + b1) / 2
    replay_label = "REPLAYING FROM LOG"
    lab_w = measured_width(replay_label, FS, mono=True)
    g.line(b0, by + tick, b0, by, INK2, 1.15, cap="butt")
    g.line(b0, by, bm - lab_w / 2 - 8, by, INK2, 1.15, cap="butt")
    g.line(bm + lab_w / 2 + 8, by, b1, by, INK2, 1.15, cap="butt")
    g.line(b1, by, b1, by + tick, INK2, 1.15, cap="butt")
    g.text(bm, baseline(by, FS), replay_label, FS, fill=INK2, anchor="middle", mono=True)

    quiet = "NO COLLECTIVES WITH SURVIVORS"
    q0, q1 = t0, b1
    qy = (rr_y + lane_h + sv_y) / 2 - 4
    qm = (q0 + q1) / 2
    q_w = measured_width(quiet, FS, mono=True)
    assert q_w + 16 < q1 - q0 and qy + 20 < sv_y
    g.line(q0, qy - 5, q0, qy, MUTED, 1.15, cap="butt")
    g.line(q0, qy, qm - q_w / 2 - 8, qy, MUTED, 1.15, cap="butt")
    g.line(qm + q_w / 2 + 8, qy, q1, qy, MUTED, 1.15, cap="butt")
    g.line(q1, qy, q1, qy - 5, MUTED, 1.15, cap="butt")
    g.text(qm, baseline(qy, FS), quiet, FS, fill=MUTED, anchor="middle", mono=True)

    ax_y = 210.0
    g.arrow(t0, ax_y, right, ax_y, N3, 1.1)
    g.text(right, baseline(ax_y + 14, FS), "TIME", FS, fill=MUTED, anchor="end", mono=True)

    save(g, "fig09_offpath_replay")


FIGURES = (fig01_architecture, fig03a_host_exchange_mech, fig08_fencing_buffer, fig03b_gpu_tables,
           fig04_recovery_protocol, fig05_hang_chain, fig06_vmm_lifecycle,
           fig07_ring_backup, fig09_offpath_replay)


def verify():
    banned = {"\u2014": "em dash", "\u2013": "en dash"}
    for fig in FIGURES:
        name = fig.__name__
        s = (OUT_DIR / f"{name}.svg").read_text()
        for ch, what in banned.items():
            assert ch not in s, f"{name}: found {what}"
        text = " ".join(re.findall(r">([^<]+)</text>", s))
        for tok in ("NVLinkOneSided", "CUDAVirtualMemory",
                    "StoreDwdp", "FMP", "propose", "commit"):
            assert tok.lower() not in text.lower(), f"{name}: leaked {tok}"
    print(f"verified {len(FIGURES)} figures")


if __name__ == "__main__":
    for fig in FIGURES:
        fig()
    verify()
