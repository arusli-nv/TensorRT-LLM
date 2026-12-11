# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Production & Design-Overview diagrams built directly on design/svg_diagrams.py grammar.

Unified visual vocabulary matching wideep-ft-trtllmfinal.pptx (s06, s11, s12, s14, s42, s43, s44):
  - Standard W = 800 canvas so typography, stroke weights, and proportions stay identical across slides
  - Open columns + whisper hairlines (RULE) for groups/nodes/pools -- NO unnecessary rounded-rect cages
  - Experts = circles (E0, E1, ...) or 4x4 slot matrices (s44); KV = labeled KV cells/strips
  - NVLink / All-to-all = clean track lines or crisscross mesh arrows -- NO chunky wide rectangles
  - Protocol timelines = s12/s14 staggered white bars + dashed waits + vertical BARRIER 1/2 lines
  - Green = active/served/restored, Red = fault/aborted only, Zinc grays = neutral structure
"""
import math
from pathlib import Path
import sys
import types

try:
    import fontTools.ttLib  # noqa: F401
except ModuleNotFoundError:
    _ft = types.ModuleType("fontTools")
    _tl = types.ModuleType("fontTools.ttLib")
    _tl.TTFont = object
    sys.modules["fontTools"] = _ft
    sys.modules["fontTools.ttLib"] = _tl

DESIGN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DESIGN_DIR))

from svg_diagrams import (
    DASH, DASH_FINE, G1, G2, G4, G5, INK, INK2, MUTED, N1, N2, N3, N4, N5,
    R1, R2, R4, R5, RULE, WHITE, Svg, baseline, centred,
)


def mono_caps(g, x, y, s, col=MUTED, size=12.5, anchor="start"):
    g.text(x, baseline(y, size), s, size, 500, col, anchor, mono=True, tracking=0.55)


def bus_bar(g, x0, x1, y_center, label, col=INK2, fl=N1, st=N3, h=22.0):
    """Crisp slim horizontal fabric/communicator bar (distinct from thin point-to-point lines & TIME axis)."""
    g.rect(x0, y_center - h / 2, x1 - x0, h, fl, st, sw=1.3, rx=2)
    if label:
        mono_caps(g, (x0 + x1) / 2, y_center, label, col, 11.0, "middle")


def rail_tap(g, x, y_from, y_to, col=N3, sw=1.4):
    """Clean vertical connection terminating squarely on a fabric bar edge with a subtle junction dot."""
    g.line(x, y_from, x, y_to, col, sw)
    g.circle(x, y_to, 2.6, col, col, 0)


# ==============================================================================
# 0. Design overview: one failure on a time axis, 3 intuitive chapters
# ==============================================================================
def p_design_overview(focus=None) -> str:
    W, H = 960.0, 386.0
    g = Svg(W, H)

    x0, right = 148.0, 944.0
    ys, yf, bh = 52.0, 110.0, 40.0
    mono_caps(g, 14.0, ys + bh / 2, "SURVIVORS", INK, 12.5)
    mono_caps(g, 14.0, yf + bh / 2, "FAILED RANK", INK, 12.5)

    DIM_BG, DIM_ST, DIM_TX = "#F5F6F8", "#D2D6DE", "#A0A6B2"

    # Smooth gradual linear gradients for fade-in (left), fade-out (right), and subtle middle compression fade
    g.add("<defs>" + "".join([
        f'<linearGradient id="fg_l_g" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="{WHITE}" stop-opacity="0"/><stop offset="58%" stop-color="{G1}" stop-opacity="1"/><stop offset="100%" stop-color="{G1}" stop-opacity="1"/></linearGradient>',
        f'<linearGradient id="fg_r_g" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="{G1}" stop-opacity="1"/><stop offset="42%" stop-color="{G1}" stop-opacity="1"/><stop offset="100%" stop-color="{WHITE}" stop-opacity="0"/></linearGradient>',
        f'<linearGradient id="fg_l_d" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="{WHITE}" stop-opacity="0"/><stop offset="58%" stop-color="{DIM_BG}" stop-opacity="1"/><stop offset="100%" stop-color="{DIM_BG}" stop-opacity="1"/></linearGradient>',
        f'<linearGradient id="fg_r_d" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="{DIM_BG}" stop-opacity="1"/><stop offset="42%" stop-color="{DIM_BG}" stop-opacity="1"/><stop offset="100%" stop-color="{WHITE}" stop-opacity="0"/></linearGradient>',
        f'<linearGradient id="mid_soft_g" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{G1}" stop-opacity="1"/>'
        f'<stop offset="35%" stop-color="{G1}" stop-opacity="1"/>'
        f'<stop offset="50%" stop-color="{WHITE}" stop-opacity="0.72"/>'
        f'<stop offset="65%" stop-color="{G1}" stop-opacity="1"/>'
        f'<stop offset="100%" stop-color="{G1}" stop-opacity="1"/>'
        f'</linearGradient>',
        f'<linearGradient id="mid_soft_d" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{DIM_BG}" stop-opacity="1"/>'
        f'<stop offset="35%" stop-color="{DIM_BG}" stop-opacity="1"/>'
        f'<stop offset="50%" stop-color="{WHITE}" stop-opacity="0.72"/>'
        f'<stop offset="65%" stop-color="{DIM_BG}" stop-opacity="1"/>'
        f'<stop offset="100%" stop-color="{DIM_BG}" stop-opacity="1"/>'
        f'</linearGradient>',
    ]) + "</defs>")

    def fade_bar(x, y, w, label, side, active=True):
        """Serve bar fading cleanly in from the left or out to the right with dotted border continuation."""
        sfx = "g" if active else "d"
        tc = G5 if active else DIM_TX
        st = G4 if active else DIM_ST
        r = 4.0
        dot_w = 24.0
        if side == "left":
            g.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{bh:.1f}" fill="url(#fg_l_{sfx})" rx="4"/>')
            # Solid top/right/bottom from x+dot_w to right edge
            g.add(f'<path d="M {x+dot_w:.1f} {y:.1f} L {x+w-r:.1f} {y:.1f} Q {x+w:.1f} {y:.1f} {x+w:.1f} {y+r:.1f} '
                  f'L {x+w:.1f} {y+bh-r:.1f} Q {x+w:.1f} {y+bh:.1f} {x+w-r:.1f} {y+bh:.1f} L {x+dot_w:.1f} {y+bh:.1f}" '
                  f'fill="none" stroke="{st}" stroke-width="1.4"/>')
            # Dotted continuation along top & bottom left borders (...---)
            g.line(x + 2.0, y, x + dot_w - 2.0, y, st, 1.4, dash="1.5 4.5")
            g.line(x + 2.0, y + bh, x + dot_w - 2.0, y + bh, st, 1.4, dash="1.5 4.5")
            centred(g, x + 12.0, y, w - 14.0, bh, label, 13.5, 600 if active else 400, tc)
        else:
            g.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{bh:.1f}" fill="url(#fg_r_{sfx})" rx="4"/>')
            # Solid left/top/bottom up to x+w-dot_w
            g.add(f'<path d="M {x+w-dot_w:.1f} {y:.1f} L {x+r:.1f} {y:.1f} Q {x:.1f} {y:.1f} {x:.1f} {y+r:.1f} '
                  f'L {x:.1f} {y+bh-r:.1f} Q {x:.1f} {y+bh:.1f} {x+r:.1f} {y+bh:.1f} L {x+w-dot_w:.1f} {y+bh:.1f}" '
                  f'fill="none" stroke="{st}" stroke-width="1.4"/>')
            # Dotted continuation along top & bottom right borders (---...)
            g.line(x + w - dot_w + 2.0, y, x + w - 2.0, y, st, 1.4, dash="1.5 4.5")
            g.line(x + w - dot_w + 2.0, y + bh, x + w - 2.0, y + bh, st, 1.4, dash="1.5 4.5")
            centred(g, x + 2.0, y, w - 14.0, bh, label, 13.5, 600 if active else 400, tc)

    def bar(x, y, w, label, kind, active=True):
        if not active:
            g.rect(x, y, w, bh, DIM_BG, DIM_ST, sw=1.1, rx=4, dash=DASH if kind == "restart" else None)
            centred(g, x, y, w, bh, label, 14.0, 400, DIM_TX)
            return
        if kind == "serve":
            g.rect(x, y, w, bh, G1, G4, sw=1.4, rx=4)
            centred(g, x, y, w, bh, label, 14.0, 600, G5)
        elif kind == "restart":
            g.rect(x, y, w, bh, WHITE, G4 if focus == 2 else N3, sw=1.5 if focus == 2 else 1.3, rx=4, dash=DASH)
            centred(g, x, y, w, bh, label, 14.0, 600 if focus == 2 else 500, G5 if focus == 2 else INK2)
        else:
            g.rect(x, y, w, bh, G1 if focus is not None else WHITE, G4 if focus is not None else INK2,
                   sw=1.5 if focus is not None else 1.3, rx=4)
            centred(g, x, y, w, bh, label, 14.0, 600 if focus is not None else 500, G5 if focus is not None else INK)

    # Proportional step widths: Detect (ms) & Pause (~0.2s) compact, Repair (~1.6s) wider,
    # Serve N-K & Solo restart span minutes (dotted ---...--- borders in the middle), Rejoin (~0.6s) medium.
    stage_spans = [
        (248, 398, "PHASE 0", 0),
        (404, 770, "PHASE 1", 1),
        (776, 944, "PHASE 2", 2),
    ]
    for sx1, sx2, slbl, ch in stage_spans:
        act = (focus is None) or (focus == ch)
        sc = G4 if (focus == ch) else (N3 if act else DIM_ST)
        tc = G5 if (focus == ch) else (MUTED if act else DIM_TX)
        g.line(sx1 + 2, 36.0, sx2 - 2, 36.0, sc, 1.5 if focus == ch else 1.0)
        g.line(sx1 + 2, 36.0, sx1 + 2, 42.0, sc, 1.5 if focus == ch else 1.0)
        g.line(sx2 - 2, 36.0, sx2 - 2, 42.0, sc, 1.5 if focus == ch else 1.0)
        mono_caps(g, (sx1 + sx2) / 2, 24.0, slbl, tc, 10.5, "middle")

    # Left fade-in Serve N / Serve
    fade_bar(148, ys, 94, "Serve N", "left", active=(focus is None))
    fade_bar(148, yf, 94, "Serve", "left", active=(focus is None))

    # Proportional Phase 0 / 1 / 2 bars
    mid_bars = [
        (248, 72, "Detect", "step", 0),
        (326, 72, "Pause", "step", 0),
        (404, 122, "Repair", "step", 1),
        (776, 84, "Rejoin", "step", 2),
    ]
    for x, w, label, kind, ch in mid_bars:
        bar(x, ys, w, label, kind, active=(focus is None) or (ch == focus))

    # Serve N-K: continuous bar with gentle middle fade + dotted (---...---) top & bottom borders!
    snk_act = (focus is None) or (focus == 1)
    snk_x, snk_w = 532.0, 238.0
    snk_st = G4 if snk_act else DIM_ST
    snk_tc = G5 if snk_act else DIM_TX
    r = 4.0
    d_l, d_r = 626.0, 676.0  # dotted border section in the middle
    g.add(f'<rect x="{snk_x:.1f}" y="{ys:.1f}" width="{snk_w:.1f}" height="{bh:.1f}" fill="url(#mid_soft_{"g" if snk_act else "d"})" rx="4"/>')
    # Solid left bracket + solid right bracket, connected by dotted top/bottom borders (---...---)
    g.add(f'<path d="M {d_l:.1f} {ys:.1f} L {snk_x+r:.1f} {ys:.1f} Q {snk_x:.1f} {ys:.1f} {snk_x:.1f} {ys+r:.1f} '
          f'L {snk_x:.1f} {ys+bh-r:.1f} Q {snk_x:.1f} {ys+bh:.1f} {snk_x+r:.1f} {ys+bh:.1f} L {d_l:.1f} {ys+bh:.1f}" '
          f'fill="none" stroke="{snk_st}" stroke-width="{1.4 if snk_act else 1.1}"/>')
    g.add(f'<path d="M {d_r:.1f} {ys:.1f} L {snk_x+snk_w-r:.1f} {ys:.1f} Q {snk_x+snk_w:.1f} {ys:.1f} {snk_x+snk_w:.1f} {ys+r:.1f} '
          f'L {snk_x+snk_w:.1f} {ys+bh-r:.1f} Q {snk_x+snk_w:.1f} {ys+bh:.1f} {snk_x+snk_w-r:.1f} {ys+bh:.1f} L {d_r:.1f} {ys+bh:.1f}" '
          f'fill="none" stroke="{snk_st}" stroke-width="{1.4 if snk_act else 1.1}"/>')
    g.line(d_l + 3.0, ys, d_r - 3.0, ys, snk_st, 1.4 if snk_act else 1.1, dash="1.6 5.0")
    g.line(d_l + 3.0, ys + bh, d_r - 3.0, ys + bh, snk_st, 1.4 if snk_act else 1.1, dash="1.6 5.0")
    centred(g, snk_x, ys, snk_w, bh, "Serve N-K", 14.0, 600 if snk_act else 400, snk_tc)

    # Right fade-out Serve N
    fade_bar(866, ys, 78, "Serve N", "right", active=(focus is None) or (focus == 2))

    # Failed rank: red X + Solo restart bar with matching dotted border in the middle
    fx, fy = 254.0, yf + bh / 2
    xc = R4 if (focus is None or focus == 0) else DIM_ST
    g.line(fx - 7, fy - 7, fx + 7, fy + 7, xc, 2.4)
    g.line(fx - 7, fy + 7, fx + 7, fy - 7, xc, 2.4)
    rst_act = (focus is None) or (focus == 2)
    rst_st = G4 if focus == 2 else (N3 if rst_act else DIM_ST)
    rst_tc = G5 if focus == 2 else (INK2 if rst_act else DIM_TX)
    g.rect(326, yf, 444, bh, WHITE if rst_act else DIM_BG, None, sw=0, rx=4)
    g.add(f'<path d="M {d_l:.1f} {yf:.1f} L {326+r:.1f} {yf:.1f} Q 326 {yf:.1f} 326 {yf+r:.1f} '
          f'L 326 {yf+bh-r:.1f} Q 326 {yf+bh:.1f} {326+r:.1f} {yf+bh:.1f} L {d_l:.1f} {yf+bh:.1f}" '
          f'fill="none" stroke="{rst_st}" stroke-width="{1.5 if focus == 2 else 1.2}" stroke-dasharray="{DASH}"/>')
    g.add(f'<path d="M {d_r:.1f} {yf:.1f} L {770-r:.1f} {yf:.1f} Q 770 {yf:.1f} 770 {yf+r:.1f} '
          f'L 770 {yf+bh-r:.1f} Q 770 {yf+bh:.1f} {770-r:.1f} {yf+bh:.1f} L {d_r:.1f} {yf+bh:.1f}" '
          f'fill="none" stroke="{rst_st}" stroke-width="{1.5 if focus == 2 else 1.2}" stroke-dasharray="{DASH}"/>')
    g.line(d_l + 3.0, yf, d_r - 3.0, yf, rst_st, 1.3, dash="1.6 5.0")
    g.line(d_l + 3.0, yf + bh, d_r - 3.0, yf + bh, rst_st, 1.3, dash="1.6 5.0")
    centred(g, 326, yf, 444, bh, "Solo restart off serving path", 13.5, 600 if focus == 2 else 500, rst_tc)
    g.ortho_arrow([(770, fy), (818, fy), (818, ys + bh + 2)], G4 if rst_act else DIM_ST, 1.6)

    ay = 178.0
    g.arrow(x0, ay, right, ay, N3, 1.2)
    mono_caps(g, right, ay + 14, "TIME", MUTED, 10.5, "end")

    # 3 crisp, low-word-count phases matching the exact slide sequence 1-to-1
    chapters = [
        ("PHASE 0", "DETECT AND PAUSE", 20.0, 290.0, [
            "Authority + 1-rank MPI",
            "NVLink host collectives",
            "Crash and hang detection",
            "Host abort flag, no trap",
        ]),
        ("PHASE 1", "REPAIR AND SERVE AT N-K", 336.0, 294.0, [
            "Two-barrier failover",
            "Frozen CUDA graphs + backends",
            "Spare slots + host-RAM ring",
            "Late-write cutoff + requests",
        ]),
        ("PHASE 2", "RESTART AND REJOIN TO N", 656.0, 286.0, [
            "Solo restart off serving path",
            "Step-boundary rejoin",
            "Queue handoff + free spare slots",
            "Cascading failures",
        ]),
    ]
    for idx, (num, name, x, cw, items) in enumerate(chapters):
        is_act = (focus is None) or (focus == idx)
        if x > 24.0:
            g.line(x - 14.0, ay + 36, x - 14.0, H - 14.0, RULE, 1.0)
        if focus == idx:
            g.line(x, ay + 34, x + cw - 12.0, ay + 34, G4, 2.4)
        hdr_c = G5 if is_act else DIM_TX
        txt_c = INK if focus == idx else (INK2 if is_act else DIM_TX)
        mono_caps(g, x + 4.0, ay + 54, f"{num}  {name}", hdr_c, 12.0)
        for i, it in enumerate(items):
            g.text(x + 4.0, baseline(ay + 86 + i * 27, 14.5), it, 14.5, 500 if focus == idx else 400, txt_c)

    return g.render()


# ==============================================================================
# 1. Control plane & host-side communication (W=800, Authority inside Node 0 CPU,
#    TCP to BOTH Supervisors AND all 8 Ranks, dual clean NVLink planes)
# ==============================================================================
def p_control_plane() -> str:
    W, H = 800.0, 382.0
    g = Svg(W, H)

    # Two symmetric node frames: Node 0 (left) and Node 1 (right)
    n0_x, n1_x, nw = 20.0, 412.0, 368.0
    ntop, nbot = 28.0, 260.0
    pad = 14.0
    iw = nw - 2 * pad  # 340.0

    for nx, label in ((n0_x, "NODE 0"), (n1_x, "NODE 1")):
        g.rect(nx, ntop, nw, nbot - ntop, WHITE, RULE, sw=1.3, rx=8)
        mono_caps(g, nx + pad, ntop - 10.0, label, INK, 12.5)

    mono_caps(g, n0_x + nw - pad, ntop + 14.0, "CPU", MUTED, 10.0, "end")
    mono_caps(g, n1_x + nw - pad, ntop + 14.0, "CPU", MUTED, 10.0, "end")

    # Authority lives unmistakably on Node 0 CPU (clean 1-word label, no premature jargon)
    ax, ay, aw, ah = n0_x + pad, ntop + 16.0, 180.0, 38.0
    g.rect(ax, ay, aw, ah, WHITE, INK2, sw=1.4, rx=6)
    centred(g, ax, ay, aw, ah, "Authority", 14.0, 600, INK)

    # Full-width Supervisor bar on EACH node directly spanning ALL 4 ranks
    sy, sh = 98.0, 32.0
    g.rect(n0_x + pad, sy, iw, sh, N1, N2, sw=1.2, rx=6)
    centred(g, n0_x + pad, sy, iw, sh, "Supervisor", 12.5, 500, INK2)

    g.rect(n1_x + pad, sy, iw, sh, N1, N2, sw=1.2, rx=6)
    centred(g, n1_x + pad, sy, iw, sh, "Supervisor", 12.5, 500, INK2)

    # 4 GPUs / ranks per GB200 node (rw=79, gap=8 -> 4*79 + 3*8 = 340 exact flush with Supervisor!)
    ry, rh = 192.0, 52.0
    rw, rgap = 79.0, 8.0
    ranks = []
    for i in range(4):
        rx = n0_x + pad + i * (rw + rgap)
        ranks.append((rx, f"Rank {i}", "frontend" if i == 0 else "1-rank MPI", G5 if i == 0 else MUTED))
    for i in range(4):
        rx = n1_x + pad + i * (rw + rgap)
        ranks.append((rx, f"Rank {i + 4}", "1-rank MPI", MUTED))

    # Draw solid Supervisor -> Rank spawn/restart lines FIRST so the dashed TCP rail sits cleanly on top
    for rx, _, _, _ in ranks:
        sx_tap = rx + rw / 2 - 12.0
        g.arrow(sx_tap, sy + sh, sx_tap, ry - 2.0, N3, 1.15)

    # Dashed TCP control rail spanning both nodes
    y_tcp = 160.0
    g.rect(20.0, y_tcp - 11.0, 760.0, 22.0, WHITE, N3, sw=1.2, rx=4, dash=DASH)
    mono_caps(g, 400.0, y_tcp, "TCP CONTROL", MUTED, 10.5, "middle")

    # Authority -> center gutter (x=400) -> TCP rail
    tcp_y_top = ay + ah / 2
    g.line(ax + aw, tcp_y_top, 400.0, tcp_y_top, N3, 1.3, dash=DASH)
    g.arrow(400.0, tcp_y_top, 400.0, y_tcp - 12.0, N3, 1.3, dash=DASH)
    # Both Supervisors tap into TCP rail (NodeView)
    for sup_cx in (n0_x + pad + iw / 2, n1_x + pad + iw / 2):
        g.line(sup_cx, sy + sh, sup_cx, y_tcp - 11.0, N3, 1.25, dash=DASH)
        g.circle(sup_cx, y_tcp - 11.0, 2.3, N3, N3, 0)

    # All 8 Ranks draw cleanly + tap UP into TCP rail (heartbeats, wait-for, barriers)
    for rx, name, sub, sc in ranks:
        tx_tap = rx + rw / 2 + 12.0
        g.line(tx_tap, ry, tx_tap, y_tcp + 11.0, N3, 1.2, dash=DASH)
        g.circle(tx_tap, y_tcp + 11.0, 2.2, N3, N3, 0)
        g.rect(rx, ry, rw, rh, WHITE, INK2, sw=1.25, rx=6)
        centred(g, rx, ry + 5, rw, 23, name, 13.0, 600, INK)
        centred(g, rx, ry + 26, rw, 21, sub, 10.5, 500 if sc == G5 else 400, sc)

    # Two clean horizontal NVLink planes below all 8 ranks (green taps drawn first, behind GPU bar!)
    y_gpu = 296.0
    y_host = 344.0
    for rx, _, _, _ in ranks:
        cx = rx + rw / 2
        hx = cx + 9.0
        g.line(hx, ry + rh, hx, y_host - 12.0, G4, 1.25)
        g.circle(hx, y_host - 12.0, 2.4, G4, G4, 0)

    bus_bar(g, 20.0, 780.0, y_gpu, "MOE ALL-TO-ALL", INK2, N1, N3, h=24.0)
    for rx, _, _, _ in ranks:
        cx = rx + rw / 2
        gx = cx - 9.0
        rail_tap(g, gx, ry + rh, y_gpu - 12.0, N3, 1.25)

    bus_bar(g, 20.0, 780.0, y_host, "HOSTEXCHANGE", G5, G1, G4, h=24.0)

    return g.render()


# ==============================================================================
# 2. HostExchange over MNNVL (W=800, clean cluster-wide segment diagram;
#    segments live in MNNVL device fabric memory, copied via GPU copy engines)
# ==============================================================================
def p_hostexchange() -> str:
    W, H = 800.0, 356.0
    g = Svg(W, H)

    # 4 Rank columns evenly spaced
    rw, gap = 132.0, 30.0
    x0 = 138.0
    x_right = x0 + 4 * rw + 3 * gap  # 756.0
    grid_cx = (x0 + x_right) / 2     # 447.0
    xs = [x0 + i * (rw + gap) for i in range(4)]
    cxs = [x + rw / 2 for x in xs]

    # Top center: Authority live membership aligned to grid center
    aw, ah = 216.0, 42.0
    ax, ay = grid_cx - aw / 2, 10.0
    g.rect(ax, ay, aw, ah, WHITE, INK2, sw=1.4, rx=6)
    g.text(ax + 24.0, baseline(ay + ah / 2, 14.0), "Authority", 14.0, 600, INK)
    g.text(ax + aw - 22.0, baseline(ay + ah / 2, 13.0), "{0, 1, 3}", 13.0, 600, G5, "end", mono=True)

    # Authority -> live ranks ONLY (no arrow into dead Rank 2)
    fy = 70.0
    ry, rh = 90.0, 38.0
    g.line(grid_cx, ay + ah, grid_cx, fy, N3, 1.3)
    g.line(cxs[0], fy, cxs[3], fy, N3, 1.3)
    for i in (0, 1, 3):
        g.arrow(cxs[i], fy, cxs[i], ry - 2.0, N3, 1.3)

    # Rank boxes (CPU host processes)
    mono_caps(g, x0 - 18.0, ry + rh / 2, "HOST CPU", MUTED, 10.5, "end")
    for i, x in enumerate(xs):
        if i == 2:
            g.rect(x, ry, rw, rh, R1, R4, sw=1.4, rx=6, dash=DASH)
            centred(g, x, ry, rw - 16, rh, "Rank 2", 13.5, 600, R5)
            xx, xy = x + rw - 24.0, ry + rh / 2
            g.line(xx - 5.5, xy - 5.5, xx + 5.5, xy + 5.5, R4, 2.0)
            g.line(xx - 5.5, xy + 5.5, xx + 5.5, xy - 5.5, R4, 2.0)
        else:
            g.rect(x, ry, rw, rh, WHITE, INK2, sw=1.35, rx=6)
            centred(g, x, ry, rw, rh, f"Rank {i}", 13.5, 600, INK)

    # Local-read arrows: each live rank polls only its local GPU buffer
    sy = 170.0
    row_h = 26.0
    mono_caps(g, x0 - 18.0, (ry + rh + sy) / 2, "LOCAL READ", MUTED, 10.5, "end")
    for i in (0, 1, 3):
        g.arrow(cxs[i], sy - 2.0, cxs[i], ry + rh + 2.0, INK2, 1.45)

    # Left margin: memory type + sender-row labels (labeled once!)
    mono_caps(g, x0 - 48.0, sy + 2 * row_h - 8.0, "HOST RAM", INK2, 10.5, "end")
    mono_caps(g, x0 - 48.0, sy + 2 * row_h + 8.0, "NVLINK", MUTED, 10.0, "end")
    for r in range(4):
        rmid = sy + r * row_h + row_h / 2
        g.text(x0 - 14.0, baseline(rmid, 12.0), f"R{r}", 12.0, 600 if r == 2 else 500, R5 if r == 2 else INK2, "end", mono=True)

    # 4-row NVLink fabric GPU HBM segments beneath each rank (clean untexted cells)
    for col, x in enumerate(xs):
        dead_col = (col == 2)
        for r in range(4):
            y = sy + r * row_h
            if dead_col:
                g.rect(x, y, rw, row_h, WHITE, N2, sw=1.0, rx=0, dash=DASH)
            elif r == 2:
                g.rect(x, y, rw, row_h, WHITE, R4, sw=1.1, rx=0, dash=DASH)
            else:
                g.rect(x, y, rw, row_h, G1, G4, sw=1.25, rx=0)

    # Bottom NVLink copy-engine write path
    seg_bot = sy + 4 * row_h  # 274.0
    wy = 328.0
    mono_caps(g, x0 - 18.0, (seg_bot + (wy - 13.0)) / 2, "REMOTE WRITE", G5, 10.5, "end")
    bus_bar(g, x0, x_right, wy, "NVLINK COPY ENGINE", G5, G1, G4, h=26.0)
    for i in (0, 1, 3):
        g.arrow(cxs[i], wy - 13.0, cxs[i], seg_bot + 2.0, G4, 1.45)

    return g.render()


# ==============================================================================
# 3. Protocol Timelines (Failover, Rejoin, Failure during Failover) -- EXACT s12/s14 DNA!
# Staggered organic white bars + dashed wait lines + vertical BARRIER 1 & 2 + minimal words
# ==============================================================================
def _timeline_scaffold(g, title_left, rank_colors=None, ty=320.0):
    x0, right = 112.0, 782.0
    y_auth = 76.0
    ys = [124.0, 170.0, 216.0, 262.0]  # Rank 0, 1, 2, 3
    bh = 30.0

    mono_caps(g, 16.0, 42.0, title_left, INK, 12.5)
    mono_caps(g, 16.0, y_auth, "AUTHORITY", INK, 12.0)
    g.line(x0, y_auth, right, y_auth, N3, 1.3)

    for i, y in enumerate(ys):
        col = (rank_colors or {}).get(i, INK)
        mono_caps(g, 16.0, y, f"RANK {i}", col, 12.0)
        g.line(x0, y, right, y, RULE, 1.1)

    g.arrow(x0, ty, right, ty, N3, 1.2)
    mono_caps(g, right, ty + 15.0, "TIME", MUTED, 10.5, "end")
    return x0, right, y_auth, ys, bh


def _bar_serve(g, x, y, w, bh, label=""):
    g.rect(x, y - bh / 2, w, bh, G1, G4, sw=1.4, rx=5)
    if label:
        centred(g, x, y - bh / 2, w, bh, label, 12.0, 500, G5)


def _bar_work(g, x, y, w, bh, label="", dash=None, st=INK2, tc=INK, fs=11.5):
    g.rect(x, y - bh / 2, w, bh, WHITE, st, sw=1.3, rx=5, dash=dash)
    if label:
        centred(g, x, y - bh / 2, w, bh, label, fs, 500, tc)


def _digest_pill(g, cx, y, code="7C1E"):
    w, h = 48.0, 24.0
    g.rect(cx - w / 2, y - h / 2, w, h, WHITE, INK2, sw=1.3, rx=4)
    centred(g, cx - w / 2, y - h / 2, w, h, code, 11.5, 500, INK, mono=True)


def _barrier(g, x, y_auth, y_bot, label):
    mono_caps(g, x, 16.0, label, INK, 11.5, "middle")
    g.line(x, y_auth, x, y_bot, N3, 1.5)
    g.circle(x, y_auth, 5.0, WHITE, N3, 1.6)


def p_failover_sym() -> str:
    W, H = 800.0, 346.0
    g = Svg(W, H)
    x0, right, y_auth, ys, bh = _timeline_scaffold(g, "FAILOVER", rank_colors={2: MUTED})

    b1, b2 = 306.0, 696.0
    trig_x = 204.0
    dig_x = 338.0

    mono_caps(g, 150.0, 42.0, "SERVE N", MUTED, 11.5, "middle")
    mono_caps(g, 258.0, 42.0, "PAUSE", MUTED, 11.5, "middle")
    mono_caps(g, dig_x, 42.0, "DIGEST", MUTED, 11.5, "middle")
    mono_caps(g, 528.0, 42.0, "REPAIR", MUTED, 11.5, "middle")
    mono_caps(g, 744.0, 42.0, "SERVE N-1", MUTED, 11.5, "middle")

    # Initial serve (all 4 ranks)
    for i, y in enumerate(ys):
        w = 72.0 if i == 2 else 82.0
        _bar_serve(g, x0, y, w, bh, "Serve")

    # Red X on Rank 2 + vertical trigger line to Authority & surviving ranks
    y2 = ys[2]
    g.line(x0 + 78, y2 - 6, x0 + 90, y2 + 6, R4, 2.2)
    g.line(x0 + 78, y2 + 6, x0 + 90, y2 - 6, R4, 2.2)
    g.line(trig_x, y_auth, trig_x, ys[3], R4, 1.4)
    g.circle(trig_x, y_auth, 3.8, R4, R4, 0)

    # Staggered PAUSE bars + uniform 8px gaps in exact _restore() order:
    # Digest -> Shrink KV -> Remap NVLink -> Restore + mask
    pause_ws = {0: 54.0, 1: 60.0, 3: 68.0}
    copy_ws = {0: 122.0, 1: 128.0, 3: 134.0}
    for idx in (0, 1, 3):
        y = ys[idx]
        px = 222.0
        pw = pause_ws[idx]
        g.arrow(trig_x, y, px - 2, y, R4, 1.3)
        _bar_work(g, px, y, pw, bh, "Abort")
        g.line(px + pw, y, b1, y, N3, 1.2, dash=DASH_FINE)

        _digest_pill(g, dig_x, y, "7C1E")
        rx1, rw1 = 370.0, 70.0
        rx2, rw2 = rx1 + rw1 + 8.0, 96.0
        rx3, rw3 = rx2 + rw2 + 8.0, copy_ws[idx]
        _bar_work(g, rx1, y, rw1, bh, "Shrink KV", fs=11.0)
        _bar_work(g, rx2, y, rw2, bh, "Remap NVLink", fs=11.0)
        _bar_work(g, rx3, y, rw3, bh, "Restore + mask", fs=11.0)
        g.line(rx3 + rw3, y, b2, y, N3, 1.2, dash=DASH_FINE)

        _bar_serve(g, b2 + 10.0, y, right - (b2 + 10.0), bh, "Serve N-1")

    _barrier(g, b1, y_auth, ys[3] + 22, "BARRIER 1")
    _barrier(g, b2, y_auth, ys[3] + 22, "BARRIER 2")
    return g.render()


def p_rejoin_sym() -> str:
    W, H = 800.0, 368.0
    g = Svg(W, H)
    x0, right, y_auth, ys, bh = _timeline_scaffold(g, "REJOIN", rank_colors={2: G5}, ty=338.0)

    b1, b2 = 314.0, 668.0
    trig_x = 208.0
    dig_x = 346.0

    mono_caps(g, 154.0, 42.0, "SERVE N-1", MUTED, 11.5, "middle")
    mono_caps(g, 264.0, 42.0, "PAUSE", MUTED, 11.5, "middle")
    mono_caps(g, dig_x, 42.0, "DIGEST", MUTED, 11.5, "middle")
    mono_caps(g, 520.0, 42.0, "ADMIT", MUTED, 11.5, "middle")
    mono_caps(g, 730.0, 42.0, "SERVE N", MUTED, 11.5, "middle")

    # Survivors serve uninterrupted while Rank 2 runs solo restart off the serving path
    for idx in (0, 1, 3):
        _bar_serve(g, x0, ys[idx], 86.0, bh, "Serve N-1")
    _bar_work(g, x0, ys[2], 86.0, bh, "Solo restart", dash=DASH, st=G4, tc=G5, fs=11.0)

    # Green vertical trigger line from Rank 2 ready -> Authority & survivors
    g.line(trig_x, y_auth, trig_x, ys[3], G4, 1.4)
    g.circle(trig_x, y_auth, 3.8, G4, G4, 0)
    g.circle(trig_x, ys[2], 3.8, G4, G4, 0)

    pause_ws = {0: 62.0, 1: 68.0, 2: 56.0, 3: 74.0}
    map_ws = {0: 78.0, 1: 82.0, 2: 80.0, 3: 84.0}
    for idx in range(4):
        y = ys[idx]
        px = 224.0
        pw = pause_ws[idx]
        if idx != 2:
            g.arrow(trig_x, y, px - 2, y, G4, 1.3)
        _bar_work(g, px, y, pw, bh, "Ready" if idx == 2 else "End step",
                  st=G4 if idx == 2 else INK2, tc=G5 if idx == 2 else INK, fs=11.0)
        g.line(px + pw, y, b1, y, N3, 1.2, dash=DASH_FINE)

        _digest_pill(g, dig_x, y, "A93F")

        # Concrete ADMIT sub-steps in exact code order (_gather_rank_state -> _restore):
        # Send/Recv queue -> Map NVLink -> Slots + mask
        qx, qw = 378.0, 86.0
        mx, mw = qx + qw + 10.0, map_ws[idx]
        tx, tw = 568.0, 88.0
        if idx in (0, 2):
            g.rect(qx, y - bh / 2, qw, bh, G1, G4, sw=1.3, rx=5)
            centred(g, qx, y - bh / 2, qw, bh, "Send queue" if idx == 0 else "Recv queue", 11.0, 600, G5)
            g.line(qx + qw, y, mx, y, N3, 1.2, dash=DASH_FINE)
        else:
            g.line(dig_x + 22.0, y, mx, y, N3, 1.2, dash=DASH_FINE)
        _bar_work(g, mx, y, mw, bh, "Map NVLink", fs=11.0)
        g.line(mx + mw, y, tx, y, N3, 1.2, dash=DASH_FINE)
        _bar_work(g, tx, y, tw, bh, "Slots + mask", fs=11.0)
        g.line(tx + tw, y, b2, y, N3, 1.2, dash=DASH_FINE)

        # All 4 ranks cleanly resume Serve N after Barrier 2
        _bar_serve(g, b2 + 12.0, y, right - (b2 + 12.0), bh, "Serve N")

    # Free spares sits off the serving critical path in a quiet dashed background strip below
    y_bg = 300.0
    mono_caps(g, 16.0, y_bg, "BACKGROUND", MUTED, 10.5)
    _bar_work(g, b2 + 12.0, y_bg, right - (b2 + 12.0), 24.0, "Free spares", dash=DASH, st=G4, tc=G5, fs=10.8)

    _barrier(g, b1, y_auth, ys[3] + 22, "BARRIER 1")
    _barrier(g, b2, y_auth, ys[3] + 22, "BARRIER 2")
    return g.render()


def p_cascade_sym() -> str:
    W, H = 800.0, 346.0
    g = Svg(W, H)
    x0, right, y_auth, ys, bh = _timeline_scaffold(g, "CASCADING", rank_colors={2: MUTED, 3: MUTED})

    t1, t2 = 192.0, 358.0
    b1, b2 = 468.0, 686.0
    dig_x = 512.0

    mono_caps(g, 148.0, 42.0, "SERVE", MUTED, 11.5, "middle")
    mono_caps(g, 274.0, 42.0, "EPOCH 2 PREEMPTED", R5, 11.0, "middle")
    mono_caps(g, 418.0, 42.0, "PAUSE", MUTED, 11.5, "middle")
    mono_caps(g, dig_x, 42.0, "DIGEST", MUTED, 11.5, "middle")
    mono_caps(g, 616.0, 42.0, "REPAIR", MUTED, 11.5, "middle")
    mono_caps(g, 740.0, 42.0, "SERVE", MUTED, 11.5, "middle")

    # Initial serve
    for i, y in enumerate(ys):
        _bar_serve(g, x0, y, 58.0 if i == 2 else 68.0, bh, "Serve")

    # First failure: Rank 2 X
    y2 = ys[2]
    g.line(x0 + 64, y2 - 6, x0 + 76, y2 + 6, R4, 2.2)
    g.line(x0 + 64, y2 + 6, x0 + 76, y2 - 6, R4, 2.2)
    g.line(t1, y_auth, t1, ys[3], R4, 1.3)
    g.circle(t1, y_auth, 3.6, R4, R4, 0)

    # Epoch 2 interrupted mid-repair on Ranks 0, 1, 3
    for idx in (0, 1, 3):
        y = ys[idx]
        g.arrow(t1, y, 208.0, y, R4, 1.2)
        _bar_work(g, 210.0, y, 50.0, bh, "Pause", st=N3, tc=MUTED)
        _bar_work(g, 266.0, y, 64.0 if idx == 3 else 74.0, bh, "Repair", dash=DASH, st=R4, tc=R5)

    # Second failure: Rank 3 dies mid-repair -> Epoch 3 preempts Epoch 2!
    y3 = ys[3]
    g.line(338.0, y3 - 6, 350.0, y3 + 6, R4, 2.2)
    g.line(338.0, y3 + 6, 350.0, y3 - 6, R4, 2.2)
    g.line(t2, y_auth, t2, ys[3], R4, 1.4)
    g.circle(t2, y_auth, 3.8, R4, R4, 0)

    # Epoch 3 completes cleanly on Ranks 0, 1
    p3_ws = {0: 54.0, 1: 64.0}
    r3_ws = {0: 112.0, 1: 122.0}
    for idx in (0, 1):
        y = ys[idx]
        g.arrow(t2, y, 378.0, y, R4, 1.3)
        _bar_work(g, 380.0, y, p3_ws[idx], bh, "Abort")
        g.line(380.0 + p3_ws[idx], y, b1, y, N3, 1.2, dash=DASH_FINE)

        _digest_pill(g, dig_x, y, "9B4D")
        _bar_work(g, 544.0, y, r3_ws[idx], bh, "Remap + copy")
        g.line(544.0 + r3_ws[idx], y, b2, y, N3, 1.2, dash=DASH_FINE)
        _bar_serve(g, b2 + 14.0, y, right - (b2 + 14.0), bh, "Serve N-2")

    _barrier(g, b1, y_auth, ys[3] + 22, "BARRIER 1")
    _barrier(g, b2, y_auth, ys[3] + 22, "BARRIER 2")
    return g.render()


# ==============================================================================
# 4. Where lost experts go (same 48 unique experts in both panels; y-axis labels left)
# ==============================================================================
def p_placement() -> str:
    W, H = 800.0, 324.0
    g = Svg(W, H)

    cell, gap = 15.0, 3.0
    step = cell + gap            # 18 px
    node_w = 4 * cell + 3 * gap  # 69 px
    node_gap = 13.0
    panel_w = 4 * node_w + 3 * node_gap  # 315 px

    y_act = 68.0
    y_spr = y_act + 4 * step + 18.0      # 158 px (aligned identically across both panels!)

    # Left y-axis labels (graph-style!)
    g.text(56.0, baseline(y_act + 2 * step - gap / 2, 13.0), "Active", 13.0, 500, MUTED, "end")
    g.text(56.0, baseline(y_spr + step - gap / 2, 13.0), "Spare", 13.0, 500, MUTED, "end")

    def draw_panel(x0, heading, eplb_online):
        # Single clean heading centered over the panel
        g.text(x0 + panel_w / 2, baseline(24.0, 15.0), heading, 15.0, 600, INK, "middle")

        active_rows = 4 if eplb_online else 3
        for n in range(4):
            nx = x0 + n * (node_w + node_gap)
            g.text(nx + node_w / 2, baseline(52.0, 12.0), f"Node {n}", 12.0, 500, R5 if n == 1 else MUTED, "middle")

            # Active grid: BOTH panels have the exact same 3 rows of unique experts (48 total).
            # EPLB online adds a 4th active row of hot-expert Second copy slots (dots).
            for row in range(active_rows):
                for col in range(4):
                    cx = nx + col * step
                    cy = y_act + row * step
                    if n == 1:
                        g.rect(cx, cy, cell, cell, R1, R4, sw=1.1, rx=2.5)
                    else:
                        g.rect(cx, cy, cell, cell, WHITE, N3, sw=1.0, rx=2.5)
                    if eplb_online and row == 3:
                        g.circle(cx + cell / 2, cy + cell / 2, 2.2, R5 if n == 1 else INK2, R5 if n == 1 else INK2, 0)

            # Spare 2x4 grid:
            # - EPLB off: 12 unique experts lost on Node 1 -> 12 restored (4 each on Nodes 0, 2, 3)
            # - EPLB online: 4 of Node 1's 12 unique experts already have a Second copy on surviving nodes
            #   -> 8 restored evenly across surviving nodes (3 on Node 0, 3 on Node 2, 2 on Node 3)
            online_counts = {0: 3, 2: 3, 3: 2}
            for row in range(2):
                for col in range(4):
                    cx = nx + col * step
                    cy = y_spr + row * step
                    if n == 1:
                        g.rect(cx, cy, cell, cell, WHITE, R4, sw=1.0, rx=2.5, dash="2,2")
                    elif not eplb_online and n in (0, 2, 3) and row == 0:
                        g.rect(cx, cy, cell, cell, G1, G4, sw=1.2, rx=2.5)
                    elif eplb_online and row == 0 and col < online_counts.get(n, 0):
                        g.rect(cx, cy, cell, cell, G1, G4, sw=1.2, rx=2.5)
                    else:
                        g.rect(cx, cy, cell, cell, WHITE, N2, sw=0.9, rx=2.5, dash="2,2")

    x_left = 74.0
    x_right = 446.0
    draw_panel(x_left, "Node 1 lost, EPLB off", eplb_online=False)
    g.line(416.0, 14.0, 416.0, 224.0, RULE, 1.1)
    draw_panel(x_right, "Node 1 lost, EPLB online", eplb_online=True)

    # Compact, centered bottom legend
    ly = 286.0
    g.line(74.0, 252.0, W - 38.0, 252.0, RULE, 1.0)
    items = [
        ("Expert", WHITE, N3, None, False, INK2, 86.0),
        ("Second copy", WHITE, N3, None, True, INK2, 126.0),
        ("Lost", R1, R4, None, False, R5, 74.0),
        ("Restored", G1, G4, None, False, G5, 102.0),
        ("Empty spare", WHITE, N2, "2,2", False, MUTED, 114.0),
    ]
    total_w = sum(it[6] for it in items) - 18.0
    lx = (74.0 + (W - 38.0) - total_w) / 2.0
    for lab, fl, st, ds, dot, tc, step_x in items:
        g.rect(lx, ly - 8, 16, 16, fl, st, sw=1.2, rx=2.5, dash=ds)
        if dot:
            g.circle(lx + 8, ly, 2.3, INK2, INK2, 0)
        g.text(lx + 23, baseline(ly, 12.5), lab, 12.5, 500 if tc == G5 else 400, tc)
        lx += step_x

    return g.render()


# ==============================================================================
# 5. Requests across a failure (zero rounded-rect spam! Clean token-stream rows)
# ==============================================================================
def p_requests() -> str:
    W, H = 800.0, 344.0
    g = Svg(W, H)

    # Three open editorial columns (NO rounded-rectangle boxes anywhere!)
    c1, c2, c3 = 18.0, 284.0, 548.0
    mono_caps(g, c1, 20.0, "REQUEST AT FAILURE", INK, 11.5)
    mono_caps(g, c2, 20.0, "MVP", G5, 11.5)
    mono_caps(g, c3, 20.0, "PRODUCTION", INK, 11.5)
    g.line(18.0, 32.0, W - 18.0, 32.0, INK2, 1.4)

    def token_strip(x, y, parts):
        """Draw a flat segmented request/token strip (no rounded-rect spam!)."""
        cx = x
        h = 20.0
        for label, w, fl, st, tc, dash in parts:
            g.rect(cx, y, w, h, fl, st, sw=1.1, rx=0, dash=dash)
            centred(g, cx, y, w, h, label, 10.5, 500, tc, mono=True)
            cx += w

    # --- Group 1: Surviving ranks ---
    mono_caps(g, c1, 52.0, "ON SURVIVING RANKS", G5, 10.5)
    g.line(c1, 62.0, W - 18.0, 62.0, RULE, 1.0)

    y1 = 76.0
    g.text(c1, baseline(y1 + 8, 13.5), "In-flight request", 13.5, 600, INK)
    token_strip(c1, y1 + 20, [
        ("prompt", 68, N1, N3, INK2, None),
        ("streamed", 74, G1, G4, G5, None),
        ("KV ok", 52, WHITE, N3, MUTED, None),
    ])
    g.arrow(c1 + 216, y1 + 22, c2 - 14, y1 + 22, N3, 1.2)

    g.text(c2, baseline(y1 + 8, 13.5), "Recompute KV in place", 13.5, 600, G5)
    g.text(c2, baseline(y1 + 30, 11.8), "same rank, no duplicate tokens", 11.8, 400, MUTED)
    g.arrow(c2 + 218, y1 + 22, c3 - 14, y1 + 22, G4, 1.2, dash=DASH)

    g.text(c3, baseline(y1 + 8, 13.5), "1-step KV rewind", 13.5, 600, G5)
    g.text(c3, baseline(y1 + 30, 11.8), "avoids long-context recompute", 11.8, 400, MUTED)

    # --- Group 2: Failed rank (KV gone) ---
    g.line(18.0, 132.0, W - 18.0, 132.0, RULE, 1.2)
    mono_caps(g, c1, 150.0, "ON FAILED RANK", R5, 10.5)
    g.line(c1, 160.0, W - 18.0, 160.0, RULE, 1.0)

    # Row 2: Nothing streamed yet
    y2 = 174.0
    g.text(c1, baseline(y2 + 6, 13.5), "Nothing streamed yet", 13.5, 600, INK)
    token_strip(c1, y2 + 18, [
        ("prompt", 68, N1, N3, INK2, None),
        ("KV lost", 58, R1, R4, R5, DASH),
    ])
    g.arrow(c1 + 216, y2 + 20, c2 - 14, y2 + 20, G4, 1.2)
    g.text(c2, baseline(y2 + 6, 13.5), "Rerun on survivor", 13.5, 600, G5)
    g.text(c2, baseline(y2 + 28, 11.8), "from prompt on Rank 0", 11.8, 400, MUTED)

    g.line(c1, 224.0, c3 - 26, 224.0, RULE, 0.8)

    # Row 3: Plain text streaming
    y3 = 234.0
    g.text(c1, baseline(y3 + 6, 13.5), "Plain text streaming", 13.5, 600, INK)
    token_strip(c1, y3 + 18, [
        ("prompt", 68, N1, N3, INK2, None),
        ("streamed", 74, G1, G4, G5, None),
        ("KV lost", 58, R1, R4, R5, DASH),
    ])
    g.arrow(c1 + 216, y3 + 20, c2 - 14, y3 + 20, G4, 1.2)
    g.text(c2, baseline(y3 + 6, 13.5), "Resume on survivor", 13.5, 600, G5)
    g.text(c2, baseline(y3 + 28, 11.8), "prompt + streamed tokens", 11.8, 400, MUTED)

    # Clean vertical bracket merging rows 2 & 3 into Dynamo Request Migration (NO box!)
    bx = c3 - 20.0
    g.line(bx, y2 + 14, bx, y3 + 28, G4, 1.6)
    g.line(bx - 6, y2 + 14, bx, y2 + 14, G4, 1.2)
    g.line(bx - 6, y3 + 28, bx, y3 + 28, G4, 1.2)
    ym_mig = (y2 + 14 + y3 + 28) / 2
    g.arrow(bx, ym_mig, c3 - 6, ym_mig, G4, 1.3)
    g.text(c3, baseline(ym_mig - 12, 13.5), "Router request migration", 13.5, 600, G5)
    g.text(c3, baseline(ym_mig + 8, 11.8), "router replays or resumes", 11.8, 400, MUTED)
    g.text(c3, baseline(ym_mig + 24, 11.8), "off engine, no Rank 0 store", 11.8, 400, MUTED)

    g.line(c1, 284.0, W - 18.0, 284.0, RULE, 0.8)

    # Row 4: Stateful streaming (grammar / multimodal)
    y4 = 294.0
    g.text(c1, baseline(y4 + 6, 13.5), "Stateful streaming", 13.5, 600, R5)
    token_strip(c1, y4 + 18, [
        ("prompt", 68, N1, N3, INK2, None),
        ("streamed", 74, G1, G4, G5, None),
        ("state", 54, R1, R4, R5, DASH),
    ])
    g.arrow(c1 + 216, y4 + 20, c2 - 14, y4 + 20, R4, 1.2)
    g.text(c2, baseline(y4 + 6, 13.5), "Retryable error", 13.5, 600, R5)
    g.text(c2, baseline(y4 + 28, 11.8), "grammar / MM state not stored", 11.8, 400, MUTED)
    g.arrow(c2 + 218, y4 + 20, c3 - 14, y4 + 20, N3, 1.2, dash=DASH)
    g.text(c3, baseline(y4 + 6, 13.5), "Explicit 503 signal", 13.5, 600, INK)
    g.text(c3, baseline(y4 + 28, 11.8), "router / client retries cleanly", 11.8, 400, MUTED)

    return g.render()


def p_requests_simple() -> str:
    """Clean overview of request recovery via Rank 0 frontend (MVP, no future work)."""
    W, H = 800.0, 306.0
    g = Svg(W, H)

    # 4 rank boxes evenly spaced across the slide
    rw, rh, gap = 136.0, 62.0, 36.0
    x0 = (W - (4 * rw + 3 * gap)) / 2  # 74.0
    ry = 148.0
    xs = [x0 + i * (rw + gap) for i in range(4)]
    cxs = [x + rw / 2 for x in xs]  # 142, 314, 486, 658

    # Top: Frontend on Node 0 (aligned left with Rank 0)
    fx, fy, fw, fh = x0, 22.0, 236.0, 60.0
    g.rect(fx, fy, fw, fh, G1, G4, sw=1.5, rx=7)
    g.text(fx + fw / 2, baseline(fy + 22, 14.5), "Node 0 frontend", 14.5, 600, G5, "middle")
    g.text(fx + fw / 2, baseline(fy + 43, 11.5), "prompts + streamed tokens", 11.5, 400, MUTED, "middle")

    # Downward resubmit arrow: Frontend -> Rank 0
    g.arrow(cxs[0], fy + fh, cxs[0], ry - 2.0, G4, 1.8)
    g.text(cxs[0] + 12.0, baseline((fy + fh + ry) / 2, 12.5), "resubmit", 12.5, 600, G5)

    # Clean callout over Rank 2
    y_loop = fy + fh / 2  # 52.0
    g.line(cxs[2], ry - 2.0, cxs[2], y_loop + 16.0, R4, 1.3, dash=DASH)
    g.text(cxs[2], baseline(y_loop, 13.0), "Rank 2 requests retried", 13.0, 600, G5, "middle")

    # Rank boxes
    for i, x in enumerate(xs):
        if i == 2:
            g.rect(x, ry, rw, rh, R1, R4, sw=1.5, rx=7, dash=DASH)
            g.text(cxs[i], baseline(ry + 22, 14.0), "Rank 2", 14.0, 600, R5, "middle")
            g.text(cxs[i], baseline(ry + 44, 11.5), "crashed", 11.5, 500, R5, "middle")
        else:
            g.rect(x, ry, rw, rh, G1, G4, sw=1.5, rx=7)
            g.text(cxs[i], baseline(ry + 22, 14.0), f"Rank {i}", 14.0, 600, G5, "middle")
            g.text(cxs[i], baseline(ry + 44, 11.5), "recompute KV", 11.5, 400, MUTED, "middle")

    # Bottom Per-step broadcast rail from Rank 0 to surviving ranks ONLY
    by = 246.0
    g.line(cxs[0], ry + rh, cxs[0], by, G4, 1.8)
    g.line(cxs[0], by, cxs[3], by, G4, 1.8)
    for i in (1, 3):
        g.arrow(cxs[i], by, cxs[i], ry + rh + 2.0, G4, 1.8)

    g.text(W / 2, baseline(by + 24.0, 13.0), "Per-step broadcast", 13.0, 600, G5, "middle")
    return g.render()


# ==============================================================================
# 6. Next steps 1: KV cache, Mamba, and speculative decoding (W=800!)
# ==============================================================================
def p_rollback() -> str:
    W, H = 800.0, 394.0
    g = Svg(W, H)

    lx = 16.0
    sx0 = 178.0
    cw, ch = 54.0, 42.0
    split_x = sx0 + 4 * cw  # 394.0
    rx = 556.0

    mono_caps(g, sx0 + 2 * cw, 20.0, "COMMITTED", MUTED, 11.5, "middle")
    mono_caps(g, split_x + 68.0, 20.0, "ABORTED STEP t", R5, 11.5, "middle")

    g.line(split_x, 34.0, split_x, 148.0, N2, 1.2, dash=DASH_FINE)
    g.line(split_x, 178.0, split_x, H - 14.0, N2, 1.2, dash=DASH_FINE)

    # Row 1: KV CACHE
    y1 = 76.0
    mono_caps(g, lx, y1 + ch / 2, "KV CACHE", INK, 12.5)
    for i, lab in enumerate(["0..L-4", "L-3", "L-2", "L-1", "L"]):
        cx = sx0 + i * cw
        ab = (i == 4)
        g.rect(cx, y1, cw, ch, R1 if ab else WHITE, R4 if ab else N2, sw=1.8 if ab else 1.3, rx=0)
        centred(g, cx, y1, cw, ch, lab, 12.5, 600 if ab else 500, R5 if ab else INK2, mono=True)

    g.quad_arrow(split_x + cw * 0.5, y1 - 5, split_x + cw * 0.2, y1 - 24, split_x - cw * 0.1, y1 - 5, G4, 1.8)
    g.text(split_x + cw * 0.25, y1 - 30, "Rewind cursor", 12.5, 600, G5, "middle")
    g.text(rx, baseline(y1 + 12, 14.0), "Rewind 1 step", 14.0, 600, G5)
    g.text(rx, baseline(y1 + 32, 12.5), "No full KV recompute", 12.5, 400, MUTED)

    g.line(16.0, 142.0, W - 16.0, 142.0, RULE, 1.1)

    # Row 2: RECURRENT STATE (Mamba, Kimi Linear, hybrid linear-attention models)
    y2 = 196.0
    mono_caps(g, lx, y2 + ch / 2, "RECURRENT STATE", INK, 12.5)
    sw_cell = 114.0
    sh_x, act_x = split_x - sw_cell - 12.0, split_x + 12.0
    g.rect(sh_x, y2, sw_cell, ch, G1, G4, sw=1.6, rx=0)
    centred(g, sh_x, y2, sw_cell, ch, "Shadow S(t-1)", 12.5, 600, G5, mono=True)
    g.rect(act_x, y2, sw_cell, ch, R1, R4, sw=1.8, rx=0)
    centred(g, act_x, y2, sw_cell, ch, "Active S(t)", 12.5, 600, R5, mono=True)

    g.quad_arrow(act_x + sw_cell / 2, y2 - 5, split_x, y2 - 24, sh_x + sw_cell / 2, y2 - 5, G4, 1.8)
    g.text(split_x, y2 - 30, "Swap pointer", 12.5, 600, G5, "middle")
    g.text(rx, baseline(y2 + 12, 14.0), "Double-buffered state", 14.0, 600, G5)
    g.text(rx, baseline(y2 + 32, 12.5), "Linear and hybrid models", 12.5, 400, MUTED)

    g.line(16.0, 272.0, W - 16.0, 272.0, RULE, 1.1)

    # Row 3: SPEC DECODING
    y3 = 324.0
    mono_caps(g, lx, y3 + ch / 2, "SPEC DECODING", INK, 12.5)
    dw_dr = 122.0
    sx_dr = split_x - 2 * cw - dw_dr
    g.rect(sx_dr, y3, dw_dr, ch, G1, G4, sw=1.6, rx=0)
    centred(g, sx_dr, y3, dw_dr, ch, "Drafter S(t-1)", 12.5, 600, G5, mono=True)
    for i, lab in enumerate(["t-2", "t-1"]):
        cx = sx_dr + dw_dr + i * cw
        g.rect(cx, y3, cw, ch, WHITE, N2, sw=1.3, rx=0)
        centred(g, cx, y3, cw, ch, lab, 12.5, 500, INK2, mono=True)
    dcw = 38.0
    for i, lab in enumerate(["d1", "d2", "d3"]):
        cx = split_x + i * dcw
        g.rect(cx, y3, dcw, ch, R1, R4, sw=1.8, rx=0)
        centred(g, cx, y3, dcw, ch, lab, 12.5, 600, R5, mono=True)

    g.quad_arrow(split_x + 1.5 * dcw, y3 - 5, split_x + 0.5 * dcw, y3 - 24, split_x - 8, y3 - 5, G4, 1.8)
    g.text(split_x + 0.6 * dcw, y3 - 30, "Discard drafts", 12.5, 600, G5, "middle")
    g.text(rx, baseline(y3 + 12, 14.0), "Rewind drafter + KV", 14.0, 600, G5)
    g.text(rx, baseline(y3 + 32, 12.5), "Variable-length MTP", 12.5, 400, MUTED)
    return g.render()


# ==============================================================================
# 7A. Pipelining failover (unified red SERVING PAUSE brackets on both rows)
# ==============================================================================
def p_pipe_failover() -> str:
    W, H = 800.0, 348.0
    g = Svg(W, H)

    x0, right = 112.0, 782.0
    bh = 34.0

    def box(x, y, w, h, lab, fl=WHITE, st=N2, tc=INK, bold=False, fs=12.5):
        g.rect(x, y, w, h, fl, st, sw=1.4 if fl != WHITE else 1.3, rx=4)
        centred(g, x, y, w, h, lab, fs, 600 if bold else 500, tc)

    def pause_bracket(xl, xr, y_bar, lab="SERVING PAUSE"):
        g.line(xl, y_bar, xr, y_bar, R4, 1.4)
        g.line(xl, y_bar, xl, y_bar + 7.0, R4, 1.4)
        g.line(xr, y_bar, xr, y_bar + 7.0, R4, 1.4)
        mono_caps(g, (xl + xr) / 2, y_bar - 10.0, lab, R5, 10.5, "middle")

    # --- Top row: TODAY (serial, exact _restore() order & Slide 29 legend:
    #     Abort -> Shrink KV + remap -> Back spare slots -> Copy weights -> COMMIT -> Full KV recompute) ---
    y1 = 58.0
    mono_caps(g, 14.0, y1 + bh / 2 - 4, "TODAY", INK2, 12.0)
    g.text(14.0, baseline(y1 + bh / 2 + 13, 11.0), "serial", 11.0, 400, MUTED)

    s_items = [
        (x0, 50, "Abort", R1, R4, R5),
        (x0 + 58, 120, "Shrink KV + remap", WHITE, N2, INK2),
        (x0 + 186, 116, "Back spare slots", WHITE, N2, INK2),
        (x0 + 310, 96, "Copy weights", WHITE, N2, INK2),
        (x0 + 422, 146, "Full KV recompute", R1, R4, R5),
        (x0 + 578, right - (x0 + 578), "Serve N-1", G1, G4, G5),
    ]

    for i, (bx, bw, lab, fl, st, tc) in enumerate(s_items):
        box(bx, y1, bw, bh, lab, fl, st, tc, bold=(fl == G1), fs=11.5)
        if i + 1 < len(s_items):
            g.arrow(bx + bw + 1, y1 + bh / 2, s_items[i + 1][0] - 2, y1 + bh / 2, N3, 1.3)

    pause_bracket(x0, x0 + 422 + 146, y1 - 14.0, "SERVING PAUSE")

    c1 = x0 + 414
    g.line(c1, y1 - 3, c1, y1 + bh + 10, INK2, 1.3)
    mono_caps(g, c1, y1 + bh + 20, "COMMIT", MUTED, 10.0, "middle")

    # --- Bottom row: PIPELINED (overlap per-layer Back spare slots || Copy weights + 1-step rewind) ---
    y2 = 184.0
    mono_caps(g, 14.0, y2 + 25.0, "PIPELINED", G5, 12.0)
    box(x0, y2 + 9, 50, bh, "Abort", R1, R4, R5, fs=11.5)

    kx = x0 + 58
    kw = 120
    box(kx, y2 + 9, kw, bh, "Shrink KV + remap", WHITE, INK2, INK, fs=11.5)
    g.arrow(x0 + 51, y2 + 26, kx - 2, y2 + 26, INK2, 1.3)

    px = kx + kw + 16
    pw = 132
    box(px, y2 - 12, pw, 30, "Back spare slots", WHITE, INK2, INK, bold=True, fs=11.5)
    box(px, y2 + 30, pw, 30, "Copy weights", WHITE, INK2, INK, fs=11.5)
    g.ortho_arrow([(kx + kw, y2 + 26), (px - 8, y2 + 26), (px - 8, y2 + 3), (px - 2, y2 + 3)], INK2, 1.3)
    g.ortho_arrow([(kx + kw, y2 + 26), (px - 8, y2 + 26), (px - 8, y2 + 45), (px - 2, y2 + 45)], INK2, 1.3)

    rx = px + pw + 34
    rw = 96
    box(rx, y2 + 9, rw, bh, "1-step rewind", WHITE, INK2, INK, bold=True, fs=11.5)
    g.ortho_arrow([(px + pw, y2 + 3), (rx - 18, y2 + 3), (rx - 18, y2 + 26), (rx - 2, y2 + 26)], INK2, 1.3)
    g.ortho_arrow([(px + pw, y2 + 45), (rx - 18, y2 + 45), (rx - 18, y2 + 26), (rx - 2, y2 + 26)], INK2, 1.3)

    c2 = rx - 11
    g.line(c2, y2 + 4, c2, y2 + 54, INK2, 1.3)
    mono_caps(g, c2, y2 + 68, "COMMIT", MUTED, 10.0, "middle")

    # Shorter red SERVING PAUSE bracket right above PIPELINED repair span!
    pause_bracket(x0, rx + rw, y2 - 24.0, "SERVING PAUSE")

    p_end = rx + rw + 12
    box(p_end, y2 + 9, right - p_end, bh, "Serve N-1", G1, G4, G5, bold=True, fs=12.0)
    g.arrow(rx + rw + 1, y2 + 26, p_end - 2, y2 + 26, G4, 1.5)

    ty = 306.0
    g.arrow(x0, ty, right, ty, N3, 1.2)
    mono_caps(g, right, ty + 15.0, "TIME", MUTED, 10.5, "end")
    return g.render()


# ==============================================================================
# 7B. Pipelining rejoin (unified red SERVING PAUSE brackets on both rows)
# ==============================================================================
def p_pipe_rejoin() -> str:
    W, H = 800.0, 348.0
    g = Svg(W, H)

    x0, right = 112.0, 782.0
    bh = 34.0

    def box(x, y, w, h, lab, fl=WHITE, st=N2, tc=INK, bold=False, dash=None, fs=12.0):
        g.rect(x, y, w, h, fl, st, sw=1.4 if fl == G1 else 1.3, rx=4, dash=dash)
        centred(g, x, y, w, h, lab, fs, 600 if bold else 500, tc)

    def pause_bracket(xl, xr, y_bar, lab="SERVING PAUSE"):
        g.line(xl, y_bar, xr, y_bar, R4, 1.4)
        g.line(xl, y_bar, xl, y_bar + 7.0, R4, 1.4)
        g.line(xr, y_bar, xr, y_bar + 7.0, R4, 1.4)
        mono_caps(g, (xl + xr) / 2, y_bar - 10.0, lab, R5, 10.5, "middle")

    # --- Top row: TODAY (serial pause while planning, mapping, handing off queue) ---
    y1 = 58.0
    mono_caps(g, 14.0, y1 + bh / 2 - 4, "TODAY", INK2, 12.0)
    g.text(14.0, baseline(y1 + bh / 2 + 13, 11.0), "serial", 11.0, 400, MUTED)

    box(x0, y1, 96, bh, "Serve N-1", G1, G4, G5, bold=True)
    px1, pw1 = x0 + 110, 114
    px2, pw2 = px1 + pw1 + 12, 108
    px3, pw3 = px2 + pw2 + 12, 92
    p_l, p_r = px1, px3 + pw3
    t1_resume = p_r + 16

    y2s = 160.0
    y2b = 220.0

    box(px1, y1, pw1, bh, "Queue handoff", WHITE, N2, INK2)
    box(px2, y1, pw2, bh, "Plan placement", WHITE, N2, INK2)
    box(px3, y1, pw3, bh, "Map NVLink", WHITE, N2, INK2)
    g.arrow(x0 + 97, y1 + bh / 2, px1 - 2, y1 + bh / 2, N3, 1.3)
    g.arrow(px1 + pw1 + 1, y1 + bh / 2, px2 - 2, y1 + bh / 2, N3, 1.3)
    g.arrow(px2 + pw2 + 1, y1 + bh / 2, px3 - 2, y1 + bh / 2, N3, 1.3)

    pause_bracket(p_l, p_r, y1 - 14.0, "SERVING PAUSE")

    box(t1_resume, y1, right - t1_resume, bh, "Serve N", G1, G4, G5, bold=True)
    g.arrow(p_r + 1, y1 + bh / 2, t1_resume - 2, y1 + bh / 2, N3, 1.3)

    # --- Bottom section: PRE-STAGED (serving lane + background lane) ---
    mono_caps(g, 14.0, y2s + bh / 2, "PRE-STAGED", G5, 12.0)
    mono_caps(g, 14.0, y2b + bh / 2, "BACKGROUND", MUTED, 10.5)

    z1, z2 = 380.0, 468.0
    for zx in (z1, z2):
        g.line(zx, y2s - 4, zx, y2b + bh + 6, RULE, 1.1, dash=DASH_FINE)

    # Serving lane: green Serve N-1 -> 1-step Flip mask -> green Serve N
    box(x0, y2s, z1 - x0 - 8, bh, "Serve N-1", G1, G4, G5, bold=True)
    box(z1 + 8, y2s, z2 - z1 - 16, bh, "Flip mask", WHITE, INK, INK, bold=True, fs=12.0)
    pause_bracket(z1 + 8, z2 - 8, y2s - 14.0, "PAUSE")

    p_resume = z2 + 8
    box(p_resume, y2s, right - p_resume, bh, "Serve N", G1, G4, G5, bold=True)

    # Background lane under Serve N-1: Solo restart -> Plan + map NVLink
    box(x0, y2b, 86, bh, "Solo restart", WHITE, INK2, INK, dash=DASH, fs=11.0)
    g.arrow(x0 + 87, y2b + bh / 2, x0 + 97, y2b + bh / 2, N3, 1.3)
    box(x0 + 99, y2b, z1 - (x0 + 99) - 8, bh, "Plan + map NVLink", WHITE, G4, G5, dash=DASH, fs=11.5)

    # Arrow up from background pre-staging into Flip mask
    mid_step = (z1 + z2) / 2
    g.ortho_arrow([(z1 - 8, y2b + bh / 2), (mid_step, y2b + bh / 2), (mid_step, y2s + bh + 3)], G4, 1.5)

    # Background lane under Serve N: clean Free spares bar
    box(p_resume, y2b, right - p_resume, bh, "Free spares", WHITE, G4, G5, dash=DASH, fs=11.8)

    ty = 306.0
    g.arrow(x0, ty, right, ty, N3, 1.2)
    mono_caps(g, right, ty + 15.0, "TIME", MUTED, 10.5, "end")
    return g.render()


# ==============================================================================
# 8. Expert backup tiers (W=800, crisp |---| range brackets on log axis)
# ==============================================================================
def p_backup_tiers() -> str:
    W, H = 800.0, 382.0
    g = Svg(W, H)

    mono_caps(g, 18.0, 24.0, "RESTORE CONTRACT", INK, 11.5)
    steps = [(178.0, "Gather live slots"), (362.0, "Deterministic plan"), (554.0, "SHA-256 verify + load")]
    for i, (sx, lab) in enumerate(steps):
        g.text(sx, baseline(24.0, 13.5), lab, 13.5, 500, INK2)
        if i + 1 < len(steps):
            g.arrow(sx + len(lab) * 7.6 + 10, 24.0, steps[i + 1][0] - 12, 24.0, N3, 1.3)

    g.line(18.0, 48.0, W - 18.0, 48.0, RULE, 1.2)

    bar_x, bar_w = 390.0, 386.0
    lo, hi_t = math.log10(0.03), math.log10(100.0)
    tx = lambda t: bar_x + (math.log10(t) - lo) / (hi_t - lo) * bar_w  # noqa: E731

    mono_caps(g, 18.0, 76.0, "SOURCE", MUTED, 11.5)
    mono_caps(g, 198.0, 76.0, "COST", MUTED, 11.5)
    mono_caps(g, bar_x, 76.0, "RESTORE TIME", MUTED, 11.5)
    top, bot = 94.0, 344.0
    for t, lab in ((0.1, "0.1 s"), (1.0, "1 s"), (10.0, "10 s"), (100.0, "100 s")):
        g.line(tx(t), top, tx(t), bot, RULE, 1.0)
        g.text(tx(t), baseline(bot + 16.0, 12.0), lab, 12.0, 500, MUTED, "middle", mono=True)

    tiers = [
        ("Peer GPU", "Replica slots in HBM", 0.05, 0.3, "~0.1 s est.", False),
        ("Host RAM", "~92 GiB / node", 0.1, 2.3, "0.1 - 2.3 s measured", True),
        ("Disk", "Zero host RAM", 10.0, 30.0, "10 - 30 s est.", False),
    ]
    for idx, (name, cost, t0, t1, lab, measured) in enumerate(tiers):
        y = 134.0 + idx * 82.0
        if idx > 0:
            g.line(18.0, y - 39.0, bar_x - 16.0, y - 39.0, RULE, 1.0)
        g.text(18.0, baseline(y, 15.5), name, 15.5, 600, INK)
        mono_caps(g, 18.0, y + 20.0, "TODAY" if measured else "NEXT", G5 if measured else MUTED, 10.5)
        g.text(198.0, baseline(y, 13.5), cost, 13.5, 400, INK2)

        x0b, x1b = tx(t0), tx(t1)
        col = G4 if measured else INK2
        g.line(x0b, y, x1b, y, col, 3.0 if measured else 2.0)
        g.line(x0b, y - 10, x0b, y + 10, col, 1.8)
        g.line(x1b, y - 10, x1b, y + 10, col, 1.8)
        if measured:
            g.circle((x0b + x1b) / 2, y, 3.8, G4, WHITE, 1.2)

        fits_right = x1b + 12.0 + len(lab) * 7.4 < W - 8.0
        g.text(x1b + 12.0 if fits_right else x0b - 12.0, baseline(y, 13.0), lab, 13.0,
               600 if measured else 400, G5 if measured else INK2, "start" if fits_right else "end")
    return g.render()


# ==============================================================================
# 9. Multi-rack collectives and replicated authority (W=800, open racks, NVLink tracks)
# ==============================================================================
def p_multirack() -> str:
    W, H = 800.0, 376.0
    g = Svg(W, H)

    # Top: External Router
    rx, ry, rw, rh = 280.0, 12.0, 240.0, 38.0
    g.rect(rx, ry, rw, rh, WHITE, INK2, sw=1.4, rx=6)
    centred(g, rx, ry, rw, rh, "External Router", 14.5, 600, INK)

    # Below: Replicated Authority
    ax, ay, aw, ah = 186.0, 72.0, 428.0, 42.0
    g.rect(ax, ay, aw, ah, G1, G4, sw=1.5, rx=6)
    g.text(ax + 14, baseline(ay + 21, 14.0), "Replicated Authority", 14.0, 600, G5)
    g.rect(ax + 206, ay + 8, 104, 26, WHITE, G4, sw=1.2, rx=0)
    centred(g, ax + 206, ay + 8, 104, 26, "Epoch log", 11.5, 600, G5)
    g.rect(ax + 316, ay + 8, 100, 26, WHITE, G4, sw=1.2, rx=0)
    centred(g, ax + 316, ay + 8, 100, 26, "Leader term", 11.5, 600, G5)

    # Open rack columns with crisp top hairlines (NO heavy outer rounded cages!)
    r0_x, r1_x, r_w, r_y = 26.0, 444.0, 330.0, 168.0

    def draw_rack(x0, title, rstart):
        g.line(x0, r_y, x0 + r_w, r_y, RULE, 1.4)
        mono_caps(g, x0, r_y - 10, title, INK, 12.0)

        lx, ly, lw, lh = x0 + 82, r_y + 20, 166, 36
        g.rect(lx, ly, lw, lh, G1, G4, sw=1.5, rx=6)
        centred(g, lx, ly, lw, lh, "Rack leader", 13.5, 600, G5)

        bus_y = r_y + 98
        bus_bar(g, x0 + 8, x0 + r_w - 8, bus_y, "NVLINK MNNVL", INK2, N1, N3, h=22.0)
        rail_tap(g, x0 + r_w / 2, ly + lh, bus_y - 11.0, G4, 1.4)

        nw, nh = 58.0, 44.0
        xs = [x0 + 8, x0 + 78, x0 + 148, x0 + 260]
        labs = [f"R{rstart}", f"R{rstart+1}", f"R{rstart+2}", f"R{rstart+71}"]
        ny = r_y + 140
        for nx, lbl in zip(xs, labs):
            g.rect(nx, ny, nw, nh, WHITE, N2, sw=1.3, rx=6)
            centred(g, nx, ny, nw, nh, lbl, 13.0, 500, INK, mono=True)
            rail_tap(g, nx + nw / 2, ny, bus_y + 11.0, N3, 1.3)
        g.text(x0 + 234, baseline(ny + nh / 2, 16.0), "...", 16.0, 600, MUTED, "middle")
        return lx, ly, lw, lh

    l0 = draw_rack(r0_x, "NVL72 RACK 0", 0)
    l1 = draw_rack(r1_x, "NVL72 RACK 1", 72)

    # Outer symmetric router arrows to Rack 0 & Rack 1 top edges
    g.ortho_arrow([(rx, ry + rh / 2), (r0_x + 48, ry + rh / 2), (r0_x + 48, r_y - 24)], INK2, 1.3)
    g.ortho_arrow([(rx + rw, ry + rh / 2), (r1_x + r_w - 48, ry + rh / 2), (r1_x + r_w - 48, r_y - 24)], INK2, 1.3)

    # Authority dashed arrows drop cleanly from the bottom border of Replicated Authority to each Rack leader
    l0_cx = l0[0] + l0[2] / 2
    l1_cx = l1[0] + l1[2] / 2
    g.arrow(l0_cx, ay + ah, l0_cx, l0[1] - 3, G4, 1.3, dash=DASH)
    g.arrow(l1_cx, ay + ah, l1_cx, l1[1] - 3, G4, 1.3, dash=DASH)

    # Inter-rack RDMA / IB tree collectives between Rack leaders
    mid_y = l0[1] + l0[3] / 2
    g.line(l0[0] + l0[2] + 4, mid_y, l1[0] - 4, mid_y, G4, 2.0)
    g.chevron(l0[0] + l0[2] + 4, mid_y, -1, 0, G4, 2.0)
    g.chevron(l1[0] - 4, mid_y, 1, 0, G4, 2.0)
    mono_caps(g, 400.0, mid_y - 16, "RDMA / IB", G5, 11.5, "middle")
    g.text(400.0, baseline(mid_y + 18, 12.0), "Tree collectives", 12.0, 500, G5, "middle")
    return g.render()


# ==============================================================================
# 10. Disaggregated serving & NVIDIA Dynamo (W=800, labeled KV, NVLink track, no bolted footer)
# ==============================================================================
def p_disagg_dynamo() -> str:
    W, H = 800.0, 384.0
    g = Svg(W, H)

    # Top: Disaggregated router
    dx, dy, dw, dh = 276.0, 12.0, 248.0, 40.0
    g.rect(dx, dy, dw, dh, WHITE, INK2, sw=1.4, rx=6)
    centred(g, dx, dy, dw, dh, "Disaggregated router", 14.5, 600, INK)

    # Left: Open Prefill Pool (top hairline, NO outer rounded cage!)
    px0, py0, pw = 24.0, 108.0, 162.0
    g.line(px0, py0, px0 + pw, py0, RULE, 1.4)
    mono_caps(g, px0, py0 - 10, "PREFILL POOL", INK, 12.0)

    for i in range(2):
        ny = py0 + 34 + i * 92
        g.rect(px0, ny, pw, 68, WHITE, N2, sw=1.3, rx=6)
        centred(g, px0, ny + 4, pw, 28, f"Prefill {i}", 13.5, 600, INK)
        g.rect(px0 + 14, ny + 38, pw - 28, 20, N1, N2, sw=1.1, rx=0)
        centred(g, px0 + 14, ny + 38, pw - 28, 20, "KV cache", 11.0, 500, INK2, mono=True)

    # Right: Open Wide-EP Decode Pool (explicit "Decode 0..3" symmetric with "Prefill 0..1"!)
    wx0, wy0, ww = 336.0, 108.0, 440.0
    g.line(wx0, wy0, wx0 + ww, wy0, RULE, 1.4)
    mono_caps(g, wx0, wy0 - 10, "WIDE-EP DECODE POOL", INK, 12.0)
    mono_caps(g, wx0 + 178, wy0 - 10, "N-1", G5, 12.0)

    gw, gh, gap = 98.0, 126.0, 16.0
    gy = wy0 + 36.0
    g_centers = []
    for i, (lab, state) in enumerate([("Decode 0", "ok"), ("Decode 1", "ok"), ("Decode 2", "dead"), ("Decode 3", "ok")]):
        gx = wx0 + i * (gw + gap)
        g_centers.append(gx + gw / 2)
        if state == "dead":
            g.rect(gx, gy, gw, 48, R1, R4, sw=1.5, rx=6, dash=DASH)
            centred(g, gx, gy, gw, 48, "Decode 2 lost", 12.0, 600, R5)
            g.rect(gx, gy + 64, gw, 62, G1, G4, sw=1.5, rx=6, dash=DASH)
            centred(g, gx, gy + 66, gw, 24, "Decode 2", 12.5, 600, G5)
            centred(g, gx, gy + 87, gw, 18, "spare GPU", 11.2, 500, G5)
            mono_caps(g, gx + gw / 2, gy + 114, "NEW NIXL", G5, 9.5, "middle")
        else:
            g.rect(gx, gy, gw, gh, WHITE, N2, sw=1.3, rx=6)
            centred(g, gx, gy + 4, gw, 26, lab, 13.0, 600, INK)
            g.rect(gx + 10, gy + 36, gw - 20, 22, N1, N2, sw=1.1, rx=0)
            centred(g, gx + 10, gy + 36, gw - 20, 22, "KV cache", 11.0, 500, INK2, mono=True)
            for k in range(2):
                ex = gx + 31 + k * 36
                g.circle(ex, gy + 80, 12.0, WHITE, N3, 1.2)
                g.text(ex, baseline(gy + 80, 10.5), f"E{i*2+k}", 10.5, 500, INK2, "middle", mono=True)
            mono_caps(g, gx + gw / 2, gy + 112, "NIXL", MUTED, 10.0, "middle")

    # Clean slim MoE All-to-all communicator bar below Decode pool
    track_y = 352.0
    bus_bar(g, wx0 + 4, wx0 + ww - 4, track_y, "MOE ALL-TO-ALL", G5, G1, G4, h=24.0)
    for i in (0, 1, 3):
        rail_tap(g, g_centers[i], gy + gh, track_y - 12.0, G4, 1.4)

    # NIXL KV Transfer arrow from Prefill 0 -> Decode pool
    mid_x = (px0 + pw + wx0) / 2
    g.arrow(px0 + pw + 6, py0 + 68, wx0 - 6, py0 + 68, INK2, 1.6)
    mono_caps(g, mid_x, py0 + 52, "NIXL KV", INK, 11.5, "middle")

    # Clean single-line "Re-register NIXL" dashed green arrow routed cleanly beneath Decode 0 & 1 into Decode 2 spare GPU
    rejoin_y = gy + gh + 28.0
    # Subtle white casing where the horizontal dashed route crosses the Decode 0 / Decode 1 all-to-all stems
    for cx_cross in (g_centers[0], g_centers[1]):
        g.line(cx_cross - 7.0, rejoin_y, cx_cross + 7.0, rejoin_y, WHITE, 5.5)
    g.ortho_arrow([
        (px0 + pw + 6, py0 + 162),
        (wx0 - 28, py0 + 162),
        (wx0 - 28, rejoin_y),
        (g_centers[2], rejoin_y),
        (g_centers[2], gy + gh + 3),
    ], G4, 1.5, dash=DASH)
    g.text(mid_x - 10, baseline(py0 + 146, 11.5), "Re-register NIXL", 11.5, 600, G5, "middle")

    # Router arrows: Prefill down, Decode down (Route + migrate), upward N-1 health feedback
    g.ortho_arrow([(dx + 40, dy + dh), (dx + 40, 74), (px0 + pw / 2, 74), (px0 + pw / 2, py0 - 22)], INK2, 1.3)
    g.ortho_arrow([(dx + dw - 40, dy + dh), (dx + dw - 40, 68), (g_centers[3], 68), (g_centers[3], gy - 3)], G4, 1.6)
    g.text(g_centers[3] - 12.0, baseline(58.0, 11.8), "Route + migrate", 11.8, 600, G5, "end")

    # Straight upward health + migration signal from Decode Pool back to Dynamo Router (zero text overlap!)
    fb_x = dx + dw - 92.0  # 432.0
    g.arrow(fb_x, wy0 - 18.0, fb_x, dy + dh + 3.0, MUTED, 1.25, dash=DASH)
    g.text(fb_x - 8.0, baseline((wy0 - 18.0 + dy + dh) / 2, 10.5), "N-1 health", 10.5, 500, MUTED, "end", mono=True)
    return g.render()


# ==============================================================================
# 11. Attention tensor parallelism (ONLY dead GPU 2 is red; healthy GPU 3 stays alive!)
# ==============================================================================
def p_attn_tp() -> str:
    W, H = 800.0, 344.0
    g = Svg(W, H)

    groups = [
        (24.0, "TP GROUP 0", "ok", [("GPU 0", ["E0", "E1"]), ("GPU 1", ["E2", "E3"])]),
        (284.0, "TP GROUP 1", "partial", [("GPU 2", ["E4", "E5"]), ("GPU 3", ["E6", "E7"])]),
        (544.0, "TP GROUP 2", "ok", [("GPU 4", ["E8", "E9"]), ("GPU 5", ["E10", "E11"])]),
    ]
    gw, gy = 232.0, 40.0
    moe_taps = []

    for gx, title, state, gpus in groups:
        is_partial = (state == "partial")
        g.line(gx, gy + 12, gx + gw, gy + 12, RULE, 1.4)
        mono_caps(g, gx + gw / 2, gy, title, MUTED if is_partial else G5, 11.2, "middle")

        cw, cy, ch = 100.0, gy + 26.0, 134.0
        for idx, (gname, exps) in enumerate(gpus):
            cx = gx + 10.0 + idx * (cw + 12.0)
            lost = is_partial and idx == 0
            paused = is_partial and idx == 1

            if lost:
                g.rect(cx, cy, cw, ch, R1, R4, sw=1.4, rx=6, dash=DASH)
                g.text(cx + cw / 2, baseline(cy + 18, 12.5), gname, 12.5, 600, R5, "middle")
            elif paused:
                # Healthy peer in TP Group 1: neutral card (NOT red, NO restart!)
                g.rect(cx, cy, cw, ch, WHITE, N3, sw=1.3, rx=6)
                g.text(cx + cw / 2, baseline(cy + 18, 12.5), gname, 12.5, 600, INK, "middle")
            else:
                g.rect(cx, cy, cw, ch, WHITE, N2, sw=1.3, rx=6)
                g.text(cx + cw / 2, baseline(cy + 18, 12.5), gname, 12.5, 600, INK, "middle")

            # Attention shard box
            ay = cy + 32.0
            if lost:
                g.rect(cx + 10, ay, cw - 20, 28, WHITE, R4, sw=1.3, rx=4, dash=DASH)
                centred(g, cx + 10, ay, cw - 20, 28, "Lost", 12.0, 600, R5)
            elif paused:
                # Grey paused attention (0 tokens; stays warm, no restart!)
                g.rect(cx + 10, ay, cw - 20, 28, N1, N3, sw=1.2, rx=4, dash=DASH)
                centred(g, cx + 10, ay, cw - 20, 28, "Paused", 11.5, 500, MUTED)
            else:
                g.rect(cx + 10, ay, cw - 20, 28, G1, G4, sw=1.3, rx=4)
                centred(g, cx + 10, ay, cw - 20, 28, "Attention", 11.5, 600, G5)

            # Experts as crisp circles: GPU 3 keeps serving E6 & E7 in MoE!
            ey = cy + 96.0
            for k, e in enumerate(exps):
                ex = cx + 28.0 + k * 44.0
                if lost:
                    g.circle(ex, ey, 14.0, WHITE, R4, 1.2, dash=DASH)
                    g.text(ex, baseline(ey, 11.0), e, 11.0, 500, R5, "middle", mono=True)
                elif paused:
                    g.circle(ex, ey, 14.0, G1, G4, 1.3)
                    g.text(ex, baseline(ey, 11.0), e, 11.0, 600, G5, "middle", mono=True)
                else:
                    g.circle(ex, ey, 14.0, WHITE, N3, 1.2)
                    g.text(ex, baseline(ey, 11.0), e, 11.0, 500, INK2, "middle", mono=True)

            if not lost:
                moe_taps.append((cx + cw / 2, cy + ch, paused))

        # Bidirectional TP all-reduce track (muted grey when paused, green when active)
        ar_y = cy + ch + 28.0
        col_ar = N3 if is_partial else G4
        g.line(gx + 34, ar_y, gx + gw - 34, ar_y, col_ar, 1.4, dash=DASH if is_partial else None)
        g.chevron(gx + 34, ar_y, -1, 0, col_ar, 1.4)
        g.chevron(gx + gw - 34, ar_y, 1, 0, col_ar, 1.4)
        g.text(gx + gw / 2, baseline(ar_y + 15, 11.0), "TP all-reduce paused" if is_partial else "TP all-reduce",
               11.0, 500, MUTED if is_partial else G5, "middle")

    # Slim MoE All-to-all communicator bar across bottom: GPU 3 stays active for MoE!
    ty = 314.0
    bus_bar(g, 24.0, 776.0, ty, "MOE ALL-TO-ALL", G5, G1, G4, h=24.0)
    # Taps for TP Group 0, GPU 3 (MoE-only survivor!), and TP Group 2
    rail_tap(g, 24.0 + gw / 2, 256.0, ty - 12.0, G4, 1.4)
    gpu3_cx = 284.0 + 10.0 + (100.0 + 12.0) + 50.0
    rail_tap(g, gpu3_cx, 256.0, ty - 12.0, G4, 1.4)
    rail_tap(g, 544.0 + gw / 2, 256.0, ty - 12.0, G4, 1.4)
    return g.render()


PROD_FIGS = {
    "p_control_plane": p_control_plane,
    "p_hostexchange": p_hostexchange,
    "p_placement": p_placement,
    "p_requests": p_requests,
    "p_requests_simple": p_requests_simple,
    "p_design_overview": lambda: p_design_overview(None),
    "p_design_focus_2": lambda: p_design_overview(1),
    "p_design_focus_4": lambda: p_design_overview(2),
    "p_failover_sym": p_failover_sym,
    "p_rejoin_sym": p_rejoin_sym,
    "p_cascade_sym": p_cascade_sym,
    "p_rollback": p_rollback,
    "p_pipe_failover": p_pipe_failover,
    "p_pipe_rejoin": p_pipe_rejoin,
    "p_backup_tiers": p_backup_tiers,
    "p_multirack": p_multirack,
    "p_disagg_dynamo": p_disagg_dynamo,
    "p_attn_tp": p_attn_tp,
}
