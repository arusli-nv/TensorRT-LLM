#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the overlapping-event walkthrough figures (membership changes over time).

Usage: cd design && PYTHONPATH=/tmp/svg_env:/tmp/docx_env python3 whiteboard/overlaps.py
Writes ov_*.svg and ov_*.png next to this file, in the doc figures' style (svg_diagrams.py).
"""
import sys
from pathlib import Path

import resvg_py

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from svg_diagrams import (DASH, DASH_FINE, FONT_DIR, FS, G1, G4, INK, INK2, MUTED,  # noqa: E402
                          N3, N4, R4, RULE, W, WHITE, Svg, baseline, centred, text_width)

LX, X0, X1 = 24.0, 112.0, 776.0
PITCH, BH = 32.0, 22.0
Y_GEN, Y_AUTH = 18.0, 50.0
RANKS = range(6)
JITTER = {0: 0.0, 1: 9.0, 2: 4.0, 3: 14.0, 4: 6.0, 5: 11.0}


def mono(g, x, y, s, col=INK, anchor="start", weight=500):
    g.text(x, baseline(y, FS), s, FS, weight, col, anchor, mono=True)


class Timeline:
    """An AUTHORITY lane above one lane per rank, time left to right."""

    def __init__(self, extra=0.0):
        self.lane = {r: Y_AUTH + PITCH * (r + 1) for r in RANKS}
        self.y_bot = self.lane[5] + BH / 2
        self.y_axis = self.y_bot + 26 + extra
        self.g = Svg(W, self.y_axis + 24)
        self.ends = {}
        self.gray = set()

    def lanes(self, ends=None, gray=()):
        """Draw the lane rules; a rank in ``ends`` stops at that x, a rank in ``gray`` greys out."""
        g = self.g
        g.line(X0, Y_AUTH, X1, Y_AUTH, N3, 1.2)
        mono(g, LX, Y_AUTH, "AUTHORITY")
        for r, y in self.lane.items():
            g.line(X0, y, (ends or {}).get(r, X1), y, RULE, 1.2)
            mono(g, LX, y, f"RANK {r}", N3 if r in gray else INK)

    def gen(self, xa, xb, n, dropped=False):
        g, y = self.g, Y_GEN
        col = N3 if dropped else N4
        s = f"GEN {n}"
        tw = text_width(s, FS, mono=True) + 12
        cx = (xa + xb) / 2
        for xs, xe in ((xa, cx - tw / 2), (cx + tw / 2, xb)):
            g.line(xs, y, xe, y, col, 1.1, dash=DASH_FINE if dropped else None, cap="butt")
        for x in (xa, xb):
            g.line(x, y, x, y + 6, col, 1.1, cap="butt")
        mono(g, cx, y, s, MUTED if dropped else INK2, "middle")

    def auth(self, xa, xb, label, kind="phase"):
        """A record the authority publishes: PROPOSE, INSTALL or COMMITTED."""
        g, y = self.g, Y_AUTH
        if kind == "commit":
            g.rect(xa, y - BH / 2, xb - xa, BH, G1, G4, sw=1.2, rx=5)
            col = INK
        elif kind == "dropped":
            g.rect(xa, y - BH / 2, xb - xa, BH, WHITE, N3, sw=1.2, rx=5, dash=DASH)
            col = MUTED
        else:
            g.rect(xa, y - BH / 2, xb - xa, BH, WHITE, INK2, sw=1.2, rx=5)
            col = INK
        mono(g, (xa + xb) / 2, y, label, col, "middle")

    def box(self, r, xa, xb, kind="change", label=None):
        g, y = self.g, self.lane[r]
        if kind == "serve":
            g.rect(xa, y - BH / 2, xb - xa, BH, G1, G4, sw=1.2, rx=5)
        elif kind == "dropped":
            g.rect(xa, y - BH / 2, xb - xa, BH, WHITE, N3, sw=1.2, rx=5, dash=DASH)
        else:
            g.rect(xa, y - BH / 2, xb - xa, BH, WHITE, N4, sw=1.2, rx=5)
        if label:
            centred(g, xa, y - BH / 2, xb - xa, BH, label, FS, 500, INK2)

    def phase(self, ranks, xa, xb, dropped_at=None):
        """Each rank's work in one phase; it ends with the rank's reply."""
        for r in ranks:
            if dropped_at is not None:
                self.box(r, xa, dropped_at.get(r, xb), "dropped")
            else:
                self.box(r, xa, xb - JITTER[r])

    def fail(self, r, x):
        g, y, k = self.g, self.lane[r], 6.0
        g.line(x - k, y - k, x + k, y + k, R4, 2.0)
        g.line(x - k, y + k, x + k, y - k, R4, 2.0)

    def trigger(self, x, r, col):
        """The authority sees a failure (red) or a ready replacement (green) of rank ``r``."""
        g = self.g
        g.line(x, Y_AUTH + 4, x, self.lane[r] - (4 if col == G4 else 0), col, 1.2)
        g.circle(x, Y_AUTH, 4.0, col, WHITE, 1.2)
        if col == G4:
            g.circle(x, self.lane[r], 4.0, col, WHITE, 1.2)

    def finish(self, name):
        g = self.g
        g.arrow(X0, self.y_axis, X1, self.y_axis, N3, 1.1)
        mono(g, X1, self.y_axis + 16, "TIME, NOT TO SCALE", MUTED, "end")
        s = g.render()
        (HERE / f"{name}.svg").write_text(s)
        png = resvg_py.svg_to_bytes(svg_string=s, zoom=3, font_dirs=[str(FONT_DIR)],
                                    font_family="Inter")
        (HERE / f"{name}.png").write_bytes(bytes(png))
        print(f"wrote {name}.svg / .png")


# The x positions shared by the figures: a first failure, a first change, and its successor.
XF, XT, P1 = 200.0, 214.0, 228.0


def ov1_one_change():
    """One change is one generation: PROPOSE, INSTALL, COMMITTED, each after every rank replied."""
    t = Timeline(extra=26)
    live = (0, 1, 3, 4, 5)
    p, i, c = (P1, 348.0), (356.0, 476.0), 484.0
    t.lanes(ends={2: XF}, gray={2})
    t.gen(X0, XT, 6)
    t.gen(P1, X1, 7)
    for r in live:
        t.box(r, X0, XF + 4, "serve")
    t.box(2, X0, XF - 8, "serve")
    t.fail(2, XF)
    t.trigger(XT, 2, R4)
    t.auth(*p, "PROPOSE")
    t.auth(*i, "INSTALL")
    t.auth(c, c + 92, "COMMITTED", "commit")
    t.phase(live, *p)
    t.phase(live, *i)
    for r in live:
        t.box(r, c, X1, "serve")
    y = t.y_bot + 26
    mono(t.g, LX, y, "REPLY", MUTED)
    mono(t.g, sum(p) / 2, y, "READY", INK2, "middle")
    mono(t.g, sum(i) / 2, y, "INSTALLED", INK2, "middle")
    t.finish("ov1_one_change")


def ov2_failure_during_failover():
    """Rank 5 fails during rank 2's failover: generation 7 is dropped, generation 8 removes both."""
    t = Timeline()
    p7, i7, cut = (P1, 312.0), 320.0, 392.0
    xf2, xt2 = 372.0, 400.0
    p8, i8, c = (414.0, 498.0), (506.0, 590.0), 598.0
    live = (0, 1, 3, 4)
    t.lanes(ends={2: XF, 5: xf2}, gray={2, 5})
    t.gen(X0, XT, 6)
    t.gen(P1, cut, 7, dropped=True)
    t.gen(p8[0], X1, 8)
    for r in (*live, 5):
        t.box(r, X0, XF + 4, "serve")
    t.box(2, X0, XF - 8, "serve")
    t.fail(2, XF)
    t.trigger(XT, 2, R4)
    t.auth(*p7, "PROPOSE")
    t.auth(i7, cut, "INSTALL", "dropped")
    t.phase((*live, 5), *p7)
    t.phase(live, i7, cut, dropped_at={})
    t.box(5, i7, xf2 - 8, "dropped")
    t.fail(5, xf2)
    t.trigger(xt2, 5, R4)
    t.auth(*p8, "PROPOSE")
    t.auth(*i8, "INSTALL")
    t.auth(c, c + 92, "COMMITTED", "commit")
    t.phase(live, *p8)
    t.phase(live, *i8)
    for r in live:
        t.box(r, c, X1, "serve")
    t.box(2, XT + 8, X1, label="Restarting")
    t.box(5, xt2 + 8, X1, label="Restarting")
    t.finish("ov2_failure_during_failover")


def _admission(t, joiner_fails):
    """Rank 2's replacement joins in generation 9; rank 5 or the joiner fails in its INSTALL."""
    p9, i9, cut = (P1, 312.0), 320.0, 392.0
    xf2, xt2 = 372.0, 400.0
    p10, i10, c = (414.0, 498.0), (506.0, 590.0), 598.0
    victim = 2 if joiner_fails else 5
    stay = [r for r in RANKS if r != victim]
    t.lanes(ends={victim: xf2} if not joiner_fails else {}, gray={victim})
    t.gen(X0, XT, 8)
    t.gen(P1, cut, 9, dropped=True)
    t.gen(p10[0], X1, 10)
    for r in RANKS:
        if r != 2:
            t.box(r, X0, XF + 4, "serve")
    t.box(2, X0, XF, label="Restarting")
    t.trigger(XT, 2, G4)
    t.auth(*p9, "PROPOSE")
    t.auth(i9, cut, "INSTALL", "dropped")
    t.phase(RANKS, *p9)
    t.phase(stay, i9, cut, dropped_at={})
    t.box(victim, i9, xf2 - 8, "dropped")
    t.fail(victim, xf2)
    t.trigger(xt2, victim, R4)
    t.auth(*p10, "PROPOSE")
    t.auth(*i10, "INSTALL")
    t.auth(c, c + 92, "COMMITTED", "commit")
    t.phase(stay, *p10)
    t.phase(stay, *i10)
    for r in stay:
        t.box(r, c, X1, "serve")
    if joiner_fails:
        t.g.line(xf2 + 10, t.lane[2], c, t.lane[2], WHITE, 3.0)
        t.g.line(xf2 + 10, t.lane[2], c - 4, t.lane[2], N3, 1.2, dash=DASH)
        t.box(2, c, X1, label="Restarting")
    else:
        t.box(5, xt2 + 8, X1, label="Restarting")


def ov3_failure_during_rejoin():
    t = Timeline()
    _admission(t, joiner_fails=False)
    t.finish("ov3_failure_during_rejoin")


def ov4_joiner_fails():
    t = Timeline()
    _admission(t, joiner_fails=True)
    t.finish("ov4_joiner_fails")


def ov5_join_waits():
    """Rank 2's replacement is ready during rank 5's failover; the next change adds it."""
    t = Timeline()
    w = 78.0
    p8 = (222.0, 222.0 + w)
    i8 = (p8[1] + 6, p8[1] + 6 + w)
    c8 = i8[1] + 6
    xt9 = c8 + 100
    p9 = (xt9 + 14, xt9 + 14 + w)
    i9 = (p9[1] + 6, p9[1] + 6 + w)
    c9 = i9[1] + 6
    live = (0, 1, 3, 4)
    ready = 336.0
    t.lanes(ends={5: XF}, gray={5})
    t.gen(X0, XT, 7)
    t.gen(p8[0], xt9, 8)
    t.gen(p9[0], X1, 9)
    for r in live:
        t.box(r, X0, XF + 4, "serve")
    t.box(5, X0, XF - 8, "serve")
    t.fail(5, XF)
    t.trigger(XT, 5, R4)
    t.box(2, X0, ready, label="Restarting")
    t.auth(*p8, "PROPOSE")
    t.auth(*i8, "INSTALL")
    t.auth(c8, c8 + 92, "COMMITTED", "commit")
    t.phase(live, *p8)
    t.phase(live, *i8)
    for r in live:
        t.box(r, c8, c8 + 92, "serve")
    y = t.lane[2]
    t.g.line(ready, y, xt9 - 6, y, WHITE, 3.0)
    t.g.arrow(ready + 4, y, xt9 - 8, y, N4, 1.2, dash=DASH)
    tw = text_width("WAITS", FS, mono=True) + 12
    mx = (c8 + xt9) / 2 - 40
    t.g.rect(mx - tw / 2, y - 9, tw, 18, WHITE, None, rx=0)
    mono(t.g, mx, y, "WAITS", N4, "middle")
    t.trigger(xt9, 2, G4)
    t.auth(*p9, "PROPOSE")
    t.auth(*i9, "INSTALL")
    t.auth(c9, X1, "COMMITTED", "commit")
    t.phase((*live, 2), *p9)
    t.phase((*live, 2), *i9)
    for r in (*live, 2):
        t.box(r, c9, X1, "serve")
    t.box(5, XT + 8, X1, label="Restarting")
    t.finish("ov5_join_waits")


if __name__ == "__main__":
    ov1_one_change()
    ov2_failure_during_failover()
    ov3_failure_during_rejoin()
    ov4_joiner_fails()
    ov5_join_waits()
