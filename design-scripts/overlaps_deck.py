#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build overlaps.pptx, a short deck of the overlap figures, with the talk's slide helpers.

Usage: cd design && PYTHONPATH=/tmp/pptx_env:/tmp/svg_env:/tmp/font_env python3 -W ignore \
    whiteboard/overlaps_deck.py   (run whiteboard/overlaps.py first)
Writes only into this directory; the talk's deck and render cache are not touched.
"""
import sys
from pathlib import Path

import pymupdf as fitz
from pptx.util import Inches

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slides"))
import build  # noqa: E402
from build import BODY_BOTTOM, BODY_TOP, CONTENT_W, SLIDE_W, Deck, set_notes  # noqa: E402

OUT = HERE / "overlaps.pptx"
RENDER = HERE / "render"


class OverlapDeck(Deck):
    def figure(self, title, figure, notes, width=CONTENT_W):
        s = self.titled(title)
        RENDER.mkdir(exist_ok=True)
        path = build.svg_to_png((HERE / f"{figure}.svg").read_text(), RENDER / f"{figure}.png")
        pix = fitz.Pixmap(str(path))
        w = width
        h = w * pix.height / pix.width
        if h > BODY_BOTTOM - BODY_TOP:
            h = BODY_BOTTOM - BODY_TOP
            w = h * pix.width / pix.height
        y = self.body_y(h)
        s.shapes.add_picture(str(path), Inches((SLIDE_W - w) / 2), Inches(y), Inches(w), Inches(h))
        set_notes(s, notes)

    def save(self):
        self.prs.save(str(OUT))
        print(f"wrote {OUT} ({len(self.prs.slides)} slides)")


def main():
    d = OverlapDeck()
    d.statement(["One membership change at a time.",
                 "A new fault restarts it in a newer generation."], [
        "No rank waits on a dead rank, and there is no lock to deadlock.",
    ])
    d.figure("One change is one generation", "ov1_one_change", [
        "PROPOSE, INSTALL, COMMITTED; each step waits for every active rank's reply.",
        "Replies count only for the current generation (authority.py:512).",
    ])
    d.figure("A failure during a failover", "ov2_failure_during_failover", [
        "Rank 5 fails mid-INSTALL; generation 7 is dropped and generation 8 removes 2 and 5.",
        "Commits only if spare slots and host copies cover every lost expert; else a survivor "
        "replies FAILED and the deployment stops.",
        "Unit tests only for the commit case; the GPU test covers the stop case.",
    ])
    d.figure("A failure during a rejoin", "ov3_failure_during_rejoin", [
        "The new PROPOSE keeps the joiner: active mask minus the failed rank (authority.py:291).",
        "GPU tests test_failure_during_admission and test_failure_during_install.",
    ])
    d.figure("The joiner fails", "ov4_joiner_fails", [
        "A joiner's FAILED reply or disconnect only leaves it out (authority.py:337-342).",
        "The supervisor restarts it with backoff; 3 failures in a row give the rank up.",
    ])
    d.figure("A join waits behind a failover", "ov5_join_waits", [
        "A ready replacement starts a change only from COMMITTED (authority.py:289).",
    ])
    d.save()


if __name__ == "__main__":
    main()
