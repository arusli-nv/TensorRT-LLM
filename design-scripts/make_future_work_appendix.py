# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone whiteboarding appendix deck: Future work (10 slides).

Structure tailored for a 1-hour TensorRT-LLM team whiteboarding session:
  - S01: Section divider ("Future work")
  - Front 3 core visual whiteboarding diagrams:
      A1: Host communication reconstruction (failover skew/fence vs rejoin pause vs shadow rejoin)
      A2: Disaggregated serving (failure, active-rank router, NIXL retry, pre-commit rejoin)
      A3: Runtime and backend boundary (Core FT runtime -> 3 clean backend contracts)
  - Jump-to detailed diagram for each of the 6 "Next steps" items (1-to-1 with next_steps_clean.png):
      A4: Next step: MoE compute backends
      A5: Next step: MoE all-to-all backends
      A6: Next step: Attention TP
      A7: Next step: Any speculative decoding
      A8: Next step: Linear attention and Mamba
      A9: Next step: Disaggregated serving — rejoin and HBM limits

Matches the main deck's minimalist style: pure white canvas, hairline rules,
zero rounded card boxes wrapping prose; shapes are strictly architectural entities.

Usage:
  PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore \
    .wideep-ft-runs/claude/design/slides/make_future_work_appendix.py
"""
from pathlib import Path
import struct
import sys
import types

try:
    import pymupdf  # noqa: F401
except ModuleNotFoundError:
    _fitz = types.ModuleType("pymupdf")
    _fitz.Pixmap = lambda p: types.SimpleNamespace(
        width=struct.unpack(">II", open(p, "rb").read(24)[16:24])[0],
        height=struct.unpack(">II", open(p, "rb").read(24)[16:24])[1],
    )
    sys.modules["pymupdf"] = _fitz

SLIDES_DIR = Path(__file__).resolve().parent
DESIGN_DIR = SLIDES_DIR.parent
sys.path.insert(0, str(SLIDES_DIR))
sys.path.insert(0, str(DESIGN_DIR))

from PIL import Image, ImageDraw, ImageFont
from pptx.util import Inches

import build
from svg_diagrams import (DASH, G1, G4, G5, INK, INK2, MUTED, N1, N2, N3, N4,
                          R1, R4, R5, WHITE, Svg, baseline, centred)

OUT_DIR = DESIGN_DIR.parent / "slides"
FONTS_DIR = SLIDES_DIR / "fonts"


def mono_caps(g, x, y, s, col=MUTED, size=12.0, anchor="start"):
    g.text(x, baseline(y, size), s, size, 500, col, anchor, mono=True, tracking=0.55)


def draw_cross(g, cx, cy, r=4.2, col=R4, sw=1.8):
    g.line(cx - r, cy - r, cx + r, cy + r, col, sw)
    g.line(cx + r, cy - r, cx - r, cy + r, col, sw)


def draw_bullet(g, x, y, txt, dot_col=N4, txt_col=INK2, size=14.0, bold=False):
    g.circle(x + 4, y, 3.2, fill=dot_col, stroke=None)
    g.text(x + 17, baseline(y, size), txt, size, 600 if bold else 400, txt_col)


def centred_lines(g, x, y, w, h, label, size=13.5, weight=500, col=INK,
                  lead=1.30, sub_col=None, sub_size=None):
    lines = [ln for ln in label.split("\n") if ln != ""]
    if len(lines) == 1:
        centred(g, x, y, w, h, lines[0], size, weight, col)
        return
    step = size * lead
    total_h = step * (len(lines) - 1)
    y0 = y + h / 2.0 - total_h / 2.0
    for i, ln in enumerate(lines):
        sz = (sub_size if (i > 0 and sub_size is not None) else size)
        wt = (400 if (i > 0 and sub_col is not None) else weight)
        cl = (sub_col if (i > 0 and sub_col is not None) else col)
        g.text(x + w / 2.0, baseline(y0 + i * step, sz), ln, sz, wt, cl, "middle")


# =============================================================================
# A1: Core Topic 1 — Host communication reconstruction (Visual 3-tier contrast)
# =============================================================================
def svg_a1_host_comm() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    # Tier 1: FAILOVER TODAY (mandatory fence)
    mono_caps(g, 10, 16, "1. FAILOVER TODAY  —  ROUND SKEW + MANDATORY LATE-WRITE FENCE", MUTED)
    y1 = 36.0
    segs1 = [
        (10, 190, "Stop skewed (0-1 round)", R1, R4, R5),
        (224, 198, "Drain + _finish_round()", N1, N3, INK),
        (446, 260, "Sync VMM remap (cuMemMap)", R1, R4, R5),
        (730, 220, "Gather + resume", G1, G4, G5),
    ]
    for i, (x, w, lbl, fl, st, tc) in enumerate(segs1):
        g.rect(x, y1, w, 38, fl, st, sw=1.3, rx=0)
        centred(g, x, y1, w, 38, lbl, 12.6, 600 if tc != INK else 500, tc)
        if i < len(segs1) - 1:
            g.arrow(x + w + 4, y1 + 19, segs1[i + 1][0] - 4, y1 + 19, N4, 1.5)

    g.line(10, 92, W - 10, 92, N2, 1.0)

    # Tier 2: REJOIN TODAY (nobody died, yet survivors pause 0.3 to 1.4 s!)
    mono_caps(g, 10, 112, "2. REJOIN TODAY  —  NOBODY DIED, YET SURVIVORS STOP 0.3 TO 1.4 s", R5)
    y2 = 136.0
    tx = 104.0
    g.text(10, baseline(y2 + 18, 13.0), "Survivors", 13.0, 600, INK)
    g.text(10, baseline(y2 + 64, 13.0), "Joiner", 13.0, 600, MUTED)

    g.rect(tx, y2, 82, 34, G1, G4, sw=1.4, rx=0)
    centred(g, tx, y2, 82, 34, "Serving", 12.2, 600, G5)
    g.rect(tx + 86, y2, 166, 34, R1, R4, sw=1.3, rx=0)
    centred(g, tx + 86, y2, 166, 34, "Wait joiner (~150 ms)", 12.0, 600, R5)
    g.rect(tx + 256, y2, 184, 34, R1, R4, sw=1.3, rx=0)
    centred(g, tx + 256, y2, 184, 34, "cuMemMap (50-205 ms)", 12.0, 600, R5)
    g.rect(tx + 444, y2, 188, 34, R1, R4, sw=1.3, rx=0)
    centred(g, tx + 444, y2, 188, 34, "Queue sync (130-390 ms)", 12.0, 600, R5)
    g.rect(tx + 636, y2, 120, 34, N1, N3, sw=1.2, rx=0)
    centred(g, tx + 636, y2, 120, 34, "Plan + copy", 12.0, 500, INK)
    g.rect(tx + 760, y2, 86, 34, G1, G4, sw=1.4, rx=0)
    centred(g, tx + 760, y2, 86, 34, "Serving", 12.2, 600, G5)

    g.rect(tx, y2 + 46, 82, 32, WHITE, N3, sw=1.2, rx=0)
    centred(g, tx, y2 + 46, 82, 32, "Ready", 11.8, 400, MUTED)
    g.rect(tx + 86, y2 + 46, 166, 32, WHITE, N4, sw=1.2, rx=0, dash=DASH)
    centred(g, tx + 86, y2 + 46, 166, 32, "Overlap prologue", 11.8, 500, INK2)
    g.arrow(tx + 252, y2 + 62, tx + 264, y2 + 37, N4, 1.4)
    g.rect(tx + 256, y2 + 46, 500, 32, WHITE, N3, sw=1.2, rx=0)
    centred(g, tx + 256, y2 + 46, 500, 32, "Collective install, request handoff, drifted EPLB weight copy", 11.8, 400, MUTED)
    g.rect(tx + 760, y2 + 46, 86, 32, G1, G4, sw=1.4, rx=0)
    centred(g, tx + 760, y2 + 46, 86, 32, "Serving", 11.8, 600, G5)

    g.line(10, 234, W - 10, 234, N2, 1.0)

    # Tier 3: NEXT STEP — TWO-PHASE SHADOW REJOIN (< 50 ms) + TRANSPORT SPLIT
    mono_caps(g, 10, 254, "3. NEXT  —  SHADOW REJOIN + STANDBY HOST BANK  (OR RDMA PG ACROSS DOMAINS)", G5)
    y3 = 278.0
    g.text(10, baseline(y3 + 18, 13.0), "Survivors", 13.0, 600, INK)
    g.text(10, baseline(y3 + 64, 13.0), "Joiner", 13.0, 600, MUTED)

    g.rect(tx, y3, 586, 34, G1, G4, sw=1.4, rx=0)
    centred(g, tx, y3, 586, 34, "Keep serving uninterrupted while joiner pre-stages", 12.8, 600, G5)
    g.rect(tx + 590, y3, 100, 34, N1, INK, sw=1.5, rx=0)
    centred(g, tx + 590, y3, 100, 34, "Flip (<50 ms)", 11.8, 600, INK)
    g.rect(tx + 694, y3, 152, 34, G1, G4, sw=1.4, rx=0)
    centred(g, tx + 694, y3, 152, 34, "Full capacity", 12.6, 600, G5)

    g.rect(tx, y3 + 46, 184, 32, WHITE, N3, sw=1.2, rx=0)
    centred(g, tx, y3 + 46, 184, 32, "Prologue (~150 ms)", 11.8, 500, INK2)
    g.rect(tx + 190, y3 + 46, 198, 32, WHITE, N3, sw=1.2, rx=0)
    centred(g, tx + 190, y3 + 46, 198, 32, "Map into inactive row", 11.8, 500, INK2)
    g.rect(tx + 394, y3 + 46, 192, 32, WHITE, N3, sw=1.2, rx=0)
    centred(g, tx + 394, y3 + 46, 192, 32, "Pre-copy drifted weights", 11.8, 500, INK2)
    g.arrow(tx + 588, y3 + 62, tx + 634, y3 + 37, G5, 1.5)
    g.rect(tx + 694, y3 + 46, 152, 32, G1, G4, sw=1.4, rx=0)
    centred(g, tx + 694, y3 + 46, 152, 32, "Serving", 12.2, 600, G5)

    # Bottom concise whiteboard questions (plain text on white)
    g.line(10, 376, W - 10, 376, N2, 1.0)
    g.text(10, baseline(402, 12.6),
           "Open questions: background cuMemMap driver locks; standby host-RAM bank; Mooncake/NIXL RDMA PG under HostExchangeGroup.",
           12.6, 500, INK2)

    return g.render()


# =============================================================================
# A2: Core Topic 2 — Disaggregated serving (End-to-end visual overview)
# =============================================================================
def svg_a2_disagg_overview() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    # Authority -> Router top feedback rail
    g.line(776, 28, 776, 54, G4, 1.5)
    g.line(76, 28, 776, 28, G4, 1.5)
    g.arrow(76, 28, 76, 70, G4, 1.6)
    g.text(426, baseline(16, 12.6), "1. Authority publishes active rank count (15/16) so router weights traffic down", 12.6, 500, G5, "middle")

    # Router
    g.rect(10, 74, 132, 168, N1, N3, sw=1.4, rx=6)
    centred_lines(g, 10, 74, 132, 168, "Router\nWeight 15/16", 14.5, 600, INK, lead=1.40, sub_col=G5, sub_size=12.5)

    # Context pool (Prefill)
    g.rect(198, 74, 164, 70, WHITE, N3, sw=1.3, rx=6)
    centred_lines(g, 198, 74, 164, 70, "Context 0\n(Prefill)", 14.0, 600, INK, lead=1.28, sub_col=MUTED, sub_size=12.0)
    g.rect(198, 172, 164, 70, WHITE, N3, sw=1.3, rx=6)
    centred_lines(g, 198, 172, 164, 70, "Context 1\n(Prefill)", 14.0, 600, INK, lead=1.28, sub_col=MUTED, sub_size=12.0)
    g.arrow(144, 124, 194, 109, N4, 1.6)
    g.arrow(144, 192, 194, 207, N4, 1.6)

    # Wide-EP Decode pool
    gx, gy, gw, gh = 592.0, 56.0, 358.0, 206.0
    g.rect(gx, gy, gw, gh, WHITE, N3, sw=1.3, rx=6)
    g.text(gx + 14, baseline(gy + 20, 12.8), "Wide-EP Decode pool  (15/16 active)", 12.8, 600, INK)

    g.rect(gx + 14, gy + 38, 156, 66, G1, G4, sw=1.4, rx=6)
    centred_lines(g, gx + 14, gy + 38, 156, 66, "Rank 0 (alive)\nReceives KV", 13.0, 600, G5, lead=1.28, sub_col=G5, sub_size=11.6)
    g.rect(gx + 186, gy + 38, 158, 66, G1, G4, sw=1.4, rx=6)
    centred_lines(g, gx + 186, gy + 38, 158, 66, "Rank 1 (alive)\nRetry target", 13.0, 600, G5, lead=1.28, sub_col=G5, sub_size=11.6)
    g.rect(gx + 14, gy + 120, 156, 68, R1, R4, sw=1.5, rx=6, dash=DASH)
    centred_lines(g, gx + 14, gy + 120, 156, 68, "Rank 2 (dead)\nNIXL transfer fails", 12.8, 600, R5, lead=1.28, sub_col=R5, sub_size=11.4)
    draw_cross(g, gx + 156, gy + 132, 4.0, R5, 1.8)
    g.rect(gx + 186, gy + 120, 158, 68, WHITE, G4, sw=1.4, rx=6, dash=DASH)
    centred_lines(g, gx + 186, gy + 120, 158, 68, "Replacement\n3. Register NIXL", 12.8, 600, G5, lead=1.28, sub_col=G5, sub_size=11.4)

    # NIXL / UCX transfer + retry
    g.arrow(364, 108, 602, 126, G5, 1.8)
    g.text(476, baseline(96, 12.6), "2. NIXL / UCX KV transfer", 12.6, 500, G5, "middle")

    g.arrow(364, 210, 602, 210, R4, 1.6, dash=DASH)
    draw_cross(g, 588, 210, 4.5, R5, 1.9)
    g.text(476, baseline(228, 12.2), "broken transfer caught", 12.2, 500, R5, "middle")

    g.line(446, 208, 446, 158, G5, 1.6)
    g.arrow(446, 158, 588, 158, G5, 1.7)
    g.text(514, baseline(144, 11.8), "retry onto survivor", 11.8, 600, G5, "middle")
    g.text(514, baseline(172, 11.2), "(or recompute)", 11.2, 400, MUTED, "middle")

    # Bottom hairline: 2 key decode-only tradeoffs
    y_div = 292.0
    g.line(10, y_div, W - 10, y_div, N2, 1.0)
    mid = W / 2.0
    g.line(mid, y_div + 14, mid, H - 8, N2, 1.2)

    mono_caps(g, 10, y_div + 26, "WHY DISAGG DECODE IS HARDER", R5)
    draw_bullet(g, 12, y_div + 60, "Decode pools run near-full KV — less HBM headroom to shrink", R4, INK, 13.6, True)
    draw_bullet(g, 12, y_div + 92, "Strict TPOT SLOs expose 0.3-1.4 s rejoin pauses directly", R4, INK2, 13.4, False)

    mono_caps(g, mid + 24, y_div + 26, "THREE HOOKS NEEDED  (DETAILS ON A9)", G5)
    draw_bullet(g, mid + 24, y_div + 60, "1. Active-rank router weights   2. KV transfer retry on dead rank", G5, INK, 13.6, True)
    draw_bullet(g, mid + 24, y_div + 92, "3. Replacement registers KvCacheTransceiverV2 before COMMITTED", G5, INK2, 13.4, False)

    return g.render()


# =============================================================================
# A3: Core Topic 3 — Runtime and backend boundary (Clean layered architecture!)
# =============================================================================
def svg_a3_runtime_boundary() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    # Top layer: Core FT Runtime (one shared box spanning full width!)
    mono_caps(g, 10, 16, "GOAL  —  KEEP FAULT TOLERANCE IN CORE RUNTIME SO NEW BACKENDS INHERIT IT CLEANLY", G5)

    g.rect(10, 38, 940, 74, G1, G4, sw=1.5, rx=6)
    g.text(480, baseline(63, 15.5), "Core FT Runtime  (model- and backend-agnostic)", 15.5, 600, G5, "middle")
    g.text(480, baseline(89, 13.0),
           "Authority + wait-for graph    |    Step-lease + abort/recompute    |    VMM spare-slot backing    |    HostExchangeGroup",
           13.0, 500, INK2, "middle")

    # 3 clean vertical contract arrows dropping into the 3 backend pillars
    cx_list = [164.0, 480.0, 796.0]
    for cx in cx_list:
        g.arrow(cx, 114, cx, 156, G4, 1.8)

    # Clean hairline divider line at contract boundary
    g.line(10, 140, W - 10, 140, N2, 1.0, dash=DASH)
    g.text(12, baseline(130, 11.2), "CONTRACT BOUNDARY", 11.2, 600, MUTED, mono=True)

    # 3 Pillars below (pure typography + minimal architectural icon per pillar, separated by vertical hairlines!)
    g.line(322, 162, 322, 366, N2, 1.2)
    g.line(638, 162, 638, 366, N2, 1.2)

    pillars = [
        (10, 296, "1. COMM CONTRACT", "A5, A6",
         "All-to-all & TP all-reduce",
         [
             ("*active_rank_mask device ptr", INK, True),
             ("Bounded clock64() abort poll", INK, True),
             ("Late-write fence (VMM or rkey)", G5, True),
             ("DeepEP, NVSHMEM, NCCL, NIXL", MUTED, False),
         ]),
        (338, 286, "2. COMPUTE CONTRACT", "A4",
         "MoE GEMM kernels",
         [
             ("Fixed VA with unbacked spares", INK, True),
             ("Autotune active slots only", G5, True),
             ("Active-only workspaces", G5, True),
             ("TRTLLM-Gen, DeepGEMM, MegaMoE", MUTED, False),
         ]),
        (654, 296, "3. STATE CONTRACT", "A7, A8",
         "Step rollback on abort",
         [
             ("KV cache: rewind ptr (done)", G5, True),
             ("Speculative: rollback draft KV", INK, True),
             ("Mamba: double-buffer / replay", R5, True),
             ("Eagle, draft models, SSMs", MUTED, False),
         ]),
    ]

    for x0, pw, tag, ref, sub, items in pillars:
        mono_caps(g, x0, 174, tag, G5, 12.0)
        mono_caps(g, x0 + pw, 174, ref, MUTED, 11.2, anchor="end")
        g.text(x0, baseline(202, 15.0), sub, 15.0, 600, INK)
        g.line(x0, 218, x0 + pw, 218, INK, 1.2)
        by = 248.0
        for txt, col, bold in items:
            dot = G5 if col == G5 else (R4 if col == R5 else (INK if bold else N4))
            draw_bullet(g, x0, by, txt, dot, col, 13.2, bold)
            by += 32.0

    # Bottom honest question line
    g.line(10, 376, W - 10, 376, N2, 1.0)
    g.text(10, baseline(402, 13.2),
           "Key team question: enforce one lightweight pre-merge FT conformance test per backend, or restrict FT to flagship serving stacks?",
           13.2, 500, INK)

    return g.render()


# =============================================================================
# A4: Next step 1 — MoE compute backends
# =============================================================================
def svg_a4_moe_compute() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    mono_caps(g, 10, 18, "ONE INVARIANT  —  FIXED VIRTUAL ADDRESS SPACE WITH UNBACKED SPARE SLOTS", INK)

    y_va = 48.0
    for i in range(5):
        x = 10 + i * 102
        g.rect(x, y_va, 96, 48, G1, G4, sw=1.4, rx=0)
        centred(g, x, y_va, 96, 48, f"Slot {i}", 13.5, 600, G5)
    g.text(262, baseline(y_va + 68, 12.8), "Active slots  0..k-1  (backed HBM)", 12.8, 600, G5, "middle")

    for i in range(3):
        x = 548 + i * 136
        g.rect(x, y_va, 128, 48, WHITE, R4, sw=1.5, rx=14, dash=DASH)
        centred(g, x, y_va, 128, 48, f"Spare {i}", 13.2, 500, R5)
    g.text(748, baseline(y_va + 68, 12.8), "Spare slots  k..S-1  (unbacked VA until failover)", 12.8, 600, R5, "middle")

    g.line(548, y_va + 84, 948, y_va + 84, R4, 1.3)
    g.arrow(748, y_va + 84, 748, 152, R4, 1.6)

    top_y = 166.0
    col_xs = [10.0, 174.0, 560.0]
    for hdr, x in zip(["Backend", "Why unbacked spares break today", "Required change"], col_xs):
        mono_caps(g, x, top_y, hdr.upper(), MUTED, 11.8)
    g.line(10, top_y + 18, W - 10, top_y + 18, INK, 1.4)

    rows = [
        ("TRTLLM-Gen", "Autotuner profiles all S local slots at init\nTouches unbacked spare VAs and page-faults",
         "Restrict tactic profiling to active slots 0..k-1\nSkip spares until backed", G5),
        ("DeepGEMM", "Workspace sizing uses total local slots S\nWastes HBM or breaks CUDA-graph addresses",
         "Size workspaces to active slots only\nKeep base pointers graph-stable", G5),
        ("MegaMoE", "Persistent kernel fuses dispatch + GEMM + combine\nNo host boundary between comm and compute",
         "Wire active_rank_mask, clock64() abort,\nand fence inside the fused kernel", R5),
    ]
    row_h = 76.0
    y = top_y + 18 + row_h / 2.0
    for i, (name, why, fix, fcol) in enumerate(rows):
        g.text(col_xs[0], baseline(y - 6, 15.2), name, 15.2, 600, INK)
        w1, w2 = why.split("\n")
        g.text(col_xs[1], baseline(y - 9, 13.5), w1, 13.5, 500, INK2)
        g.text(col_xs[1], baseline(y + 13, 12.5), w2, 12.5, 400, MUTED)
        f1, f2 = fix.split("\n")
        g.text(col_xs[2], baseline(y - 9, 13.5), f1, 13.5, 600, fcol)
        g.text(col_xs[2], baseline(y + 13, 12.5), f2, 12.5, 400, MUTED)
        if i < len(rows) - 1:
            g.line(10, y + row_h / 2.0, W - 10, y + row_h / 2.0, N2, 1.0)
        y += row_h

    return g.render()


# =============================================================================
# A5: Next step 2 — MoE all-to-all backends
# =============================================================================
def svg_a5_moe_alltoall() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    mono_caps(g, 10, 18, "THREE-PART KERNEL CONTRACT FOR EVERY MOE ALL-TO-ALL BACKEND", G5)
    g.line(10, 34, W - 10, 34, N2, 1.0)

    c_segs = [
        (10, 290, "1. Read *active_rank_mask\nGraph-stable device pointer"),
        (334, 290, "2. Poll clock64() abort\nBounded wait on peer timeout"),
        (658, 292, "3. Fence dead-rank writes\nBefore buffers are reused"),
    ]
    for i, (x, w, lbl) in enumerate(c_segs):
        g.rect(x, 52, w, 54, G1, G4, sw=1.4, rx=0)
        centred_lines(g, x, 52, w, 54, lbl, 13.2, 600, G5, lead=1.32, sub_col=INK2, sub_size=11.8)
        if i < 2:
            g.arrow(x + w + 4, 79, c_segs[i + 1][0] - 4, 79, G4, 1.6)

    y_split = 136.0
    g.line(10, y_split, W - 10, y_split, N2, 1.0)
    mid = W / 2.0
    g.line(mid, y_split + 14, mid, 368, N2, 1.2)

    lx0 = 10.0
    mono_caps(g, lx0, y_split + 26, "SINGLE NVLINK DOMAIN  —  VMM PAGE REMAP", INK)
    g.text(lx0, baseline(y_split + 48, 12.6), "NVLinkOneSided (done), DeepEP intranode, NVSHMEM", 12.6, 500, MUTED)

    g.rect(lx0, 212, 136, 98, WHITE, INK, sw=1.4, rx=0)
    centred_lines(g, lx0, 212, 136, 98, "Fixed VA\n(CUDA graph\npointer)", 13.0, 600, INK, lead=1.28, sub_col=MUTED, sub_size=11.5)

    g.rect(lx0 + 206, 212, 234, 42, R1, R4, sw=1.3, rx=0, dash=DASH)
    centred(g, lx0 + 206, 212, 234, 42, "Old HBM page (unmapped)", 12.2, 500, R5)
    g.line(lx0 + 138, 240, lx0 + 202, 233, R4, 1.4, dash=DASH)
    draw_cross(g, lx0 + 170, 236, 4.2, R5, 1.8)

    g.rect(lx0 + 206, 268, 234, 42, G1, G4, sw=1.4, rx=0)
    centred(g, lx0 + 206, 268, 234, 42, "Fresh HBM page (remapped)", 12.4, 600, G5)
    g.arrow(lx0 + 138, 282, lx0 + 202, 289, G5, 1.7)

    g.text(lx0, baseline(338, 12.8), "Late writes from wedged rank fault on old page; graphs survive.", 12.8, 400, INK2)

    rx0 = mid + 24.0
    mono_caps(g, rx0, y_split + 26, "MULTI-DOMAIN RDMA / IB  —  RKEY REVOCATION", INK)
    g.text(rx0, baseline(y_split + 48, 12.6), "DeepEP internode, NCCL, NIXL EP", 12.6, 500, MUTED)

    g.rect(rx0, 212, 136, 98, WHITE, INK, sw=1.4, rx=0)
    centred_lines(g, rx0, 212, 136, 98, "Local buffer\n(MR / NIC)", 13.0, 600, INK, lead=1.28, sub_col=MUTED, sub_size=11.5)

    g.rect(rx0 + 206, 212, 238, 42, R1, R4, sw=1.3, rx=0, dash=DASH)
    centred(g, rx0 + 206, 212, 238, 42, "Dead peer QP + old rkey", 12.2, 500, R5)
    g.line(rx0 + 204, 233, rx0 + 140, 240, R4, 1.4, dash=DASH)
    draw_cross(g, rx0 + 172, 236, 4.2, R5, 1.8)

    g.rect(rx0 + 206, 268, 238, 42, G1, G4, sw=1.4, rx=0)
    centred(g, rx0 + 206, 268, 238, 42, "Active peer QPs + new rkey", 12.4, 600, G5)
    g.arrow(rx0 + 204, 289, rx0 + 140, 282, G5, 1.7)

    g.text(rx0, baseline(338, 12.8), "NIC drops late RDMA writes with revoked rkey; no VMM remap.", 12.8, 400, INK2)

    g.line(10, 374, W - 10, 374, N2, 1.0)
    draw_bullet(g, 12, 400, "Tradeoff: multi-backend FT creates a permanent CI matrix unless we enforce one shared FT conformance test.", R4, R5, 13.2, True)

    return g.render()


# =============================================================================
# A6: Next step 3 — Attention TP
# =============================================================================
def svg_a6_attention_tp() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    mid = W / 2.0
    g.line(mid, 10, mid, 254, N2, 1.2)

    lx0, lw = 10.0, mid - 30.0
    rx0, rw = mid + 20.0, W - mid - 30.0

    mono_caps(g, lx0, 20, "TP GROUP 0  —  HEALTHY", G5)
    g.line(lx0, 36, lx0 + lw, 36, G4, 1.3)

    nw = 96.0
    sp = (lw - 4 * nw) / 3.0
    y_rk = 82.0
    h_rk = 58.0
    for i in range(4):
        x = lx0 + i * (nw + sp)
        g.rect(x, y_rk, nw, h_rk, G1, G4, sw=1.4, rx=6)
        centred(g, x, y_rk, nw, h_rk, f"Rank {i}", 14.5, 600, G5)

    by = y_rk + h_rk + 36.0
    c0 = lx0 + nw / 2.0
    c3 = lx0 + 3 * (nw + sp) + nw / 2.0
    g.line(c0, by, c3, by, G4, 1.8)
    for i in range(4):
        cx = lx0 + i * (nw + sp) + nw / 2.0
        g.arrow(cx, by, cx, y_rk + h_rk + 4, G4, 1.6)
    g.text(lx0 + lw / 2.0, baseline(by + 22, 13.5), "TP all-reduce (active)", 13.5, 500, G5, "middle")

    mono_caps(g, rx0, 20, "TP GROUP 1  —  1 DEAD GPU", R5)
    g.line(rx0, 36, rx0 + rw, 36, R4, 1.3)

    for i in range(4):
        x = rx0 + i * (nw + sp)
        if i == 2:
            g.rect(x, y_rk, nw, h_rk, R1, R4, sw=1.5, rx=6, dash=DASH)
            centred_lines(g, x, y_rk, nw, h_rk, f"Rank {4+i}\nCrashed", 14.0, 600, R5, lead=1.22, sub_col=R5, sub_size=12.0)
        else:
            g.rect(x, y_rk, nw, h_rk, WHITE, N3, sw=1.3, rx=6)
            centred_lines(g, x, y_rk, nw, h_rk, f"Rank {4+i}\nNo attn", 14.0, 500, MUTED, lead=1.22, sub_col=MUTED, sub_size=11.8)

    rc0 = rx0 + nw / 2.0
    rc3 = rx0 + 3 * (nw + sp) + nw / 2.0
    g.line(rc0, by, rc3, by, R4, 1.6, dash=DASH)
    for i in range(4):
        cx = rx0 + i * (nw + sp) + nw / 2.0
        if i == 2:
            draw_cross(g, cx, by - 16, 5.0, R5, 1.8)
        else:
            g.line(cx, by, cx, y_rk + h_rk + 4, N4, 1.4, dash=DASH)
    g.text(rx0 + rw / 2.0, baseline(by + 22, 13.5), "Attention shard invalidated across whole group", 13.5, 500, R5, "middle")

    y_div = 278.0
    g.line(10, y_div, W - 10, y_div, N2, 1.0)
    draw_bullet(g, 12, y_div + 34, "TP all-reduce needs bounded abort polling and a TP-group mask", INK, INK, 15.0, True)
    draw_bullet(g, 12, y_div + 72, "Blast radius scales by TP size: 1 dead GPU removes 4 GPUs of attention at TP4", R4, R5, 15.0, True)
    draw_bullet(g, 12, y_div + 110, "Open design choice: keep healthy TP peers holding MoE weights, or park the group until rejoin", N4, INK2, 14.5, False)

    return g.render()


# =============================================================================
# A7: Next step 4 — Any speculative decoding (Dedicated visual step diagram!)
# =============================================================================
def svg_a7_speculative() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    # Top: Visual timeline of one speculative step (Draft -> Target verify -> accept_step)
    mono_caps(g, 10, 18, "WHY SPECULATIVE DECODING NEEDS EXTRA ROLLBACK  —  MUTABLE DRAFTER STATE", INK)
    g.line(10, 34, W - 10, 34, N2, 1.0)

    y_s = 60.0
    # 3 step stages
    g.rect(10, y_s, 250, 56, WHITE, INK, sw=1.4, rx=6)
    centred_lines(g, 10, y_s, 250, 56, "1. Drafter forward\nWrites draft KV + tree", 13.2, 600, INK, lead=1.30, sub_col=MUTED, sub_size=11.8)

    g.arrow(264, y_s + 28, 304, y_s + 28, N4, 1.6)

    g.rect(308, y_s, 274, 56, R1, R4, sw=1.4, rx=6, dash=DASH)
    centred_lines(g, 308, y_s, 274, 56, "2. Target Wide-EP verify\nAborts mid-step on peer crash", 13.2, 600, R5, lead=1.30, sub_col=R5, sub_size=11.8)

    g.arrow(586, y_s + 28, 626, y_s + 28, R4, 1.6)

    g.rect(630, y_s, 320, 56, G1, G4, sw=1.5, rx=6)
    centred_lines(g, 630, y_s, 320, 56, "3. accept_step (abort path)\nRewind target KV + rollback drafter", 13.2, 600, G5, lead=1.30, sub_col=G5, sub_size=11.8)

    # Middle: Side-by-side memory comparison (MTP today vs Eagle / standalone drafters)
    y_m = 156.0
    g.line(10, y_m, W - 10, y_m, N2, 1.0)
    mid = W / 2.0
    g.line(mid, y_m + 14, mid, 356, N2, 1.2)

    # Left: MTP (done)
    lx0 = 10.0
    mono_caps(g, lx0, y_m + 26, "MTP  —  WORKS TODAY", G5)
    for i in range(3):
        bx = lx0 + i * 74
        g.rect(bx, y_m + 54, 68, 38, G1, G4, sw=1.3, rx=0)
        centred(g, bx, y_m + 54, 68, 38, f"KV {i}", 12.4, 600, G5)
    g.rect(lx0 + 222, y_m + 54, 108, 38, R1, R4, sw=1.3, rx=0, dash=DASH)
    centred(g, lx0 + 222, y_m + 54, 108, 38, "Aborted", 12.2, 500, R5)
    g.line(lx0 + 276, y_m + 108, lx0 + 216, y_m + 108, G5, 1.6)
    g.arrow(lx0 + 216, y_m + 108, lx0 + 216, y_m + 95, G5, 1.6)
    g.text(lx0 + 284, baseline(y_m + 108, 11.8), "rewind ptr", 11.8, 600, G5)

    draw_bullet(g, lx0, y_m + 146, "MTP heads share target's append-only KV", G5, INK, 13.6, True)
    draw_bullet(g, lx0, y_m + 178, "No separate mutable draft KV to unwind", N4, MUTED, 13.0, False)

    # Right: Eagle / standalone drafters (next)
    rx0 = mid + 24.0
    mono_caps(g, rx0, y_m + 26, "EAGLE & STANDALONE DRAFTERS  —  NEXT", INK)
    g.rect(rx0, y_m + 54, 136, 38, WHITE, INK, sw=1.4, rx=0)
    centred(g, rx0, y_m + 54, 136, 38, "Draft KV cache", 12.2, 600, INK)
    g.rect(rx0 + 150, y_m + 54, 146, 38, WHITE, INK, sw=1.4, rx=0, dash=DASH)
    centred(g, rx0 + 150, y_m + 54, 146, 38, "Hidden / tree buf", 12.2, 600, INK)
    g.rect(rx0 + 310, y_m + 54, 132, 38, R1, R4, sw=1.3, rx=0, dash=DASH)
    centred(g, rx0 + 310, y_m + 54, 132, 38, "Draft tokens", 12.2, 500, R5)

    draw_bullet(g, rx0, y_m + 146, "Must snapshot & restore draft KV cursor + hidden cache", INK, INK, 13.6, True)
    draw_bullet(g, rx0, y_m + 178, "Discard uncommitted draft tokens on abort before replay", N4, MUTED, 13.0, False)

    # Bottom clean note
    g.line(10, 372, W - 10, 372, N2, 1.0)
    g.text(10, baseline(398, 13.2),
           "Clean hook: give every spec-decoding manager a rollback_step(aborted_reqs) method called from the same abort path.",
           13.2, 500, G5)

    return g.render()


# =============================================================================
# A8: Next step 5 — Linear attention and Mamba (Dedicated visual diagram!)
# =============================================================================
def svg_a8_mamba() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    # Top: Why Mamba / linear attention cannot simply rewind a pointer
    mono_caps(g, 10, 18, "THE PROBLEM  —  FIXED-SIZE RECURRENT STATE IS OVERWRITTEN IN PLACE", R5)
    g.line(10, 34, W - 10, 34, N2, 1.0)

    y1 = 58.0
    g.rect(10, y1, 210, 52, G1, G4, sw=1.4, rx=0)
    centred_lines(g, 10, y1, 210, 52, "Before step t\nState S(t-1)  (valid)", 13.0, 600, G5, sub_col=G5, sub_size=11.6)

    g.arrow(226, y1 + 26, 286, y1 + 26, R4, 1.6)
    g.text(256, baseline(y1 + 10, 11.5), "step t", 11.5, 500, MUTED, "middle")

    g.rect(292, y1, 290, 52, R1, R4, sw=1.5, rx=0)
    centred_lines(g, 292, y1, 290, 52, "Same HBM slot overwritten with S(t)\nMoE all-to-all aborts mid-step!", 13.0, 600, R5, sub_col=R5, sub_size=11.6)

    g.arrow(588, y1 + 26, 648, y1 + 26, R4, 1.6, dash=DASH)
    draw_cross(g, 618, y1 + 26, 5.0, R5, 1.9)

    g.rect(654, y1, 296, 52, WHITE, R4, sw=1.4, rx=0, dash=DASH)
    centred_lines(g, 654, y1, 296, 52, "Cannot rewind cursor\nOld S(t-1) is already destroyed", 13.0, 600, R5, sub_col=MUTED, sub_size=11.6)

    # Bottom: Two architectural options side-by-side (clean visual diagrams!)
    y2 = 148.0
    g.line(10, y2, W - 10, y2, N2, 1.0)
    mid = W / 2.0
    g.line(mid, y2 + 14, mid, 364, N2, 1.2)

    # Option A: Double-buffered shadow state
    lx0 = 10.0
    mono_caps(g, lx0, y2 + 26, "OPTION A  —  DOUBLE-BUFFERED STATE", INK)
    g.rect(lx0, y2 + 52, 194, 48, G1, G4, sw=1.4, rx=0)
    centred_lines(g, lx0, y2 + 52, 194, 48, "Read buf: S(t-1)\n(preserved on abort)", 12.4, 600, G5, sub_col=G5, sub_size=11.2)
    g.arrow(lx0 + 198, y2 + 76, lx0 + 236, y2 + 76, N4, 1.5)
    g.rect(lx0 + 240, y2 + 52, 198, 48, WHITE, INK, sw=1.4, rx=0, dash=DASH)
    centred_lines(g, lx0 + 240, y2 + 52, 198, 48, "Write buf: S(t)\n(flip ptr on commit)", 12.4, 600, INK, sub_col=MUTED, sub_size=11.2)

    draw_bullet(g, lx0, y2 + 136, "Exact instant rollback (0 recompute tokens)", G5, INK, 13.6, True)
    draw_bullet(g, lx0, y2 + 168, "Tradeoff: 2x recurrent state HBM (multi-GB)", R4, R5, 13.6, True)
    draw_bullet(g, lx0, y2 + 198, "Needs kernels to take separate in/out state ptrs", N4, MUTED, 12.8, False)

    # Option B: Periodic checkpoint + replay
    rx0 = mid + 24.0
    mono_caps(g, rx0, y2 + 26, "OPTION B  —  CHECKPOINT + REPLAY", INK)
    g.rect(rx0, y2 + 52, 154, 48, N1, N3, sw=1.3, rx=0)
    centred_lines(g, rx0, y2 + 52, 154, 48, "Host RAM ckpt\n(every K steps)", 12.4, 600, INK, sub_col=MUTED, sub_size=11.2)
    g.arrow(rx0 + 158, y2 + 76, rx0 + 198, y2 + 76, G5, 1.6)
    g.rect(rx0 + 202, y2 + 52, 236, 48, WHITE, G4, sw=1.4, rx=0)
    centred_lines(g, rx0 + 202, y2 + 52, 236, 48, "Reload ckpt + replay <= K\ntokens on abort", 12.4, 600, G5, sub_col=MUTED, sub_size=11.2)

    draw_bullet(g, rx0, y2 + 136, "Zero extra HBM during healthy serving", G5, INK, 13.6, True)
    draw_bullet(g, rx0, y2 + 168, "Tradeoff: K-step recompute latency on failover", R4, R5, 13.6, True)
    draw_bullet(g, rx0, y2 + 198, "Or handle hybrid/Mamba failover at router level", N4, MUTED, 12.8, False)

    g.line(10, 374, W - 10, 374, N2, 1.0)
    g.text(10, baseline(400, 13.2),
           "Same mechanism applies to any in-place recurrent layer (Mamba / Mamba-2, GDN, DeltaNet, RWKV, sliding-window buffers).",
           13.2, 500, INK2)

    return g.render()


# =============================================================================
# A9: Next step 6 — Disaggregated serving (Rejoin handshake + HBM/TPOT details)
# =============================================================================
def svg_a9_disagg_rejoin() -> str:
    W, H = 960.0, 420.0
    g = Svg(W, H)

    mono_caps(g, 10, 18, "PRE-COMMIT NIXL HANDSHAKE  —  CONTEXT MUST KNOW NEW ENDPOINTS BEFORE COMMITTED", G5)
    g.line(10, 34, W - 10, 34, N2, 1.0)

    lanes = [
        ("Replacement", 72.0, INK),
        ("Authority", 122.0, G5),
        ("Context pool", 172.0, INK2),
        ("Router", 222.0, MUTED),
    ]
    tx0 = 136.0
    for name, ly, col in lanes:
        g.text(10, baseline(ly, 13.2), name, 13.2, 600 if col != MUTED else 500, col)
        g.line(tx0, ly, W - 10, ly, N2, 1.0)

    g.rect(tx0 + 12, 54, 210, 36, WHITE, N3, sw=1.3, rx=0)
    centred(g, tx0 + 12, 54, 210, 36, "1. Init KvCacheTransceiverV2", 12.2, 500, INK)
    g.arrow(tx0 + 224, 84, tx0 + 258, 106, N4, 1.5)

    g.rect(tx0 + 256, 104, 224, 36, N1, INK, sw=1.3, rx=0)
    centred(g, tx0 + 256, 104, 224, 36, "2. Broadcast NIXL metadata", 12.2, 600, INK)
    g.arrow(tx0 + 482, 132, tx0 + 510, 156, N4, 1.5)

    g.rect(tx0 + 506, 154, 194, 36, WHITE, G4, sw=1.4, rx=0)
    centred(g, tx0 + 506, 154, 194, 36, "3. Register agent + ACK", 12.2, 600, G5)
    g.arrow(tx0 + 700, 154, tx0 + 724, 136, G5, 1.6)

    g.rect(tx0 + 716, 104, 100, 36, G1, G4, sw=1.5, rx=0)
    centred(g, tx0 + 716, 104, 100, 36, "COMMIT", 12.2, 600, G5)
    g.arrow(tx0 + 766, 142, tx0 + 766, 202, G5, 1.6)
    g.rect(tx0 + 712, 204, 108, 36, G1, G4, sw=1.4, rx=0)
    centred(g, tx0 + 712, 204, 108, 36, "4. Weight 16/16", 12.0, 600, G5)

    y_div = 266.0
    g.line(10, y_div, W - 10, y_div, N2, 1.0)
    mid = W / 2.0
    g.line(mid, y_div + 14, mid, H - 8, N2, 1.2)

    mono_caps(g, 10, y_div + 28, "TRADEOFF 1  —  DECODE-ONLY HBM HEADROOM", R5)
    draw_bullet(g, 12, y_div + 62, "Decode pools run near-full KV cache (unlike aggregated serving)", R4, INK, 13.8, True)
    draw_bullet(g, 12, y_div + 94, "Shrinking KV to back VMM expert spares risks evicting live KV", R4, INK2, 13.4, False)
    draw_bullet(g, 12, y_div + 126, "Options: small reserved HBM buffer, or spill KV blocks to host RAM", N4, MUTED, 13.0, False)

    rx = mid + 24.0
    mono_caps(g, rx, y_div + 28, "TRADEOFF 2  —  STRICT TPOT SLOs", R5)
    draw_bullet(g, rx, y_div + 62, "Every decode step is visible to users as inter-token latency", R4, INK, 13.8, True)
    draw_bullet(g, rx, y_div + 94, "Today's 0.3-1.4 s rejoin pause creates a visible TPOT spike", R4, INK2, 13.4, False)
    draw_bullet(g, rx, y_div + 126, "Makes two-phase shadow rejoin (A1) a prerequisite for disagg", G5, G5, 13.0, True)

    return g.render()


SLIDES = [
    ("section", "Future work", None, [
        "Whiteboarding appendix: 3 core visual discussion slides (A1 host communication, A2 disaggregated serving, A3 runtime/backend boundary) followed by one dedicated diagram per Next Steps item (A4-A9).",
    ]),
    ("diagram", "Host communication reconstruction", svg_a1_host_comm, [
        "Core Topic 1 (Chien-Chun's entry point): why rebuilding the host-side communication group disrupts surviving ranks, and how to fix it.",
        "On failover, survivors stop up to 1 round apart, run _finish_round() to reconcile skew, and run a synchronous collective VMM remap (cuMemMap) to fence late writes from a wedged rank.",
        "On rejoin, nobody died, yet survivors still stop 0.3 to 1.4 s (~150 ms waiting on joiner prologue, 50-205 ms cuMemMap, 130-390 ms queue sync) because rejoin reuses the stop-the-world failover path.",
        "Fixes: (1) two-phase shadow rejoin (< 50 ms cutover, verifying whether background cuMemMap contends on CUDA driver locks); (2) pre-mapped standby host-NUMA bank + peer pull; (3) plug a Mooncake/NIXL-style RDMA PG underneath HostExchangeGroup for multi-domain clusters.",
    ]),
    ("diagram", "Disaggregated serving", svg_a2_disagg_overview, [
        "Core Topic 2: how Wide-EP fault tolerance plugs into disaggregated serving (Context -> Wide-EP Decode).",
        "Context (prefill) failures are stateless and easy (router replays prompt). Wide-EP Decode holds long-lived KV and sharded MoE weights.",
        "Three hooks: (1) authority publishes active rank count (15/16) so router weights traffic down; (2) Context catches failed NIXL/UCX KV transfers to a dead decode rank and retries onto a survivor (or recomputes); (3) replacement registers KvCacheTransceiverV2 before COMMITTED (details on A9).",
        "Two honest decode-only constraints: near-full KV leaves tight HBM shrink headroom for VMM spares, and strict TPOT SLOs amplify 0.3-1.4 s rejoin pauses.",
    ]),
    ("diagram", "Runtime and backend boundary", svg_a3_runtime_boundary, [
        "Core Topic 3: how to keep fault tolerance inside Core Runtime so every new kernel and model inherits it cleanly instead of re-implementing FT.",
        "Core FT Runtime owns Authority + wait-for graph, step-lease + abort/recompute, VMM spare-slot backing, and HostExchangeGroup.",
        "Backends implement only 3 narrow contracts: (1) Comm: *active_rank_mask, clock64() abort, fence; (2) Compute: active-only tuning/workspaces over unbacked spare VAs; (3) State: step rollback on abort.",
        "Open question for the room: enforce one lightweight pre-merge FT conformance test per backend, or keep FT scoped to flagship serving stacks?",
    ]),
    ("diagram", "Next step: MoE compute backends", svg_a4_moe_compute, [
        "Jump-to reference for Next Steps row 1 (More MoE compute backends).",
        "Fixed VA space with unbacked spare slots k..S-1: TRTLLM-Gen needs active-slot-only autotuning; DeepGEMM needs active-only workspace sizing with graph-stable base pointers; MegaMoE fuses dispatch+GEMM+combine so mask, abort, and fence must live inside the persistent kernel.",
    ]),
    ("diagram", "Next step: MoE all-to-all backends", svg_a5_moe_alltoall, [
        "Jump-to reference for Next Steps row 2 (More MoE all-to-all backends).",
        "Same 3-part kernel contract (*active_rank_mask, clock64() abort poll, late-write fence). Inside one NVLink domain (NVLinkOneSided done, DeepEP intranode, NVSHMEM), fence via VMM remap at fixed VA. Across RDMA/IB (DeepEP internode, NCCL, NIXL EP), fence via RDMA rkey revocation + QP teardown.",
    ]),
    ("diagram", "Next step: Attention TP", svg_a6_attention_tp, [
        "Jump-to reference for Next Steps row 3 (Attention TP).",
        "One dead GPU invalidates attention across its entire TP group (4 GPUs at TP4). TP all-reduce needs abort polling and a TP-group mask. Open choice: keep healthy TP peers holding MoE weights, or park the TP group until replacement rejoins.",
    ]),
    ("diagram", "Next step: Any speculative decoding", svg_a7_speculative, [
        "Jump-to reference for Next Steps row 4 (Any speculative decoding).",
        "MTP works today because MTP heads share the target's append-only KV cache. Eagle and standalone drafters mutate separate draft KV caches and tree/hidden buffers mid-step, so every spec-decoding manager needs a rollback_step(aborted_reqs) hook invoked from accept_step's abort path.",
    ]),
    ("diagram", "Next step: Linear attention and Mamba", svg_a8_mamba, [
        "Jump-to reference for Next Steps row 5 (Linear attention and Mamba).",
        "Fixed-size recurrent state S is overwritten in place during a forward step, so aborting mid-step destroys S_{t-1} and cannot be rewound like append-only KV.",
        "Two options: (A) double-buffered shadow state (instant rollback, but 2x recurrent state HBM = multi-GB at high concurrency and separate in/out pointers in kernels); (B) periodic host-RAM checkpoint every K steps + replay up to K tokens on failover (0 HBM overhead, longer abort latency) — or handle hybrid/Mamba failover at the router level.",
    ]),
    ("diagram", "Next step: Disaggregated serving — rejoin and HBM limits", svg_a9_disagg_rejoin, [
        "Jump-to reference for Next Steps row 6 (Disaggregated serving deep dive).",
        "Exact 4-step pre-COMMITTED NIXL handshake between Replacement, Authority, Context pool, and Router, plus the two decode-only tradeoffs: near-full KV cache HBM headroom and strict TPOT SLO sensitivity to rejoin pauses.",
    ]),
]


def render_preview(kind, title, diag_img, x_in, y_in, w_in, h_in, out_png: Path, app_num=None):
    SW, SH = 2000, 1125
    scale = SW / build.SLIDE_W
    prev = Image.new("RGB", (SW, SH), (255, 255, 255))
    pd = ImageDraw.Draw(prev)
    if kind == "section":
        f_sec = ImageFont.truetype(str(FONTS_DIR / "NVIDIASans-Medium.ttf"), int(round(120 * scale / 72)))
        pd.rectangle([int(build.MARGIN_X * scale), int(8.8 * scale),
                      int((build.MARGIN_X + 3.2) * scale), int(9.05 * scale)],
                     fill=(118, 185, 0))
        pd.text((int(build.MARGIN_X * scale), int(9.7 * scale)), title,
                font=f_sec, fill=(24, 24, 27), anchor="lt")
    else:
        f_title = ImageFont.truetype(str(FONTS_DIR / "NVIDIASans-Regular.ttf"), int(round(78 * scale / 72)))
        pd.text((int(build.MARGIN_X * scale), int(1.7 * scale)), title,
                font=f_title, fill=(24, 24, 27), anchor="lt")
        if app_num is not None:
            f_num = ImageFont.truetype(str(FONTS_DIR / "RobotoMono-Regular.ttf"), int(round(32 * scale / 72)))
            pd.text((int((build.SLIDE_W - build.MARGIN_X) * scale), int(1.1 * scale)),
                    f"A{app_num}", font=f_num, fill=(161, 161, 170), anchor="rt")
        dw_px = int(round(w_in * scale))
        dh_px = int(round(h_in * scale))
        prev.paste(diag_img.resize((dw_px, dh_px), Image.Resampling.LANCZOS),
                   (int(round(x_in * scale)), int(round(y_in * scale))))
    prev.save(out_png)
    return prev


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build.CACHE.mkdir(parents=True, exist_ok=True)

    d = build.Deck()
    previews = []
    app_num = 0

    for idx, (kind, title, svg_fn, notes) in enumerate(SLIDES, start=1):
        out_png = OUT_DIR / f"future_work_s{idx:02d}.png"
        if kind == "section":
            d.section(title, notes, start_appendix=True)
            img = render_preview(kind, title, None, 0, 0, 0, 0, out_png)
        else:
            app_num += 1
            svg = svg_fn()
            diag_png = build.CACHE / f"future_work_s{idx:02d}_svg.png"
            build.svg_to_png(svg, diag_png, zoom=6)
            diag_img = Image.open(diag_png)

            s = d.blank()
            build.text_box(s, build.MARGIN_X, build.TITLE_Y, build.CONTENT_W,
                           build.TITLE_H, [title], 78)
            w_in = build.CONTENT_W
            h_in = w_in * diag_img.height / diag_img.width
            max_h = build.BODY_BOTTOM - build.BODY_TOP
            if h_in > max_h:
                h_in = max_h
                w_in = h_in * diag_img.width / diag_img.height
            x_in = (build.SLIDE_W - w_in) / 2.0
            y_in = build.Deck.body_y(h_in, title=True)

            s.shapes.add_picture(str(diag_png), Inches(x_in), Inches(y_in),
                                 width=Inches(w_in), height=Inches(h_in))
            build.set_notes(s, notes)
            img = render_preview(kind, title, diag_img, x_in, y_in, w_in, h_in, out_png, app_num=app_num)
        previews.append((idx, title, img))
        print(f"rendered slide {idx:02d}: {title} -> {out_png}")

    out_pptx = OUT_DIR / "future_work_appendix.pptx"
    d.prs.save(str(out_pptx))
    print(f"wrote {out_pptx} ({len(SLIDES)} slides)")

    cols, rows = 4, 3
    tw, th = 720, 405
    pad = 16
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (242, 242, 245))
    for i, (idx, title, img) in enumerate(previews):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + pad)
        thumb = img.resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y))
    sheet_path = OUT_DIR / "future_work_contact_sheet.png"
    sheet.save(sheet_path)
    print(f"wrote {sheet_path}")


if __name__ == "__main__":
    main()
