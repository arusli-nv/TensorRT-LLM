# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra-clean minimalist slide SVGs in NVIDIA Sans + Roboto Mono.

Matches the original presentation's aesthetic: pure white canvas, zero outer box walls,
zero bottom prose captions, big readable labels, hairline dividers, green=restored/prod,
red=fault/blocker, zinc grays for everything else.
"""
from xml.sax.saxutils import escape

FONT = "NVIDIA Sans"
MONO = "Roboto Mono"

WHITE = "#FFFFFF"
INK = "#18181B"
INK2 = "#3F3F46"
MUTED = "#71717A"
RULE = "#E4E4E7"
SURFACE = "#FAFAFA"
N2 = "#D4D4D8"
N3 = "#A1A1AA"
N4 = "#52525B"
G1 = "#EEF7EB"
G4 = "#2F7D18"
G5 = "#1E5610"
R1 = "#FDF0F0"
R4 = "#C82829"
R5 = "#991B1B"
DASH = "5,4"


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.el = [f'<rect width="{w}" height="{h}" fill="{WHITE}"/>']
        self.markers = set()

    def _m(self, col):
        mid = "a_" + col.lstrip("#")
        if mid not in self.markers:
            self.markers.add(mid)
        return mid

    def rect(self, x, y, w, h, fill=WHITE, stroke=INK2, sw=1.4, rx=5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ' stroke="none"'
        self.el.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}{d}/>')

    def line(self, x1, y1, x2, y2, stroke=RULE, sw=1.2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.el.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, stroke=INK2, sw=1.6):
        mid = self._m(stroke)
        self.el.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" marker-end="url(#{mid})"/>'
        )

    def text(self, x, y, s, size=15, weight=500, fill=INK, anchor="start", mono=False, tracking=0.0):
        fam = MONO if mono else FONT
        ls = f' letter-spacing="{tracking}"' if tracking else ""
        self.el.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{ls}>{escape(s)}</text>'
        )

    def box(self, x, y, w, h, title, sub=None, fill=WHITE, stroke=INK2, tcol=INK, scol=MUTED,
            tsize=15, ssize=12.5, dash=None, rx=5, sw=1.4):
        self.rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=rx, dash=dash)
        if sub:
            self.text(x + w / 2, y + h * 0.43, title, tsize, 600, tcol, "middle")
            self.text(x + w / 2, y + h * 0.78, sub, ssize, 400, scol, "middle")
        else:
            self.text(x + w / 2, y + h * 0.50 + tsize * 0.34, title, tsize, 600, tcol, "middle")

    def render(self):
        defs = []
        for mid in sorted(self.markers):
            col = "#" + mid.split("_", 1)[1]
            defs.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
                f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{col}"/></marker>'
            )
        dstr = f"<defs>{''.join(defs)}</defs>" if defs else ""
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">{dstr}{"".join(self.el)}</svg>'
        )


# 1. System architecture (3 clean horizontal tiers, zero nested boxes)
def s_system():
    g = Svg(960, 440)
    tiers = [
        ("CLUSTER", "Dynamo + K8s", 24, [
            ("KV Router", "per-rank affinity", SURFACE, N3, INK),
            ("Request Migration", "replay lost streams", SURFACE, N3, INK),
            ("K8s Reconciler", "NVML gate + spare node", SURFACE, N3, INK),
            ("GMS / Snapshot", "fast weight boot", G1, G4, G5),
        ]),
        ("CONTROL", "Off hot path", 168, [
            ("Authority", "epochs + membership", WHITE, INK, INK),
            ("Wait-for-graph", "hang sink attribution", WHITE, INK, INK),
            ("Pause -> Repair -> Resume", "commit barriers", G1, G4, G5),
        ]),
        ("PER RANK", "1-rank MPI", 312, [
            ("HostExchange", "abort + cut-round", WHITE, INK2, INK),
            ("VMM Spares", "frozen CUDA graphs", G1, G4, G5),
            ("Expert Restore", "digest + 3-tier backup", G1, G4, G5),
            ("All-to-All Kernels", "mask + abort + cutoff", G1, G4, G5),
        ]),
    ]
    for idx, (lbl, sub, y, boxes) in enumerate(tiers):
        if idx > 0:
            g.line(16, y - 24, 944, y - 24, RULE, 1.2)
            g.arrow(560, y - 42, 560, y - 6, N4, 1.5)
        g.text(20, y + 36, lbl, 14, 600, INK, mono=True)
        g.text(20, y + 58, sub, 12.5, 400, MUTED)
        x0 = 186
        gap = 18
        bw = (940 - x0 - gap * (len(boxes) - 1)) / len(boxes)
        for j, (t, s, fl, st, tc) in enumerate(boxes):
            g.box(x0 + j * (bw + gap), y, bw, 84, t, s, fill=fl, stroke=st, tcol=tc, tsize=15, ssize=12.5)
    return g.render()


# 2. Expert backup and restore (clean top contract + 3 simple tiers)
def s_backup():
    g = Svg(960, 380)
    g.text(20, 30, "RESTORE CONTRACT", 12.5, 600, MUTED, mono=True, tracking=0.4)
    steps = [
        ("1. Gather slots", "live placement", WHITE, INK2, INK),
        ("2. Plan + digest", "all ranks match", G1, G4, G5),
        ("3. Back spares", "borrow KV pages", WHITE, INK2, INK),
        ("4. Load experts", "from tier below", G1, G4, G5),
    ]
    bw, gap = 204, 34
    for i, (t, s, fl, st, tc) in enumerate(steps):
        x = 20 + i * (bw + gap)
        g.box(x, 48, bw, 78, t, s, fill=fl, stroke=st, tcol=tc, tsize=15.5, ssize=13)
        if i < 3:
            g.arrow(x + bw + 4, 87, x + bw + gap - 4, 87, N4, 1.6)

    g.line(20, 158, 940, 158, RULE, 1.2)
    g.arrow(480, 132, 480, 178, G4, 1.6)

    g.text(20, 198, "DECOUPLED BACKUP TIERS", 12.5, 600, G5, mono=True, tracking=0.4)
    tiers = [
        ("Tier 0  Peer GPU replica", "zero copy / NVLink", "Reuse live EPLB replica", G1, G4, G5),
        ("Tier 1  Host-RAM ring", "< 1 s  (rebuilt async)", "MVP source; survives X + X+1", SURFACE, INK2, INK),
        ("Tier 2  Pre-swizzled NVMe", "1 - 2 s  (0 host RAM)", "GDS when KVBM needs DRAM", WHITE, N3, INK),
    ]
    tw, tgap = 290, 25
    for i, (hdr, metric, sub, fl, st, tc) in enumerate(tiers):
        x = 20 + i * (tw + tgap)
        g.rect(x, 218, tw, 134, fill=fl, stroke=st, sw=1.4, rx=6)
        g.text(x + tw / 2, 250, hdr, 15, 600, tc, "middle")
        g.text(x + tw / 2, 286, metric, 14, 600, G5 if i == 0 else INK, "middle", mono=True)
        g.text(x + tw / 2, 322, sub, 13, 400, MUTED, "middle")
        if i < 2:
            g.arrow(x + tw + 3, 285, x + tw + tgap - 3, 285, N4, 1.5)
    return g.render()


# 3. Failover pipeline (clean profiler swimlanes, NO outer frame boxes, NO prose captions)
def s_failover_pipe():
    g = Svg(960, 460)

    # Top: Today (Sequential)
    g.text(16, 26, "TODAY  (SEQUENTIAL)", 13, 600, INK, mono=True, tracking=0.4)
    lanes_a = [("Control", 58), ("Memory", 104), ("Weights", 150), ("Requests", 196)]
    for name, y in lanes_a:
        g.text(16, y + 22, name, 12.5, 600, MUTED, mono=True)
        g.line(110, y + 18, 944, y + 18, RULE, 0.9, dash="2,3")

    g.line(276, 46, 276, 236, N3, 1.2, dash=DASH)
    g.text(276, 40, "PAUSED", 11, 600, MUTED, "middle", mono=True)
    g.line(744, 46, 744, 236, G4, 1.2, dash=DASH)
    g.text(744, 40, "COMMITTED", 11, 600, G5, "middle", mono=True)

    g.box(114, 58, 154, 36, "Abort + drain", fill=R1, stroke=R4, tcol=R5, tsize=13.5)
    g.box(284, 58, 96, 36, "Plan", fill=WHITE, stroke=INK2, tcol=INK, tsize=13.5)
    g.box(386, 104, 96, 36, "KV shrink", fill=WHITE, stroke=INK2, tcol=INK, tsize=13.5)
    g.box(488, 104, 96, 36, "VMM remap", fill=WHITE, stroke=INK2, tcol=INK, tsize=13.5)
    g.box(590, 150, 92, 36, "Copy", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(688, 58, 50, 36, "Flip", fill=G1, stroke=G4, tcol=G5, tsize=13)
    g.box(752, 196, 188, 36, "Full recompute (2-5 s)", fill=R1, stroke=R4, tcol=R5, tsize=13.5)

    g.arrow(268, 76, 284, 76, N4, 1.3)
    g.arrow(380, 76, 386, 118, N4, 1.3)
    g.arrow(482, 122, 488, 122, N4, 1.3)
    g.arrow(584, 122, 590, 164, N4, 1.3)
    g.arrow(682, 168, 688, 82, N4, 1.3)
    g.arrow(738, 76, 752, 210, G4, 1.3)

    # Divider
    g.line(16, 254, 944, 254, RULE, 1.4)

    # Bottom: Production (Pipelined)
    g.text(16, 282, "PRODUCTION  (PIPELINED)", 13, 600, G5, mono=True, tracking=0.4)
    lanes_b = [("Control", 312), ("Memory", 358), ("Weights", 404)]
    for name, y in lanes_b:
        g.text(16, y + 22, name, 12.5, 600, MUTED, mono=True)
        g.line(110, y + 18, 944, y + 18, RULE, 0.9, dash="2,3")

    g.line(276, 302, 276, 444, N3, 1.2, dash=DASH)
    g.text(276, 296, "PAUSED", 11, 600, MUTED, "middle", mono=True)
    g.line(604, 302, 604, 444, G4, 1.2, dash=DASH)
    g.text(604, 296, "COMMITTED", 11, 600, G5, "middle", mono=True)

    g.box(114, 312, 154, 36, "Abort + drain", fill=R1, stroke=R4, tcol=R5, tsize=13.5)
    g.box(284, 312, 96, 36, "Plan", fill=WHITE, stroke=INK2, tcol=INK, tsize=13.5)
    g.box(386, 358, 150, 36, "Shrink || Remap", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(416, 404, 174, 36, "Layer async DMA", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(544, 312, 54, 36, "Flip", fill=G1, stroke=G4, tcol=G5, tsize=13)
    g.box(614, 312, 152, 36, "1-step rewind", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(776, 312, 164, 36, "Async migrate", fill=SURFACE, stroke=N3, tcol=INK2, tsize=13.5, dash=DASH)

    g.arrow(268, 330, 284, 330, N4, 1.3)
    g.arrow(380, 330, 386, 372, G4, 1.3)
    g.arrow(410, 394, 416, 418, G4, 1.3)
    g.arrow(536, 376, 544, 334, G4, 1.3)
    g.arrow(590, 422, 596, 348, G4, 1.3)
    g.arrow(598, 330, 614, 330, G4, 1.3)
    return g.render()


# 4. Rejoin pipeline (clean profiler swimlanes, NO outer frame boxes, NO prose captions)
def s_rejoin_pipe():
    g = Svg(960, 430)

    # Top: Today
    g.text(16, 26, "TODAY  (SEQUENTIAL)", 13, 600, INK, mono=True, tracking=0.4)
    for name, y in [("Survivors", 52), ("Joiner", 100), ("Queue / KV", 148)]:
        g.text(16, y + 22, name, 12.5, 600, MUTED, mono=True)
        g.line(118, y + 18, 944, y + 18, RULE, 0.9, dash="2,3")

    g.box(122, 52, 232, 36, "Serving N-K", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(362, 52, 134, 36, "Wait step (<=6.5 s)", fill=R1, stroke=R4, tcol=R5, tsize=13)
    g.box(504, 52, 198, 36, "Sync remap + flip", fill=WHITE, stroke=INK2, tcol=INK, tsize=13.5)
    g.box(710, 52, 230, 36, "Serving N", fill=G1, stroke=G4, tcol=G5, tsize=13.5)

    g.box(122, 100, 232, 36, "Isolated boot (~4m)", fill=SURFACE, stroke=N3, tcol=INK2, tsize=13.5, dash=DASH)
    g.box(504, 100, 198, 36, "Import handles", fill=WHITE, stroke=INK2, tcol=INK, tsize=13.5)

    g.box(544, 148, 158, 36, "Rank-0 queue sync", fill=R1, stroke=R4, tcol=R5, tsize=13)
    g.box(748, 148, 192, 36, "Suspend + unback", fill=WHITE, stroke=N3, tcol=INK2, tsize=13)

    g.arrow(354, 118, 362, 74, N4, 1.3)
    g.arrow(496, 70, 504, 70, N4, 1.3)
    g.arrow(702, 70, 710, 70, G4, 1.3)

    # Divider
    g.line(16, 212, 944, 212, RULE, 1.4)

    # Bottom: Production
    g.text(16, 240, "PRODUCTION  (PRE-STAGED)", 13, 600, G5, mono=True, tracking=0.4)
    for name, y in [("Survivors", 268), ("Joiner", 316), ("Queue / KV", 364)]:
        g.text(16, y + 22, name, 12.5, 600, MUTED, mono=True)
        g.line(118, y + 18, 944, y + 18, RULE, 0.9, dash="2,3")

    g.box(122, 268, 394, 36, "Serving N-K  (chunked < 50 ms)", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(524, 268, 114, 36, "Flip (<100 ms)", fill=WHITE, stroke=G4, tcol=G5, tsize=13)
    g.box(646, 268, 294, 36, "Serving N", fill=G1, stroke=G4, tcol=G5, tsize=13.5)

    g.box(122, 316, 186, 36, "GMS / Snapshot", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(316, 316, 200, 36, "Pre-stage handles (mask=0)", fill=SURFACE, stroke=G4, tcol=G5, tsize=13, dash=DASH)

    g.box(646, 364, 146, 36, "KV router ramp", fill=G1, stroke=G4, tcol=G5, tsize=13.5)
    g.box(800, 364, 140, 36, "Async unback", fill=SURFACE, stroke=N3, tcol=INK2, tsize=13.5, dash=DASH)

    g.arrow(308, 334, 316, 334, G4, 1.3)
    g.arrow(516, 286, 524, 286, G4, 1.3)
    g.arrow(516, 334, 524, 292, G4, 1.3)
    g.arrow(638, 286, 646, 286, G4, 1.3)
    g.arrow(638, 292, 646, 378, G4, 1.3)
    return g.render()


# 5. Dynamo and failure domains (2 clean rows, hairline divider, zero sentences)
def s_dynamo_domains():
    g = Svg(960, 340)
    g.text(20, 30, "SOFTWARE CRASH  (HEALTHY GPU)", 13, 600, INK, mono=True, tracking=0.4)
    r1 = [
        ("Rank crashes", "GPU stays up", R1, R4, R5),
        ("GMS keeps HBM", "no weight reload", G1, G4, G5),
        ("FT abort + admit", "peers stay alive", G1, G4, G5),
        ("Back at N", "seconds", WHITE, G4, G5),
    ]
    bw, gap = 204, 34
    for i, (t, s, fl, st, tc) in enumerate(r1):
        x = 20 + i * (bw + gap)
        g.box(x, 48, bw, 86, t, s, fill=fl, stroke=st, tcol=tc, tsize=16, ssize=13)
        if i < 3:
            g.arrow(x + bw + 4, 91, x + bw + gap - 4, 91, N4, 1.6)

    g.line(20, 168, 940, 168, RULE, 1.3)

    g.text(20, 204, "HARDWARE FAULT  (GPU RESET / FATAL XID / DEAD NODE)", 13, 600, R5, mono=True, tracking=0.4)
    r2 = [
        ("GPU / node lost", "HBM wiped", R1, R4, R5, None),
        ("GMS lost too", "no local HBM", R1, R4, R5, DASH),
        ("Degraded N-K", "bridges minutes*", G1, G4, G5, None),
        ("Spare node joins", "K8s + Snapshot", WHITE, G4, G5, None),
    ]
    for i, (t, s, fl, st, tc, d) in enumerate(r2):
        x = 20 + i * (bw + gap)
        g.box(x, 224, bw, 86, t, s, fill=fl, stroke=st, tcol=tc, tsize=16, ssize=13, dash=d)
        if i < 3:
            g.arrow(x + bw + 4, 267, x + bw + gap - 4, 267, G4 if i >= 1 else N4, 1.6)
    g.text(940, 332, "*contingent on GB200 tray-cut XID validation", 12, 400, MUTED, "end")
    return g.render()


# 6. Step rollback (2 ultra-clean rows)
def s_rollback():
    g = Svg(960, 320)
    g.text(20, 30, "TODAY  (FULL RECOMPUTE)", 13, 600, INK, mono=True, tracking=0.4)
    r1 = [
        ("Aborted step", "partial KV tail", R1, R4, R5),
        ("Drop + recompute", "2 - 5 s on R1", WHITE, INK2, INK),
        ("Plain streams", "Rank-0 replays", WHITE, N3, INK),
        ("Stateful streams", "HTTP 503", R1, R4, R5),
    ]
    bw, gap = 204, 34
    for i, (t, s, fl, st, tc) in enumerate(r1):
        x = 20 + i * (bw + gap)
        g.box(x, 48, bw, 84, t, s, fill=fl, stroke=st, tcol=tc, tsize=15.5, ssize=13)
        if i < 3:
            g.arrow(x + bw + 4, 90, x + bw + gap - 4, 90, N4, 1.6)

    g.line(20, 166, 940, 166, RULE, 1.3)

    g.text(20, 200, "PRODUCTION  (1-STEP REWIND)", 13, 600, G5, mono=True, tracking=0.4)
    r2 = [
        ("Aborted step", "uncommitted tail", WHITE, R4, R5),
        ("Rewind KV cursor", "logical O(1)", G1, G4, G5),
        ("Undo step state", "MTP + Mamba + alloc", G1, G4, G5),
        ("Lost-rank streams", "Dynamo migration", WHITE, INK2, INK),
    ]
    for i, (t, s, fl, st, tc) in enumerate(r2):
        x = 20 + i * (bw + gap)
        g.box(x, 220, bw, 84, t, s, fill=fl, stroke=st, tcol=tc, tsize=15.5, ssize=13)
        if i < 3:
            g.arrow(x + bw + 4, 262, x + bw + gap - 4, 262, G4, 1.6)
    return g.render()


# 7. Host collectives beyond one rack (3 clean columns, no outer card walls)
def s_host_scale():
    g = Svg(960, 340)
    cols = [
        ("1 NVL72  (TODAY)", INK, [
            ("MnnvlDist", "517-941 us  (2.5x MPI)", WHITE, INK2, INK, None),
            ("Limits", "1 rack; 3x burst at 32", SURFACE, N3, INK2, None),
        ]),
        ("REJECTED", R5, [
            ("Mooncake PG", "10 s + 30 s; no cut-round", R1, R4, R5, DASH),
            ("Flat NIXL writes", "O(N^2) NIC saturation", R1, R4, R5, DASH),
        ]),
        ("MULTI-RACK  (PROD)", G5, [
            ("Tree RDMA", "O(log N) NIXL / UCX", G1, G4, G5, None),
            ("External router", "still needs DP allgather", G1, G4, G5, None),
        ]),
    ]
    cw, gap = 286, 31
    for i, (hdr, hcol, items) in enumerate(cols):
        x = 20 + i * (cw + gap)
        g.text(x, 34, hdr, 13, 600, hcol, mono=True, tracking=0.4)
        g.line(x, 46, x + cw, 46, hcol if i == 2 else RULE, 1.5 if i == 2 else 1.2)
        for j, (t, s, fl, st, tc, d) in enumerate(items):
            g.box(x, 68 + j * 124, cw, 98, t, s, fill=fl, stroke=st, tcol=tc, tsize=16, ssize=13.5, dash=d)
    return g.render()


SLIDE_FIGS = {
    "s_system": s_system,
    "s_backup": s_backup,
    "s_failover_pipe": s_failover_pipe,
    "s_rejoin_pipe": s_rejoin_pipe,
    "s_dynamo_domains": s_dynamo_domains,
    "s_rollback": s_rollback,
    "s_host_scale": s_host_scale,
}
