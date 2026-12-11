#!/usr/bin/env python3
"""Render clean architecture diagrams for PRODUCTION_ARCHITECTURE_TRUTH.md."""
from html import escape
from pathlib import Path
import math
import resvg_py

OUT = Path(__file__).resolve().parent
FONT_DIR = OUT.parent / "design" / "fonts"

# Editorial palette (neutrals + emerald green + rose red)
INK = "#18181B"
INK2 = "#3F3F46"
MUTED = "#71717A"
BORDER = "#D4D4D8"
RULE = "#E4E4E7"
SURFACE = "#F6F7F9"
WHITE = "#FFFFFF"

G1 = "#EAF5E4"
G2 = "#B7DFAA"
G4 = "#2F7D18"
G5 = "#1B4D0E"

R1 = "#FDF2F2"
R2 = "#F6BABA"
R4 = "#C83E3E"
R5 = "#991B1B"

N1 = "#F4F4F5"
N2 = "#D4D4D8"
N3 = "#A1A1AA"
N4 = "#71717A"
N5 = "#3F3F46"

SANS = "Inter"
MONO = "JetBrains Mono"
DASH = "5 3.5"


def baseline(cy, size):
    return cy + size * 0.35


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill=WHITE, stroke=BORDER, sw=1.2, rx=6, dash=None):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ' stroke="none"'
        da = f' stroke-dasharray="{dash}"' if dash else ""
        r = f' rx="{rx}"' if rx else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}"{st}{r}{da}/>'
        )

    def line(self, x1, y1, x2, y2, stroke=RULE, sw=1.1, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}/>'
        )

    def chevron(self, x, y, dx, dy, stroke=INK2, sw=1.4, size=5.5):
        px, py = -dy, dx
        ax, ay = x - dx * size + px * (size * 0.7), y - dy * size + py * (size * 0.7)
        bx, by = x - dx * size - px * (size * 0.7), y - dy * size - py * (size * 0.7)
        self.add(
            f'<path d="M {ax:.1f} {ay:.1f} L {x:.1f} {y:.1f} L {bx:.1f} {by:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def arrow(self, x1, y1, x2, y2, stroke=INK2, sw=1.4, dash=None, head=True):
        self.line(x1, y1, x2, y2, stroke, sw, dash=dash)
        if head:
            dx, dy = x2 - x1, y2 - y1
            d = math.hypot(dx, dy) or 1.0
            self.chevron(x2, y2, dx / d, dy / d, stroke, sw)

    def bi_arrow(self, x1, y1, x2, y2, stroke=INK2, sw=1.4):
        self.line(x1, y1, x2, y2, stroke, sw)
        dx, dy = x2 - x1, y2 - y1
        d = math.hypot(dx, dy) or 1.0
        self.chevron(x2, y2, dx / d, dy / d, stroke, sw)
        self.chevron(x1, y1, -dx / d, -dy / d, stroke, sw)

    def text(self, x, y, s, size=13.5, weight=500, fill=INK, anchor="start", mono=False, tracking=None):
        fam = MONO if mono else SANS
        wt = 600 if (mono and weight >= 600) else (500 if mono else weight)
        tr = f' letter-spacing="{tracking}"' if tracking else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
            f'font-weight="{wt}" fill="{fill}" text-anchor="{anchor}"{tr}>{escape(s)}</text>'
        )

    def centered(self, x, y, w, h, s, size=13.5, weight=500, fill=INK, mono=False):
        self.text(x + w / 2, baseline(y + h / 2, size), s, size, weight, fill, "middle", mono=mono)

    def centered_two(self, x, y, w, h, top, bot, s1=13.5, s2=11.5, w1=600, c1=INK, c2=MUTED, mono2=False):
        cy = y + h / 2
        self.text(x + w / 2, baseline(cy - 9, s1), top, s1, w1, c1, "middle")
        self.text(x + w / 2, baseline(cy + 10, s2), bot, s2, 400, c2, "middle", mono=mono2)

    def render(self):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}">'
            f'<rect width="{self.w}" height="{self.h}" fill="{WHITE}"/>'
            + "".join(self.parts)
            + "</svg>"
        )


def save(svg, name):
    s = svg.render()
    (OUT / f"{name}.svg").write_text(s)
    png = resvg_py.svg_to_bytes(
        svg_string=s, zoom=2.5, font_dirs=[str(FONT_DIR)], font_family="Inter"
    )
    (OUT / f"{name}.png").write_bytes(bytes(png))
    print(f"wrote {name}.png ({svg.w}x{svg.h})")


# ==============================================================================
# Diagram 1: Whole system map (Outer Shell -> Control Plane -> Per-Rank Runtime)
# ==============================================================================
def make_whole_system():
    W, H = 960, 560
    g = Svg(W, H)

    # Layer 1: Outer Cluster Shell (Dynamo + K8s)
    g.rect(20, 16, 920, 108, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 40, "OUTER CLUSTER SHELL  (PRODUCTION: NVIDIA DYNAMO + KUBERNETES)", 12, 600, N4, mono=True, tracking=0.4)
    outer_boxes = [
        ("External KV Router", "OpenEngine affinity"),
        ("Request Migration", "prompt + streamed tokens"),
        ("GMS / Snapshot", "fast weight restore"),
        ("K8s + IMEX DRA", "Scope B + NVML gate"),
    ]
    bw, gap = 208, 16
    x0 = 36
    for i, (t1, t2) in enumerate(outer_boxes):
        bx = x0 + i * (bw + gap)
        g.rect(bx, 54, bw, 56, fill=WHITE, stroke=N3, sw=1.1, rx=6)
        g.centered_two(bx, 54, bw, 56, t1, t2, s1=13.5, s2=11.5, c1=INK, c2=MUTED)

    # Connector Outer -> Control
    g.arrow(480, 124, 480, 152, N4, 1.4)
    g.text(494, 143, "MVP today: Node-0 frontend + Slurm Scope A", 11.5, 400, MUTED)

    # Layer 2: Control Plane (Enduring Core)
    g.rect(20, 154, 920, 114, fill=G1, stroke=G2, sw=1.4, rx=8)
    g.text(36, 178, "CONTROL PLANE  (ENDURING CORE; MVP ON NODE 0 -> PROD: HA AUTHORITY)", 12, 600, G5, mono=True, tracking=0.4)

    g.rect(36, 192, 410, 62, fill=WHITE, stroke=G4, sw=1.5, rx=6)
    g.centered_two(36, 192, 410, 62, "Authority Process", "Membership  |  Epochs  |  PROPOSE / INSTALL / COMMIT  |  Wait-for-Graph", s1=14, s2=11.5, c1=G5, c2=INK2)

    g.bi_arrow(448, 223, 504, 223, G4, 1.5)
    g.text(476, 212, "TCP", 11, 600, G5, "middle", mono=True)

    g.rect(506, 192, 418, 62, fill=WHITE, stroke=G4, sw=1.3, rx=6)
    g.centered_two(506, 192, 418, 62, "Node Supervisors  (1 per node)", "Rank crash restart  |  /dev/shm host-weight lifetime  |  Given-up tracking", s1=14, s2=11.5, c1=INK, c2=INK2)

    # Connector Control -> Per-Rank Runtime
    g.arrow(240, 268, 240, 298, G4, 1.5)
    g.text(254, 288, "Membership records, abort, resume", 11.5, 500, G5)
    g.arrow(715, 298, 715, 268, N4, 1.4)
    g.text(728, 288, "0.5 s reports (progress, waits)", 11.5, 400, MUTED)

    # Layer 3: Per-Rank Wide-EP FT Runtime
    g.rect(20, 300, 920, 244, fill=WHITE, stroke=INK2, sw=1.4, rx=8)
    g.text(36, 324, "PER-RANK WIDE-EP FT RUNTIME  (EACH RANK = OWN 1-RANK MPI WORLD; FROZEN CUDA GRAPHS)", 12, 600, INK, mono=True, tracking=0.4)

    # 3 Pluggable Seams row
    seams = [
        ("HostExchangeGroup", "MVP: MnnvlDist (NVL72)", "Prod: Tree RDMA / Ext. sched"),
        ("Step Recovery", "MVP: Full KV recompute", "Prod: 1-step KV rewind + Mamba"),
        ("EplbExpertRestore", "MVP: Ring host RAM", "Prod: Peer GPU -> Ring -> NVMe"),
    ]
    sw_box, sgap = 282, 21
    for i, (title, mvp, prod) in enumerate(seams):
        sx = 36 + i * (sw_box + sgap)
        g.rect(sx, 338, sw_box, 86, fill=SURFACE, stroke=BORDER, sw=1.2, rx=6)
        g.text(sx + 14, 360, title, 13.5, 600, INK)
        g.text(sx + 14, 384, mvp, 11.5, 400, MUTED)
        g.text(sx + 14, 408, prod, 11.5, 600, G4)

    # GPU Data Plane Contract bar
    g.rect(36, 440, 888, 88, fill=G1, stroke=G4, sw=1.5, rx=6)
    g.text(52, 463, "GPU DATA PLANE CONTRACT  (SHARED ACROSS ALL COMPUTE & ALL-TO-ALL BACKENDS)", 11.5, 600, G5, mono=True, tracking=0.3)

    gpu_pills = [
        ("VMM Unbacked Spares", "0 healthy HBM; fixed VAs"),
        ("Active Rank Mask", "skips failed peers"),
        ("Host Abort Flag", "clean exit, no CUDA trap"),
        ("Late-Write Cutoff", "VMM remap / RDMA rkey"),
    ]
    pw, pgap = 204, 14
    for i, (pt, pb) in enumerate(gpu_pills):
        px = 52 + i * (pw + pgap)
        g.rect(px, 474, pw, 44, fill=WHITE, stroke=G2, sw=1.2, rx=5)
        g.centered_two(px, 474, pw, 44, pt, pb, s1=12.5, s2=10.8, c1=INK, c2=INK2)

    save(g, "arch01_whole_system")


# ==============================================================================
# Diagram 2: Frozen CUDA Graphs over Moving Physical Memory (VMM)
# ==============================================================================
def make_vmm_lifecycle():
    W, H = 960, 440
    g = Svg(W, H)

    # Top banner: Frozen CUDA Graph
    g.rect(24, 16, 912, 44, fill=INK, stroke=None, rx=6)
    g.centered(24, 16, 912, 44, "CUDA GRAPH CAPTURED ONCE AT STARTUP  --  VIRTUAL ADDRESSES NEVER CHANGE", 13, 600, WHITE, mono=True)

    cols = [
        ("1. HEALTHY  (N RANKS)", N5, SURFACE, BORDER),
        ("2. FAILOVER  (N - K RANKS)", G5, G1, G2),
        ("3. REJOIN  (BACK TO N)", G5, SURFACE, BORDER),
    ]
    cw, cgap = 290, 21
    x0 = 24
    for idx, (hdr, hcol, bg, bdr) in enumerate(cols):
        cx = x0 + idx * (cw + cgap)
        g.rect(cx, 74, cw, 350, fill=bg, stroke=bdr, sw=1.3, rx=8)
        g.text(cx + cw / 2, 98, hdr, 12.5, 600, hcol, "middle", mono=True, tracking=0.3)

        # Virtual address capsules (identical in all 3 columns!)
        g.text(cx + 16, 122, "VIRTUAL ADDRESSES (FIXED)", 10.5, 600, MUTED, mono=True)
        # Spare VA
        g.rect(cx + 16, 130, 122, 34, fill=WHITE, stroke=INK2, sw=1.2, rx=12)
        g.centered(cx + 16, 130, 122, 34, "Spare Slots", 12.5, 600, INK)
        # KV VA
        g.rect(cx + 150, 130, 124, 34, fill=WHITE, stroke=INK2, sw=1.2, rx=12)
        g.centered(cx + 150, 130, 124, 34, "KV Pool", 12.5, 600, INK)

        # Arrows VA -> PA for Expert/KV
        g.arrow(cx + 77, 164, cx + 77, 206, G4 if idx == 1 else N4, 1.4)
        g.arrow(cx + 212, 164, cx + 212, 206, N4, 1.4)

        # Physical HBM row 1 (Experts + KV)
        g.text(cx + cw / 2, 189, "PHYSICAL HBM", 10.5, 600, MUTED, "middle", mono=True)
        if idx == 0:
            # Healthy: tiny scratch + full KV
            g.rect(cx + 16, 208, 96, 44, fill=N1, stroke=N3, sw=1.1, rx=0, dash=DASH)
            g.centered_two(cx + 16, 208, 96, 44, "1 Scratch", "0 expert HBM", s1=11.5, s2=10.5, c1=N4, c2=MUTED)
            g.rect(cx + 122, 208, 152, 44, fill=WHITE, stroke=INK2, sw=1.2, rx=0)
            g.centered_two(cx + 122, 208, 152, 44, "Full KV Quota", "100% capacity", s1=12, s2=10.5, c1=INK, c2=MUTED)
        elif idx == 1:
            # Failover: backed spare HBM borrowed from KV!
            g.rect(cx + 16, 208, 136, 44, fill=G1, stroke=G4, sw=1.5, rx=0)
            g.centered_two(cx + 16, 208, 136, 44, "Backed Spares", "Lost experts", s1=12, s2=10.5, c1=G5, c2=G4)
            g.rect(cx + 162, 208, 112, 44, fill=WHITE, stroke=INK2, sw=1.2, rx=0)
            g.centered_two(cx + 162, 208, 112, 44, "Shrunk KV", "lends pages", s1=12, s2=10.5, c1=INK, c2=MUTED)
            g.arrow(cx + 162, 230, cx + 152, 230, G4, 1.5)
        else:
            # Rejoin: unbacked back to scratch, KV restored
            g.rect(cx + 16, 208, 96, 44, fill=N1, stroke=N3, sw=1.1, rx=0, dash=DASH)
            g.centered_two(cx + 16, 208, 96, 44, "1 Scratch", "pages freed", s1=11.5, s2=10.5, c1=N4, c2=MUTED)
            g.rect(cx + 122, 208, 152, 44, fill=G1, stroke=G4, sw=1.3, rx=0)
            g.centered_two(cx + 122, 208, 152, 44, "Full KV Quota", "pages returned", s1=12, s2=10.5, c1=G5, c2=G4)

        # Divider
        g.line(cx + 16, 264, cx + cw - 16, 264, RULE, 1.0)

        # All-to-All Workspace VA capsule
        g.rect(cx + 16, 272, cw - 32, 34, fill=WHITE, stroke=INK2, sw=1.2, rx=12)
        g.centered(cx + 16, 272, cw - 32, 34, "All-to-All Workspace VA", 12.5, 600, INK)

        if idx == 0:
            g.arrow(cx + cw / 2, 306, cx + cw / 2, 342, N4, 1.4)
            g.rect(cx + 16, 344, cw - 32, 62, fill=WHITE, stroke=INK2, sw=1.2, rx=0)
            g.centered_two(cx + 16, 344, cw - 32, 62, "Physical Pages A", "All N peers hold NVLink handle", s1=12.5, s2=11, c1=INK, c2=MUTED)
        elif idx == 1:
            # Left box: fresh pages; Right box: old pages absorbing dead rank's late writes!
            g.arrow(cx + 84, 306, cx + 84, 342, G4, 1.5)
            g.rect(cx + 16, 344, 136, 62, fill=WHITE, stroke=G4, sw=1.5, rx=0)
            g.centered_two(cx + 16, 344, 136, 62, "Fresh Pages B", "N-K survivors", s1=12, s2=10.8, c1=G5, c2=G4)

            g.rect(cx + 162, 344, 112, 62, fill=R1, stroke=R4, sw=1.3, rx=0, dash=DASH)
            g.centered_two(cx + 162, 344, 112, 62, "Old Pages A", "Late writes hit", s1=11.5, s2=10.5, c1=R5, c2=R4)
            g.text(cx + 218, 336, "Evicted rank", 10.5, 600, R4, "middle")
        else:
            g.arrow(cx + cw / 2, 306, cx + cw / 2, 342, G4, 1.4)
            g.rect(cx + 16, 344, cw - 32, 62, fill=G1, stroke=G4, sw=1.3, rx=0)
            g.centered_two(cx + 16, 344, cw - 32, 62, "Map Joining Rank", "No fresh cutoff needed on rejoin", s1=12.5, s2=10.8, c1=G5, c2=INK2)

    save(g, "arch02_vmm_cuda_graphs")


# ==============================================================================
# Diagram 3: Failover & Rejoin Protocol Timeline
# ==============================================================================
def make_protocol():
    W, H = 960, 420
    g = Svg(W, H)

    # Top panel: Failover
    g.rect(20, 16, 920, 192, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 40, "A. FAILOVER  (R1 KILL->COMMIT: 1.7-2.9 S CRASH, 5.6-6.9 S NODE KILL; ~62 S HANG)", 11.6, 600, INK, mono=True, tracking=0.2)

    stages = [
        ("FAULT", "Rank 7 dies or", "hangs (sink)", R1, R4, R5, 132),
        ("1. PAUSE", "Abort flag + cancel", "PROPOSE -> READY", WHITE, INK2, INK, 180),
        ("2. REPAIR", "Digest + KV shrink +", "VMM remap + restore", G1, G4, G5, 208),
        ("3. RESUME", "Serve N-K on same", "CUDA graphs (COMMIT)", G1, G4, G5, 176),
    ]
    sx = 36
    gap = 64
    for i, (st, l1, l2, fill, stroke, tcol, bw) in enumerate(stages):
        g.rect(sx, 60, bw, 96, fill=fill, stroke=stroke, sw=1.5 if i >= 2 else 1.3, rx=6)
        g.text(sx + bw / 2, 84, st, 12.5, 600, tcol, "middle", mono=True)
        g.line(sx + 14, 94, sx + bw - 14, 94, RULE if fill == WHITE else stroke, 0.8)
        g.text(sx + bw / 2, 118, l1, 12.5, 500, INK, "middle")
        g.text(sx + bw / 2, 138, l2, 12, 400, INK2, "middle")
        if i < len(stages) - 1:
            g.arrow(sx + bw + 6, 108, sx + bw + gap - 6, 108, INK2, 1.5)
            btxt = ["detect", "all paused", "all ready"][i]
            g.text(sx + bw + gap / 2, 96, btxt, 10.5, 600, MUTED, "middle", mono=True)
        sx += bw + gap

    g.text(36, 186, "Aborted step: MVP recomputes full KV on survivors (2-5 s R1); Production rewinds only the 1-step KV cursor.", 12, 500, INK2)

    # Bottom panel: Rejoin
    g.rect(20, 226, 920, 178, fill=WHITE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 250, "B. REJOIN  (0.3-1.2 S R1 PAUSE; M3 TRITON UP TO 6.5 S ON LONG PREFILL; ZERO ABORTS)", 11.6, 600, G5, mono=True, tracking=0.2)

    # Lane labels
    g.text(36, 294, "SURVIVORS", 11.5, 600, INK, mono=True)
    g.text(36, 356, "REPLACEMENT", 11.5, 600, G5, mono=True)

    # Survivors bar
    g.rect(150, 272, 456, 38, fill=G1, stroke=G4, sw=1.3, rx=6)
    g.centered(150, 272, 456, 38, "Serving N-K uninterrupted  (minutes)", 13, 600, G5)

    # Commit pause box spanning both lanes
    g.rect(616, 272, 126, 104, fill=SURFACE, stroke=INK, sw=1.5, rx=6)
    g.centered_two(616, 272, 126, 104, "Step-Boundary", "0.3-1.2 s (R1)", s1=12.5, s2=11.5, c1=INK, c2=MUTED)

    # Serving N bar
    g.rect(752, 272, 172, 104, fill=G1, stroke=G4, sw=1.5, rx=6)
    g.centered_two(752, 272, 172, 104, "Serving N", "Full throughput", s1=13.5, s2=12, c1=G5, c2=G4)

    # Replacement off-path bar
    g.rect(150, 336, 456, 40, fill=SURFACE, stroke=N3, sw=1.2, rx=6, dash=DASH)
    g.centered_two(150, 336, 456, 40, "1-Rank Isolated Startup  (off serving path)", "StartupReplay + weights (cold ~4m / GMS ~secs) + CUDA graphs", s1=12.5, s2=11, c1=INK, c2=MUTED)

    g.arrow(606, 291, 616, 291, INK, 1.4)
    g.arrow(606, 356, 616, 356, INK, 1.4)
    g.arrow(742, 324, 752, 324, G4, 1.5)

    save(g, "arch03_failover_rejoin_protocol")


# ==============================================================================
# Diagram 4: Dynamo GMS vs. Degraded N-K Serving (Two Failure Domains)
# ==============================================================================
def make_dynamo_domains():
    W, H = 960, 360
    g = Svg(W, H)

    # Lane 1: Software Crash on Healthy GPU
    g.rect(20, 16, 920, 154, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 40, "DOMAIN 1: SOFTWARE CRASH ON HEALTHY GPU  (SEGFAULT / PYTHON BUG / PROCESS XID 31)", 12, 600, INK, mono=True, tracking=0.3)

    b1 = [
        ("Rank 7 Crash", "GPU & GMS stay up", R1, R4, R5, 165),
        ("GMS Keeps HBM", "0 weight reload", G1, G4, G5, 185),
        ("Wide-EP FT Runtime", "Abort peers + admit", G1, G4, G5, 210),
        ("Back at N Ranks", "~2-5 s swap (future)", WHITE, G4, G5, 195),
    ]
    x = 36
    gap = 42
    for i, (t1, t2, fl, st, tc, w) in enumerate(b1):
        g.rect(x, 58, w, 66, fill=fl, stroke=st, sw=1.4, rx=6)
        g.centered_two(x, 58, w, 66, t1, t2, s1=13, s2=11.5, c1=tc, c2=INK2)
        if i < len(b1) - 1:
            g.arrow(x + w + 4, 91, x + w + gap - 4, 91, INK2, 1.4)
        x += w + gap
    g.text(36, 152, "GMS alone still deadlocks the other 15-71 GPUs; Wide-EP FT abort + step-boundary admission is required to plug back in.", 12, 500, INK2)

    # Lane 2: Hardware Fault (Fatal XID / GPU Reset / Dead Node)
    g.rect(20, 188, 920, 156, fill=WHITE, stroke=R2, sw=1.4, rx=8)
    g.text(36, 212, "DOMAIN 2: HARDWARE FAULT  (GPU RESET / XID 48, 79, 95, 149 / DEAD NODE)", 12, 600, R5, mono=True, tracking=0.3)

    b2 = [
        ("GPU / Node Lost", "HBM wiped or gone", R1, R4, R5, 165),
        ("GMS Cannot Help", "No local HBM left", R1, R2, R4, 185),
        ("Degraded N-K FT", "82-88% R1 (if XID lives)", G1, G4, G5, 210),
        ("Spare Node Joins", "K8s + Snapshot / GDS", WHITE, G4, G5, 195),
    ]
    x = 36
    for i, (t1, t2, fl, st, tc, w) in enumerate(b2):
        g.rect(x, 230, w, 66, fill=fl, stroke=st, sw=1.4, rx=6, dash=DASH if i == 1 else None)
        g.centered_two(x, 230, w, 66, t1, t2, s1=13, s2=11.5, c1=tc, c2=INK2)
        if i < len(b2) - 1:
            g.arrow(x + w + 4, 263, x + w + gap - 4, 263, INK2 if i != 1 else G4, 1.4)
        x += w + gap
    g.text(36, 326, "Without degraded N-K serving, 15-71 healthy GB200 GPUs sit dead for minutes/hours waiting for a spare node.", 12, 600, INK)

    save(g, "arch04_dynamo_failure_domains")


# ==============================================================================
# Diagram 5: Six Pluggable Seams (Today's MVP -> Settled Production Path)
# ==============================================================================
def make_seams_map():
    W, H = 960, 476
    g = Svg(W, H)

    # Column headers
    g.text(32, 30, "SEAM", 12, 600, MUTED, mono=True, tracking=0.4)
    g.text(244, 30, "TODAY'S MVP BUILD", 12, 600, N4, mono=True, tracking=0.4)
    g.text(596, 30, "SETTLED PRODUCTION PATH", 12, 600, G5, mono=True, tracking=0.4)
    g.line(20, 40, 940, 40, RULE, 1.2)

    rows = [
        ("Host Collectives", "MnnvlDist  (NVLink, 1 NVL72)", "Tree RDMA (NIXL/UCX) or ext. scheduling"),
        ("All-to-All & MoE", "NVLinkOneSided fence + Cutlass/CuteDSL", "Sentinel, DeepEP, NIXL-EP, TRTLLM-Gen"),
        ("Expert Backup", "Static host-RAM ring  (46 GiB/node)", "Peer GPU -> rebuilt ring -> pre-packed NVMe"),
        ("Step Rollback", "Full-request survivor KV recompute", "1-step KV cursor rewind + Mamba / Eagle"),
        ("Control & Routing", "Node-0 Authority + Rank-0 Frontend", "HA Authority + Dynamo KV Router / Migration"),
        ("Startup & Infra", "Cold Lustre (~4m) + Slurm Scope A", "GMS / Snapshot + K8s Scope B + spare nodes"),
    ]
    ry = 54
    rh = 58
    rgap = 12
    for seam, mvp, prod in rows:
        # Seam label pill
        g.rect(20, ry, 206, rh, fill=SURFACE, stroke=BORDER, sw=1.1, rx=6)
        g.centered(20, ry, 206, rh, seam, 13.5, 600, INK)

        # MVP box
        g.rect(240, ry, 308, rh, fill=WHITE, stroke=N3, sw=1.1, rx=6)
        g.centered(240, ry, 308, rh, mvp, 12.8, 500, INK2)

        # Arrow
        g.arrow(552, ry + rh / 2, 588, ry + rh / 2, G4, 1.6)

        # Production box
        g.rect(592, ry, 348, rh, fill=G1, stroke=G4, sw=1.3, rx=6)
        g.centered(592, ry, 348, rh, prod, 12.8, 600, G5)

        ry += rh + rgap

    save(g, "arch05_seams_mvp_to_prod")


# ==============================================================================
# Diagram 6: Mid-Step Kernel Abort & Hardware Late-Write Cutoff
# ==============================================================================
def make_abort_and_cutoff():
    W, H = 960, 390
    g = Svg(W, H)

    # Top panel: Mid-step kernel abort
    g.rect(20, 16, 920, 146, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 40, "A. MID-STEP KERNEL ABORT  (SURVIVORS EXIT STUCK ALL-TO-ALL WITHOUT TRAPPING CUDA)", 11.8, 600, INK, mono=True, tracking=0.3)

    steps = [
        ("Stuck All-to-All", "Waiting on Rank 7", R1, R4, R5, 176),
        ("Authority PROPOSE", "Sets host abort_flag", WHITE, INK2, INK, 186),
        ("Kernel Poll Loop", "Reads flag + active_mask", G1, G4, G5, 206),
        ("Clean Kernel Exit", "CUDA context stays healthy", G1, G4, G5, 210),
    ]
    x = 36
    gap = 36
    for i, (t1, t2, fl, st, tc, w) in enumerate(steps):
        g.rect(x, 58, w, 64, fill=fl, stroke=st, sw=1.4, rx=6)
        g.centered_two(x, 58, w, 64, t1, t2, s1=13, s2=11.3, c1=tc, c2=INK2)
        if i < len(steps) - 1:
            g.arrow(x + w + 4, 90, x + w + gap - 4, 90, INK2, 1.4)
        x += w + gap
    g.text(36, 146, "Unlike trap-on-timeout kernels (which poison all surviving GPUs), polling host abort_flag exits cleanly in milliseconds.", 12, 500, INK2)

    # Bottom panel: Hardware late-write cutoff (NVLink vs InfiniBand)
    g.rect(20, 180, 920, 194, fill=WHITE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 204, "B. HARDWARE LATE-WRITE CUTOFF  (EVICTED RANK MAY STILL BE RUNNING; REJOIN NEEDS NO CUTOFF)", 11.8, 600, INK, mono=True, tracking=0.3)

    # Left card: NVLink / MNNVL
    g.rect(36, 222, 434, 134, fill=G1, stroke=G4, sw=1.3, rx=6)
    g.text(52, 246, "NVLINK / MNNVL  (VMM PAGE REMAP)", 11.5, 600, G5, mono=True)
    g.rect(52, 260, 186, 56, fill=WHITE, stroke=G4, sw=1.3, rx=4)
    g.centered_two(52, 260, 186, 56, "Fresh PA Pages B", "Survivors remap fixed VA", s1=12.5, s2=10.8, c1=G5, c2=INK2)
    g.rect(256, 260, 198, 56, fill=R1, stroke=R4, sw=1.2, rx=4, dash=DASH)
    g.centered_two(256, 260, 198, 56, "Old PA Pages A", "Absorb zombie late writes", s1=12.5, s2=10.8, c1=R5, c2=R4)
    g.text(52, 340, "Old pages freed only after evicted process exits or GPU resets.", 11.5, 500, INK2)

    # Right card: InfiniBand / RDMA
    g.rect(490, 222, 434, 134, fill=SURFACE, stroke=INK2, sw=1.2, rx=6)
    g.text(506, 246, "INFINIBAND / RDMA  (NIC KEY REVOCATION)", 11.5, 600, INK, mono=True)
    g.rect(506, 260, 186, 56, fill=WHITE, stroke=INK2, sw=1.3, rx=4)
    g.centered_two(506, 260, 186, 56, "Revoke RKey / QP", "Invalidate evicted peer", s1=12.5, s2=10.8, c1=INK, c2=MUTED)
    g.rect(710, 260, 198, 56, fill=R1, stroke=R4, sw=1.2, rx=4, dash=DASH)
    g.centered_two(710, 260, 198, 56, "NIC Drops Writes", "Hardware rejects late RDMA", s1=12.5, s2=10.8, c1=R5, c2=R4)
    g.arrow(692, 288, 710, 288, INK2, 1.4)
    g.text(506, 340, "Cross-rack production path isolates dead peers at the NIC.", 11.5, 500, INK2)

    save(g, "arch06_abort_and_cutoff")


# ==============================================================================
# Diagram 7: Deterministic Expert Restore & 3-Tier Backup Storage
# ==============================================================================
def make_tiered_restore():
    W, H = 960, 396
    g = Svg(W, H)

    # Top strip: Deterministic restore protocol
    g.rect(20, 16, 920, 128, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 40, "A. DETERMINISTIC RESTORE CONTRACT  (WORKS WITH EPLB OFF, OFFLINE, OR ONLINE)", 11.8, 600, INK, mono=True, tracking=0.3)

    flow = [
        ("1. Gather Live Slots", "Every survivor reports", WHITE, INK2, INK, 192),
        ("2. Plan + Digest", "Verify shared placement", G1, G4, G5, 204),
        ("3. Back Spare VMM", "Borrow pages from KV", WHITE, INK2, INK, 192),
        ("4. Fetch Missing", "From tiered backup below", G1, G4, G5, 200),
    ]
    x = 36
    gap = 33
    for i, (t1, t2, fl, st, tc, w) in enumerate(flow):
        g.rect(x, 58, w, 66, fill=fl, stroke=st, sw=1.4, rx=6)
        g.centered_two(x, 58, w, 66, t1, t2, s1=13, s2=11.3, c1=tc, c2=INK2)
        if i < len(flow) - 1:
            g.arrow(x + w + 4, 91, x + w + gap - 4, 91, INK2, 1.4)
        x += w + gap

    # Downward connector from step 4 to Tiered Storage
    g.arrow(480, 144, 480, 174, G4, 1.6)

    # Bottom panel: 3-Tier Backup Storage
    g.rect(20, 176, 920, 204, fill=WHITE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 200, "B. DECOUPLED 3-TIER BACKUP SOURCES  (FALL THROUGH IN ORDER OF SPEED)", 11.8, 600, G5, mono=True, tracking=0.3)

    tiers = [
        ("TIER 0: PEER GPU REPLICA", "Zero-copy / fast NVLink", "Reuse live EPLB replica in place", "or copy over NVLink if present.", G1, G4, G5),
        ("TIER 1: HOST-RAM RING", "< 1 s  (ring backup)", "MVP source; prod rebuilds ring in", "background (closes X+1 window).", SURFACE, INK2, INK),
        ("TIER 2: PRE-SWIZZLED NVME", "1-2 s  (0 host RAM)", "Contiguous blobs via GDS/io_uring", "when KVBM needs all host RAM.", WHITE, N3, INK),
    ]
    tx = 36
    tw = 282
    tgap = 21
    for i, (hdr, metric, l1, l2, fl, st, tc) in enumerate(tiers):
        g.rect(tx, 218, tw, 126, fill=fl, stroke=st, sw=1.4, rx=6)
        g.text(tx + 14, 240, hdr, 11.2, 600, tc, mono=True)
        g.rect(tx + 14, 252, tw - 28, 28, fill=WHITE if fl != WHITE else SURFACE, stroke=BORDER, sw=0.9, rx=4)
        g.centered(tx + 14, 252, tw - 28, 28, metric, 12.5, 600, G5 if i == 0 else INK)
        g.text(tx + 14, 304, l1, 11.5, 400, INK2)
        g.text(tx + 14, 322, l2, 11.5, 400, INK2)
        if i < 2:
            g.arrow(tx + tw + 2, 281, tx + tw + tgap - 2, 281, N4, 1.4)
        tx += tw + tgap

    g.text(36, 366, "Raw sharded safetensors + Python swizzling takes 10-30+ s and is too slow for live failover.", 11.8, 500, R5)

    save(g, "arch07_tiered_expert_restore")


# ==============================================================================
# Diagram 8: Host Collectives Scaling (1 NVL72 vs. Multi-Rack >72 GPUs)
# ==============================================================================
def make_host_collectives():
    W, H = 960, 356
    g = Svg(W, H)

    # Column 1: Today's MVP (1 NVL72)
    g.rect(20, 16, 286, 324, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 40, "TODAY: 1 NVL72  (<=72 GPUS)", 11.5, 600, INK, mono=True)
    g.rect(36, 56, 254, 72, fill=WHITE, stroke=INK2, sw=1.3, rx=6)
    g.centered_two(36, 56, 254, 72, "MnnvlDist  (Flat NVLink)", "517-941 us decode (2.5x vs MPI)", s1=13, s2=11.5, c1=INK, c2=G5)
    g.text(36, 156, "+ ms crash cancel & cut-round", 12, 500, G5)
    g.text(36, 180, "- Cannot cross racks", 12, 500, R5)
    g.text(36, 204, "- 32-GPU burst: 62.6 vs 21 ms", 12, 500, R5)
    g.text(36, 228, "- 0.3-1.4 s rejoin pause", 12, 500, MUTED)
    g.rect(36, 258, 254, 62, fill=WHITE, stroke=BORDER, sw=1.0, rx=6)
    g.centered_two(36, 258, 254, 62, "Verdict: Keep inside 1 rack", "Replace at multi-rack scale", s1=12, s2=11, c1=INK, c2=MUTED)

    # Column 2: Rejected paths
    g.rect(326, 16, 260, 324, fill=R1, stroke=R2, sw=1.3, rx=8)
    g.text(342, 40, "REJECTED PATHS", 11.5, 600, R5, mono=True)

    g.rect(342, 58, 228, 114, fill=WHITE, stroke=R4, sw=1.2, rx=6, dash=DASH)
    g.text(356, 82, "Mooncake PG", 13, 600, R5)
    g.text(356, 104, "- External etcd/master dep", 11.5, 400, INK2)
    g.text(356, 124, "- 10 s timeout + 30 s reconcile", 11.5, 400, INK2)
    g.text(356, 144, "- No cut-round agreement", 11.5, 400, INK2)

    g.rect(342, 188, 228, 114, fill=WHITE, stroke=R4, sw=1.2, rx=6, dash=DASH)
    g.text(356, 212, "Flat O(N^2) NIXL Writes", 13, 600, R5)
    g.text(356, 234, "- Quadratic RDMA work reqs", 11.5, 400, INK2)
    g.text(356, 254, "- Saturates NICs > 72 GPUs", 11.5, 400, INK2)
    g.text(356, 274, "- Tail latency explodes", 11.5, 400, INK2)

    # Column 3: Settled Multi-Rack Production
    g.rect(606, 16, 334, 324, fill=G1, stroke=G4, sw=1.4, rx=8)
    g.text(622, 40, "SETTLED PRODUCTION  (>72 GPUS)", 11.5, 600, G5, mono=True)

    g.rect(622, 58, 302, 116, fill=WHITE, stroke=G4, sw=1.4, rx=6)
    g.text(636, 82, "Option A: Tree RDMA  (NIXL / UCX)", 13, 600, G5)
    g.text(636, 106, "- Hierarchical O(log N) collectives", 11.8, 500, INK)
    g.text(636, 126, "- Intra-rack NVLink + inter-rack RDMA", 11.8, 400, INK2)
    g.text(636, 148, "- Preserves cut-round & fast cancel", 11.8, 400, INK2)

    g.rect(622, 190, 302, 126, fill=WHITE, stroke=G4, sw=1.4, rx=6)
    g.text(636, 214, "Option B: Independent Schedulers", 13, 600, G5)
    g.text(636, 238, "- External router sends requests", 11.8, 500, INK)
    g.text(636, 258, "  directly (drops payload bcast)", 11.8, 400, INK2)
    g.text(636, 280, "- Still needs per-step DP token", 11.8, 400, INK2)
    g.text(636, 298, "  allgather with abort + cut-round", 11.8, 400, INK2)

    save(g, "arch08_host_collectives_scale")


# ==============================================================================
# Diagram 9: Step Rollback & In-Flight Requests (MVP vs. Production)
# ==============================================================================
def make_step_rollback():
    W, H = 960, 332
    g = Svg(W, H)

    # Top panel: MVP
    g.rect(20, 16, 920, 134, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 40, "TODAY'S MVP: FULL-REQUEST KV RECOMPUTE ON SURVIVORS", 11.8, 600, INK, mono=True)

    b1 = [
        ("Aborted Step", "Partial writes in KV", R1, R4, R5, 170),
        ("Drop & Recompute", "Full KV rebuild: 2-5 s R1", WHITE, INK2, INK, 220),
        ("Lost-Rank Streams", "Rank-0 resumes plain", WHITE, N3, INK, 224),
        ("Stateful Streams", "Guided/MM return 503", R1, R2, R5, 192),
    ]
    x = 36
    gap = 28
    for i, (t1, t2, fl, st, tc, w) in enumerate(b1):
        g.rect(x, 56, w, 68, fill=fl, stroke=st, sw=1.3, rx=6)
        g.centered_two(x, 56, w, 68, t1, t2, s1=12.8, s2=11.2, c1=tc, c2=INK2)
        if i < len(b1) - 1:
            g.arrow(x + w + 3, 90, x + w + gap - 3, 90, N4, 1.4)
        x += w + gap

    # Bottom panel: Production
    g.rect(20, 168, 920, 148, fill=G1, stroke=G4, sw=1.4, rx=8)
    g.text(36, 192, "PRODUCTION: 1-STEP APPEND-ONLY KV CURSOR REWIND + DEFERRED COMMITS", 11.8, 600, G5, mono=True)

    b2 = [
        ("Aborted Step", "Uncommitted 1-step tail", WHITE, R4, R5, 174),
        ("Rewind KV Cursor", "Logical cursor rewind", WHITE, G4, G5, 206),
        ("Undo Step State", "Deferred commit + MTP", WHITE, G4, G5, 206),
        ("Lost-Rank Streams", "Explicit migrate signal", WHITE, INK2, INK, 220),
    ]
    x = 36
    for i, (t1, t2, fl, st, tc, w) in enumerate(b2):
        g.rect(x, 208, w, 68, fill=fl, stroke=st, sw=1.4, rx=6)
        g.centered_two(x, 208, w, 68, t1, t2, s1=12.8, s2=11.2, c1=tc, c2=INK2)
        if i < len(b2) - 1:
            g.arrow(x + w + 3, 242, x + w + gap - 3, 242, G4, 1.5)
        x += w + gap

    g.text(36, 300, "Note: Mamba / standalone drafters require double-buffered state (extra GPU HBM) for 1-step rewind.", 11.8, 500, INK2)

    save(g, "arch09_step_rollback")


# ==============================================================================
# Diagram 10: Failover Profiler View (Sequential MVP vs. Pipelined Production)
# ==============================================================================
def make_failover_pipeline():
    W, H = 960, 540
    g = Svg(W, H)

    def bar(x, y, w, h, label, sub=None, fill=WHITE, stroke=INK2, tcol=INK, dash=None):
        g.rect(x, y, w, h, fill=fill, stroke=stroke, sw=1.3, rx=4, dash=dash)
        if sub:
            g.text(x + w / 2, y + h * 0.40, label, 11.2, 600, tcol, "middle")
            g.text(x + w / 2, y + h * 0.78, sub, 9.8, 400, MUTED, "middle")
        else:
            g.centered(x, y, w, h, label, 11.2, 600, tcol)

    # --- PANEL A: TODAY (SEQUENTIAL MVP) ---
    g.rect(20, 14, 920, 250, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 36, "A. TODAY (SEQUENTIAL MVP)  --  1.7-2.9 S CRASH / 5.6-6.9 S NODE KILL  +  2-5 S RECOMPUTE", 11.4, 600, INK, mono=True, tracking=0.2)

    lanes_a = [("Control", 64), ("Mem / VMM", 108), ("Weights", 152), ("Requests", 196)]
    for name, ly in lanes_a:
        g.text(36, ly + 21, name, 11, 600, MUTED, mono=True)
        g.line(118, ly + 17, 924, ly + 17, RULE, 0.7, dash="2,3")

    b1_x, b2_x = 278, 738
    g.line(b1_x, 58, b1_x, 238, N4, 1.1, dash=DASH)
    g.text(b1_x, 54, "ALL PAUSED", 9.5, 600, N4, "middle", mono=True)
    g.line(b2_x, 58, b2_x, 238, G4, 1.1, dash=DASH)
    g.text(b2_x, 54, "COMMITTED", 9.5, 600, G5, "middle", mono=True)

    bar(122, 64, 148, 34, "Abort + Drain", "PROPOSE -> READY", fill=R1, stroke=R4, tcol=R5)
    bar(286, 64, 88, 34, "Gather+Plan", "+ digest", fill=WHITE, stroke=INK2, tcol=INK)
    bar(658, 64, 72, 34, "Mask+EPLB", "INSTALLED", fill=G1, stroke=G4, tcol=G5)

    bar(380, 108, 86, 34, "KV Shrink", "suspend pool", fill=WHITE, stroke=INK2, tcol=INK)
    bar(472, 108, 86, 34, "VMM Remap", "a2a + host", fill=WHITE, stroke=INK2, tcol=INK)

    bar(564, 152, 88, 34, "Back + Copy", "1-2.3 s ring", fill=G1, stroke=G4, tcol=G5)

    bar(746, 196, 174, 34, "Full Survivor Recompute", "2-5 s R1 + Rank-0 replay", fill=R1, stroke=R4, tcol=R5)

    g.arrow(270, 81, 286, 81, INK2, 1.2)
    g.arrow(374, 81, 380, 122, INK2, 1.2)
    g.arrow(466, 125, 472, 125, INK2, 1.2)
    g.arrow(558, 125, 564, 166, INK2, 1.2)
    g.arrow(652, 169, 658, 84, INK2, 1.2)
    g.arrow(730, 81, 746, 210, G4, 1.2)

    g.text(36, 253, "Bottleneck: every INSTALL step runs serially, then full KV recompute stalls survivors for 2-5 s post-commit.", 11.2, 500, INK2)

    # --- PANEL B: PRODUCTION (PIPELINED & ASYNC) ---
    g.rect(20, 278, 920, 248, fill=WHITE, stroke=G4, sw=1.4, rx=8)
    g.text(36, 300, "B. PRODUCTION (PIPELINED & ASYNC)  --  OVERLAP INSTALL STREAMS + 1-STEP CURSOR REWIND", 11.4, 600, G5, mono=True, tracking=0.2)

    lanes_b = [("Control", 328), ("Mem / VMM", 372), ("Weights", 416), ("Requests", 460)]
    for name, ly in lanes_b:
        g.text(36, ly + 21, name, 11, 600, MUTED, mono=True)
        g.line(118, ly + 17, 924, ly + 17, RULE, 0.7, dash="2,3")

    pb1_x, pb2_x = 278, 622
    g.line(pb1_x, 322, pb1_x, 502, N4, 1.1, dash=DASH)
    g.text(pb1_x, 318, "ALL PAUSED", 9.5, 600, N4, "middle", mono=True)
    g.line(pb2_x, 322, pb2_x, 502, G4, 1.1, dash=DASH)
    g.text(pb2_x, 318, "COMMITTED", 9.5, 600, G5, "middle", mono=True)

    bar(122, 328, 148, 34, "Abort + Drain", "PROPOSE -> READY", fill=R1, stroke=R4, tcol=R5)
    bar(286, 328, 88, 34, "Gather+Plan", "+ digest", fill=WHITE, stroke=INK2, tcol=INK)
    bar(540, 328, 74, 34, "Mask+Flip", "INSTALLED", fill=G1, stroke=G4, tcol=G5)

    bar(380, 372, 152, 34, "KV Shrink || VMM Remap", "parallel streams", fill=G1, stroke=G4, tcol=G5)
    bar(418, 416, 178, 34, "Layer-Pipelined Async DMA", "Peer GPU -> Ring -> NVMe GDS", fill=G1, stroke=G4, tcol=G5)

    bar(630, 460, 126, 34, "1-Step KV Rewind", "ms (no recompute)", fill=G1, stroke=G4, tcol=G5)
    bar(764, 460, 160, 34, "Async Request Migration", "Dynamo Frontend off-path", fill=SURFACE, stroke=INK2, tcol=INK, dash=DASH)

    g.arrow(270, 345, 286, 345, INK2, 1.2)
    g.arrow(374, 345, 380, 386, G4, 1.2)
    g.arrow(412, 406, 418, 430, G4, 1.2)
    g.arrow(532, 389, 540, 348, G4, 1.2)
    g.arrow(596, 433, 606, 362, G4, 1.2)
    g.arrow(614, 345, 630, 474, G4, 1.2)

    g.text(36, 515, "Saved: ~1-2 s inside INSTALL (stream overlap + layer DMA) and ~2-5 s post-commit (1-step rewind + async migration).", 11.2, 600, G5)

    save(g, "arch10_failover_pipeline")


# ==============================================================================
# Diagram 11: Rejoin Profiler View (Sequential MVP vs. Pre-Staged Production)
# ==============================================================================
def make_rejoin_pipeline():
    W, H = 960, 472
    g = Svg(W, H)

    def bar(x, y, w, h, label, sub=None, fill=WHITE, stroke=INK2, tcol=INK, dash=None):
        g.rect(x, y, w, h, fill=fill, stroke=stroke, sw=1.3, rx=4, dash=dash)
        if sub:
            g.text(x + w / 2, y + h * 0.40, label, 11.2, 600, tcol, "middle")
            g.text(x + w / 2, y + h * 0.78, sub, 9.8, 400, MUTED, "middle")
        else:
            g.centered(x, y, w, h, label, 11.2, 600, tcol)

    # --- PANEL A: TODAY (SEQUENTIAL MVP) ---
    g.rect(20, 14, 920, 212, fill=SURFACE, stroke=BORDER, sw=1.2, rx=8)
    g.text(36, 36, "A. TODAY (SEQUENTIAL REJOIN)  --  0.25-1.21 S R1 PAUSE  (UP TO 6.5 S M3 ON LONG PREFILL)", 11.4, 600, INK, mono=True, tracking=0.2)

    lanes_a = [("Survivors", 54), ("Joiner", 100), ("Queue / KV", 146)]
    for name, ly in lanes_a:
        g.text(36, ly + 21, name, 11, 600, MUTED, mono=True)
        g.line(122, ly + 17, 924, ly + 17, RULE, 0.7, dash="2,3")

    bar(126, 54, 240, 34, "Serving N-K", "uninterrupted", fill=G1, stroke=G4, tcol=G5)
    bar(372, 54, 128, 34, "Wait In-Flight Step", "up to 6.5 s M3", fill=R1, stroke=R4, tcol=R5)
    bar(506, 54, 188, 34, "Sync INSTALL Pause", "remap + mask + EPLB reset", fill=WHITE, stroke=INK2, tcol=INK)
    bar(700, 54, 220, 34, "Serving N", "full throughput", fill=G1, stroke=G4, tcol=G5)

    bar(126, 100, 240, 34, "1-Rank Isolated Boot", "cold ~4m (108 s warm)", fill=WHITE, stroke=N3, tcol=INK, dash=DASH)
    bar(506, 100, 188, 34, "Import Handles + Home", "join N-rank group", fill=WHITE, stroke=INK2, tcol=INK)

    bar(556, 146, 138, 34, "Rank-0 Queue Handoff", "sync collective", fill=R1, stroke=R4, tcol=R5)
    bar(736, 146, 184, 34, "Next Step: Unback + KV Grow", "suspends KV pools", fill=WHITE, stroke=N3, tcol=INK)

    g.arrow(366, 117, 372, 74, INK2, 1.2)
    g.arrow(500, 71, 506, 71, INK2, 1.2)
    g.arrow(694, 71, 700, 71, G4, 1.2)
    g.text(36, 211, "Pause dominated by waiting for a long monolithic prefill step + synchronous handle remap & queue handoff.", 11.2, 500, INK2)

    # --- PANEL B: PRODUCTION (PRE-STAGED & ASYNC) ---
    g.rect(20, 242, 920, 214, fill=WHITE, stroke=G4, sw=1.4, rx=8)
    g.text(36, 264, "B. PRODUCTION (PRE-STAGED REJOIN)  --  SUB-100 MS STEP-BOUNDARY FLIP + ASYNC RAMP", 11.4, 600, G5, mono=True, tracking=0.2)

    lanes_b = [("Survivors", 282), ("Joiner", 328), ("Queue / KV", 374)]
    for name, ly in lanes_b:
        g.text(36, ly + 21, name, 11, 600, MUTED, mono=True)
        g.line(122, ly + 17, 924, ly + 17, RULE, 0.7, dash="2,3")

    bar(126, 282, 388, 34, "Serving N-K  (chunked prefill: step < 50 ms)", "background handle exchange while serving", fill=G1, stroke=G4, tcol=G5)
    bar(520, 282, 112, 34, "Flip Mask+Plan", "< 100 ms pause", fill=WHITE, stroke=G4, tcol=G5)
    bar(638, 282, 282, 34, "Serving N", "full throughput", fill=G1, stroke=G4, tcol=G5)

    bar(126, 328, 196, 34, "Fast Boot (GMS / Snapshot)", "~2-5 s same GPU / GDS spare", fill=G1, stroke=G4, tcol=G5)
    bar(328, 328, 186, 34, "Pre-Stage Handles + Maps", "mask bit = 0 (off-path)", fill=SURFACE, stroke=G4, tcol=G5, dash=DASH)

    bar(638, 374, 138, 34, "Dynamo KV Router", "async traffic ramp", fill=G1, stroke=G4, tcol=G5)
    bar(784, 374, 136, 34, "Async Unback+Grow", "no pool suspend", fill=SURFACE, stroke=INK2, tcol=INK, dash=DASH)

    g.arrow(322, 345, 328, 345, G4, 1.2)
    g.arrow(514, 299, 520, 299, G4, 1.2)
    g.arrow(514, 345, 520, 304, G4, 1.2)
    g.arrow(632, 299, 638, 299, G4, 1.2)
    g.arrow(632, 304, 638, 388, G4, 1.2)

    g.text(36, 441, "Safe pre-staging: joiner imports fabric handles while mask bit=0; external KV router removes Rank-0 queue handoff.", 11.2, 600, G5)

    save(g, "arch11_rejoin_pipeline")


if __name__ == "__main__":
    make_whole_system()
    make_vmm_lifecycle()
    make_protocol()
    make_dynamo_domains()
    make_seams_map()
    make_abort_and_cutoff()
    make_tiered_restore()
    make_host_collectives()
    make_step_rollback()
    make_failover_pipeline()
    make_rejoin_pipeline()
