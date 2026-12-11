# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark figures 10 to 17 of DESIGN_DOC.md (clean, headerless editorial SVG).

Cohesive with svg_diagrams.py: uniform 800 px width, Inter + JetBrains Mono,
no slide headers, quiet hairlines, NVIDIA-emerald primary accent.

Run: PYTHONPATH=/tmp/svg_env /usr/bin/python3 -B .wideep-ft-runs/claude/design/svg_charts.py
"""
import collections
import csv
import glob
import json
import math
import os
import re
import statistics
import subprocess
from xml.sax.saxutils import escape

import resvg_py
from fontTools.ttLib import TTFont

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FONTS = os.path.join(HERE, "fonts")
OUT = os.path.join(HERE, "figures")
EVIDENCE = os.path.join(HERE, "..", "evidence")
FINAL2 = os.path.join(EVIDENCE, "final2-digest")
OPEN_LOOP = os.path.join(EVIDENCE, "final4-readouts", "pack-verdicts",
                         "pack-OLHR-9426291__s0__g0__01-none-timeline__open_loop_timeline.json")

W, L, R = 800, 28, 772
WHITE = "#FFFFFF"

INK = "#18181B"
INK2 = "#3F3F46"
MUTED = "#71717A"
TICK = "#52525B"
GRID = "#ECEEF2"
AXIS = "#CBD5E1"
ZERO = "#94A3B8"

GREEN = "#2F7D18"
GREEN_DARK = "#1B4D0E"
GREEN_MID = "#7CC060"
GREEN_SOFT = "#EAF5E4"
BLUE = "#3B6EA5"
BLUE_DARK = "#254C75"
SLATE_LIGHT = "#CBD5E1"
SLATE_MID = "#94A3B8"
SLATE_DARK = "#64748B"
RED = "#C83E3E"
RED_DARK = "#A32828"

# Unified fill + stroke bar tokens matching svg_diagrams.py & OpenAI bar-chart aesthetic
G_BAR = ("#CBEBC0", GREEN)
GL_BAR = ("#EAF5E4", "#5A9B43")
B_BAR = ("#DCEAF9", BLUE)
SL_BAR = ("#F4F5F7", "#94A3B8")
SM_BAR = ("#E2E8F0", SLATE_DARK)
SH_BAR = ("#B4C2D3", SLATE_DARK)
GRAY_RAMP = (("#F4F4F5", "#71717A"), ("#D4D4D8", "#52525B"), ("#A1A1AA", "#52525B"), ("#71717A", "#3F3F46"),
             ("#3F3F46", "#18181B"))
N_BAR = ("#D4D4D8", "#3F3F46")

LABEL, GROUP, VALUE = 12.5, 13.0, 12.0
MODES = (("none", "EPLB off"), ("offline", "EPLB offline"), ("online", "EPLB online"))
MODELS = (("r1", "DeepSeek-R1", "R1"), ("m3", "MiniMax-M3.1-Flash", "M3.1"))
P1S_CODE = {"r1": "R1", "m3": "DS"}

# ---------------------------------------------------------------------------------------------------------- data


def median(vals):
    v = sorted(vals)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def failover_rows(model):
    rows = []
    with open(os.path.join(DATA, f"{model}_failover_table.md")) as f:
        for line in f:
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if c[0] == "job" or not c[0]:
                continue
            med = [float(c[i].split("/")[1]) / 1e3 for i in (12, 13, 14, 15)]
            rows.append(dict(job=c[0], mode=c[1], kind=c[3], lost=len(c[4].split("+")), commit=float(c[5]),
                             shrink=med[0], remap=med[1], back=med[2], load=med[3], pct=float(c[20]),
                             healthy=float(c[19])))
    return rows


def first_gen(model):
    with open(os.path.join(DATA, "failover.v2.csv" if model == "r1" else "m3_failover.v2.csv")) as f:
        return [(r["kind"], r["mode"], float(r["kill_to_commit_s"]),
                 (float(r["kill_to_first_gen_step_end_ms_lo_clamped"]) + float(r["kill_to_first_gen_step_end_ms_hi"]))
                 / 2e3) for r in csv.DictReader(f)]


def final_first_token(model):
    """Kill -> first token of the failover phases chart's EPLB-off bar."""
    with open(os.path.join(DATA, "failover_phases_final.csv")) as f:
        return {r["kind"]: float(r["first_token_s"]) for r in csv.DictReader(f)
                if r["model"] == model and r["mode"] == "none" and r["kind"] in ("crash", "node")}


RESTART_PHASES = {"r1": "r1_local_restart_phases.csv", "m3": "m31_local_restart_phases.csv"}


def restart_parts(model):
    """Phases of the median full restart with fault tolerance off, from tools/restart_cache_phases.py."""
    with open(os.path.join(DATA, RESTART_PHASES[model])) as f:
        seg = {r["phase"]: float(r["seconds"]) for r in csv.DictReader(f)}
    parts = [seg["Relaunch"], seg["Load weights"], seg["Size KV cache and capture graphs"]]
    assert abs(sum(parts) - seg["total"]) <= 0.2, (model, parts, seg["total"])
    return parts


def replacement_parts(model):
    """Phases of the EPLB-off rank-crash replacement whose total is the median of its three failures."""
    with open(os.path.join(DATA, "replacement_startup_phases.csv")) as f:
        rows = [r for r in csv.DictReader(f)
                if (r["model"], r["mode"], r["kind"]) == ({"r1": "r1", "m3": "m31"}[model], "none", "crash")
                and r["failure"].isdigit()]
    assert len(rows) == 3, (model, len(rows))
    r = sorted(rows, key=lambda r: float(r["total_s"]))[1]
    parts = [float(r["relaunch_s"]), float(r["load_weights_s"]),
             float(r["kv_and_graphs_s"]) + float(r["wait_for_admission_s"]) + float(r["other_s"])]
    assert abs(sum(parts) - float(r["total_s"])) <= 0.2, (model, parts, r["total_s"])
    return parts


def failover_phases(model, kind, mode):
    """One bar of the failover phases chart: the slowest restoring survivor's restore phases, then the rest of
    kill -> COMMIT, then COMMIT -> first token (the median fault for odd n, the mean of the two middle faults for
    even n)."""
    with open(os.path.join(DATA, "failover_phases_final.csv")) as f:
        r = next(r for r in csv.DictReader(f) if (r["model"], r["kind"], r["mode"]) == (model, kind, mode))
    end = float(r["first_token_s"])
    parts = [float(r[k]) for k in ("kv_remap_s", "back_s", "load_s", "agreement_s", "recompute_s")]
    assert min(parts) >= 0 and abs(sum(parts) - end) <= 1e-3, (model, kind, mode, parts, end)
    assert abs(sum(parts[:4]) - float(r["commit_s"])) <= 1e-3, (model, kind, mode)
    return parts, end


def healthy_deltas():
    arms = collections.defaultdict(lambda: collections.defaultdict(list))
    strict = {}
    with open(os.path.join(DATA, "p1s_healthy.csv")) as f:
        for r in csv.DictReader(f):
            load = int(r["load"])
            key = (r["model"], r["mode"], load, r["shard"])
            metric = float(r["output_throughput"]) if load == 128 else (1000.0 / float(r["p50_tpot_ms"]))
            arms[key][r["arm"]].append(metric)
            strict[key] = strict.get(key, True) and r["strict_valid"].strip() == "1"
    strict_shards = collections.defaultdict(set)
    for (code, mode, _, shard), ok in strict.items():
        if ok:
            strict_shards[(code, mode)].add(shard)
    out, used, runs, per_shard = {}, {}, {}, {}
    for model, _, _ in MODELS:
        code = P1S_CODE[model]
        for mode, _ in MODES:
            only_strict = len(strict_shards[(code, mode)]) >= 2
            for load in (4, 128):
                shards = [a for k, a in arms.items()
                          if k[:3] == (code, mode, load) and a.get("ft") and a.get("main")
                          and (strict[k] or not only_strict)]
                vals = [100.0 * (median(a["ft"]) / median(a["main"]) - 1.0) for a in shards]
                if vals:
                    out[(model, mode, load)] = median(vals)
                    used[(model, mode, load)] = (len(vals), only_strict)
                    runs[(model, mode, load)] = [100.0 * (v / median(a["main"]) - 1.0)
                                                 for a in shards for v in a["ft"]]
                    per_shard[(model, mode, load)] = vals
    return out, used, runs, per_shard


def healthy_shards():
    _, _, runs, per_shard = healthy_deltas()
    out = {}
    for key, vals in per_shard.items():
        mean = sum(vals) / len(vals)
        assert abs(mean - sum(runs[key]) / len(runs[key])) < 1e-9, (key, vals, runs[key])
        out[key] = (mean, vals)
    return out


def gsm_rows():
    vals, passes, acc = {}, {}, collections.defaultdict(dict)
    with open(os.path.join(FINAL2, "gsm.csv")) as f:
        for r in csv.DictReader(f):
            model = "r1" if r["scope"].startswith("DeepSeek-R1") else "m3"
            passes[model] = int(re.search(r"(\d+) passes per question", r["scope"]).group(1))
            if r["item"].endswith(" accuracy"):
                acc[model][r["item"].split()[0]] = float(r["value"].rstrip("%"))
            if r["mean_pp"]:
                vals[(model, r["item"])] = ((float(r["mean_pp"]), float(r["lower_bound_pp"]), float(r["margin_pp"])),
                                            (r["mean_pp"], r["lower_bound_pp"]))
    return vals, passes, acc


# ---------------------------------------------------------------------------------------------------------- svg

INTER = {400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}
_METRICS = {}
FORBIDDEN = ("\u2013", "\u2014")


def text_width(s, size, weight=400, mono=False):
    key = ("mono" if mono else "inter", weight)
    if key not in _METRICS:
        path = "JetBrainsMono-Medium.ttf" if mono else f"Inter-{INTER[weight]}.ttf"
        font = TTFont(os.path.join(FONTS, path))
        _METRICS[key] = (font.getBestCmap(), font["hmtx"].metrics, font["head"].unitsPerEm)
    cmap, hmtx, upem = _METRICS[key]
    return sum(hmtx[cmap.get(ord(ch), cmap[ord("?")])][0] for ch in s) * size / upem


def fmt_minus(s):
    return s.replace("-", "\u2212")


def fmt2(v):
    r = (int(abs(v) * 100 + 0.5000001) / 100.0) * (-1 if v < 0 else 1)
    return f"{r:+.2f}"


def overlap(a, b, tol=0.5):
    return min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items, self.defs, self.nclip = w, h, [], [], 0
        self.texts, self.bars, self.guards = [], [], []

    def add(self, s):
        self.items.append(s)

    def rect(self, x, y, w, h, fill, rx=0, **kw):
        extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(w, 0):.2f}" height="{max(h, 0):.2f}" rx="{rx}" '
                 f'fill="{fill}"{extra}/>')

    def rrect_right(self, x, y, w, h, rx):
        r = min(rx, max(w, 0.0) / 2.0, h / 2.0)
        return (f"M {x:.2f} {y:.2f} H {x + w - r:.2f} "
                f"A {r:.2f} {r:.2f} 0 0 1 {x + w:.2f} {y + r:.2f} "
                f"V {y + h - r:.2f} "
                f"A {r:.2f} {r:.2f} 0 0 1 {x + w - r:.2f} {y + h:.2f} "
                f"H {x:.2f} Z")

    def bar(self, x, y, w, h, fill, rx=4, stroke=None, sw=1.15, flat_left=False, **kw):
        if isinstance(fill, tuple):
            fill, stroke = fill
        if flat_left:
            d = self.rrect_right(x, y, max(w, 0.0), h, rx)
            st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
            self.add(f'<path d="{d}" fill="{fill}"{st}/>')
        else:
            if stroke:
                kw["stroke"] = stroke
                kw["stroke_width"] = sw
            self.rect(x, y, w, h, fill, rx, **kw)
        self.bars.append((x, y, x + w, y + h))

    def guard(self, x, y0, y1):
        self.guards.append((x - 1, y0, x + 1, y1))

    def line(self, x1, y1, x2, y2, stroke, width=1.0, dash=None, cap="butt"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" '
                 f'stroke-width="{width}" stroke-linecap="{cap}"{d}/>')

    def text(self, x, y, s, size=12.0, weight=400, fill=INK, anchor="start", halo=False, mono=False, inside=False,
             tracking=0.0, tabular=False):
        base = y + 0.36 * size
        h = f' stroke="{WHITE}" stroke-width="3.5" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        ls = f' letter-spacing="{tracking * size:.3f}"' if tracking else ""
        tn = ' font-feature-settings="&quot;tnum&quot;"' if tabular else ""
        family, wt = ("JetBrains Mono", 500) if mono else ("Inter", weight)
        self.add(f'<text xml:space="preserve" x="{x:.2f}" y="{base:.2f}" font-family="{family}" font-size="{size}" '
                 f'font-weight="{wt}" fill="{fill}" text-anchor="{anchor}"{ls}{tn}{h}>{escape(s)}</text>')
        w = text_width(re.sub(r"\d", "0", s) if tabular else s, size, wt, mono) + tracking * size * (len(s) - 1)
        x0 = {"start": x, "end": x - w, "middle": x - w / 2}[anchor]
        self.texts.append(((x0, y - 0.4 * size, x0 + w, y + 0.4 * size), s, inside))
        return x0 + w

    def clip_round(self, x, y, w, h, rx, flat_left=False):
        self.nclip += 1
        cid = f"c{self.nclip}"
        if flat_left:
            d = self.rrect_right(x, y, max(w, 0.0), h, rx)
            self.defs.append(f'<clipPath id="{cid}"><path d="{d}"/></clipPath>')
        else:
            self.defs.append(f'<clipPath id="{cid}"><rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                             f'rx="{rx}"/></clipPath>')
        return cid

    def stacked_h(self, x, y, h, widths, colors, rx=4, sep=True, outline=None, flat_left=False,
                  dash=None, opacity=1.0):
        total = sum(widths)
        cid = self.clip_round(x, y, total, h, rx, flat_left=flat_left)
        op = f' fill-opacity="{opacity:.2f}"' if opacity < 0.999 else ""
        self.add(f'<g clip-path="url(#{cid})"{op}>')
        cx = x
        seps = []
        strokes = []
        for idx, (w, col) in enumerate(zip(widths, colors)):
            fill, st = col if isinstance(col, tuple) else (col, None)
            strokes.append(st)
            self.rect(cx, y, w + 0.4, h, fill)
            if sep and idx > 0 and w > 0.5:
                seps.append((cx, st or WHITE))
            cx += w
        self.add("</g>")
        for sx, st in seps:
            self.line(sx, y + 0.6, sx, y + h - 0.6, st, 0.9)
        border = outline or next((s for s in reversed(strokes) if s), None)
        if border:
            da = f' stroke-dasharray="{dash}"' if dash else ""
            if flat_left:
                d = self.rrect_right(x, y, total, h, rx)
                self.add(f'<path d="{d}" fill="none" stroke="{border}" stroke-width="1.15"{da}/>')
            else:
                self.rect(x, y, total, h, "none", rx, stroke=border, stroke_width=1.15)
        self.bars.append((x, y, x + total, y + h))

    def key(self, items, y=22.0, size=12.0, gap=16.0, x=L):
        for kind, color, label in items:
            if kind == "box":
                fill, st = color if isinstance(color, tuple) else (color, color)
                self.add(f'<rect x="{x:.2f}" y="{y - 5.5:.2f}" width="11" height="11" rx="2.5" fill="{fill}" '
                         f'stroke="{st}" stroke-width="1.15"/>')
                x += 17
            elif kind == "dot":
                if isinstance(color, tuple):
                    self.add(f'<circle cx="{x + 5:.2f}" cy="{y:.2f}" r="4.8" fill="{color[0]}" '
                             f'stroke="{color[1]}" stroke-width="1.3"/>')
                else:
                    self.add(f'<circle cx="{x + 5:.2f}" cy="{y:.2f}" r="4.8" fill="{color}"/>')
                x += 15
            elif kind == "line":
                self.line(x, y, x + 20, y, color, 2.0, cap="round")
                x += 26
            elif kind == "dash":
                self.line(x, y, x + 18, y, color, 1.3, dash="4 3")
                x += 24
            elif kind == "tick":
                self.line(x + 2, y - 6, x + 2, y + 6, color, 1.6)
                x += 10
            elif kind == "ci":
                self.line(x, y, x + 20, y, color, 1.8)
                self.line(x, y - 4, x, y + 4, color, 1.8)
                self.line(x + 20, y - 4, x + 20, y + 4, color, 1.8)
                self.add(f'<circle cx="{x + 10:.2f}" cy="{y:.2f}" r="3.8" fill="{color}" '
                         f'stroke="{WHITE}" stroke-width="1.4"/>')
                x += 27
            x = self.text(x, y, label, size, 400, INK2) + gap
        assert x - gap <= self.w - 18, ("key overflows", x, self.w)

    def audit(self, name):
        for i, (a, sa, ia) in enumerate(self.texts):
            for ch in FORBIDDEN:
                assert ch not in sa, (name, "forbidden character", repr(ch), sa)
            assert not re.search(r"\bmain\b", sa, re.I), (name, "branch jargon", sa)
            assert "bonferroni" not in sa.lower(), (name, "stats jargon in png", sa)
            assert "ni margin" not in sa.lower(), (name, "ni jargon in png", sa)
            assert "*" not in sa, (name, "asterisk in png", sa)
            assert a[0] >= 4 and a[2] <= self.w - 4, (name, "text outside canvas", sa, a)
            for b, sb, _ in self.texts[i + 1:]:
                assert not overlap(a, b), (name, "text collision", sa, sb)
            if not ia:
                for b in self.bars:
                    assert not overlap(a, b), (name, "text on a bar", sa, b)
            for g in self.guards:
                assert not overlap(a, g, 0.0), (name, "text crosses a reference line", sa, g)

    def render(self, name):
        self.audit(name)
        body = "\n".join(self.items)
        pats = (
            '<pattern id="hatch_slate" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect width="6" height="6" fill="#E8EDF3"/>'
            '<line x1="0" y1="0" x2="0" y2="6" stroke="#C5CFDC" stroke-width="1.7"/></pattern>'
            '<pattern id="hatch_gray" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect width="5" height="5" fill="#FFFFFF"/>'
            '<line x1="0" y1="0" x2="0" y2="5" stroke="#A1A1AA" stroke-width="1.6"/></pattern>'
        )
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}">\n<defs>{pats}{"".join(self.defs)}</defs>\n'
               f'<rect width="{self.w}" height="{self.h}" fill="{WHITE}"/>\n{body}\n</svg>\n')
        for ch in FORBIDDEN:
            assert ch not in svg, (name, repr(ch))
        with open(os.path.join(OUT, f"{name}.svg"), "w") as f:
            f.write(svg)
        png = resvg_py.svg_to_bytes(svg_string=svg, zoom=3, font_dirs=[FONTS], font_family="Inter")
        with open(os.path.join(OUT, f"{name}.png"), "wb") as f:
            f.write(bytes(png))


def x_axis(s, x0, x1, y, ticks, sx, labels, size=11.0):
    s.line(x0, y, x1, y, AXIS, 1.0)
    for t, lab in zip(ticks, labels):
        xx = sx(t)
        s.line(xx, y, xx, y + 3.5, AXIS, 1.0)
        s.text(xx, y + 4 + size, lab, size, mono=True, fill=TICK, anchor="middle")


# ==========================================================================
# fig10: Linear Horizontal Bar Chart — Recovery vs. Full Restart
# ==========================================================================
HANG_TIMEOUT_S = 60.0
BAR_GAP = 4.5

def fig10():
    s = Svg(W, 240)
    s.key([("box", GRAY_RAMP[0], "Relaunch"),
           ("box", GRAY_RAMP[1], "Load weights"),
           ("box", GRAY_RAMP[2], "Size KV cache and capture graphs")], y=22, size=SMALL, gap=18)

    bar_h = 24.0
    pitch = bar_h + BAR_GAP
    y2 = 84.0 + pitch + bar_h + 38.0
    ys = (84.0, 84.0 + pitch, y2, y2 + pitch)
    y_top, y_axis = ys[0] - bar_h / 2 - 6.0, ys[3] + bar_h / 2 + 12.0
    row_labels = (("crash", "Rank crash", 400), ("node", "Node-process loss", 400),
                  ("replacement", "Replacement startup", 400), (None, "Full restart", 400))
    for (_, lab, wt), yy in zip(row_labels, ys):
        s.text(L, yy, lab, SMALL, wt, INK)

    ticks = [0, 2, 4, 6]
    panels = ((MODELS[0], 170.0, 410.0), (MODELS[1], 466.0, 706.0))
    plotted = {}
    for (model, mname, _), x0, x1 in panels:
        bx = x0
        sc = lambda m, x0=x0, x1=x1: x0 + (x1 - x0) * m / ticks[-1]  # noqa: E731
        s.text(x0, 52, MODEL_SHORT[model], SMALL, 600, INK)
        for t in ticks[1:]:
            s.line(sc(t), y_top, sc(t), y_axis, GRID, 1.0)
        vals = final_first_token(model)

        for (kind, _, _), yy in zip(row_labels, ys):
            top = yy - bar_h / 2
            if kind == "replacement":
                rp = replacement_parts(model)
                ws = [sc(p / 60.0) - sc(0.0) for p in rp]
                s.stacked_h(bx, top, bar_h, ws, GRAY_RAMP[:3], rx=4, sep=True, outline=INK2, flat_left=True)
                s.text(bx + sum(ws) + 8, yy, f"{sum(rp) / 60:.1f} min", SMALL, 600, INK, halo=True)
                plotted[(model, "replacement")] = [round(p, 1) for p in rp]
            elif kind is None:
                parts = restart_parts(model)
                total = sum(parts)
                tot_w = sc(total / 60.0) - bx
                ws = [tot_w * (p / total) for p in parts]
                s.stacked_h(bx, top, bar_h, ws, GRAY_RAMP[:3], rx=4, sep=True,
                            outline=INK2, flat_left=True)
                s.text(bx + sum(ws) + 8, yy, f"{total / 60:.1f} min", SMALL, 600, INK, halo=True)
                plotted[(model, "baseline")] = round(total, 1)
                plotted[(model, "baseline_parts")] = [round(p, 1) for p in parts]
            else:
                val = vals[kind]
                w_bar = max(2.5, sc(val / 60.0) - bx)
                s.bar(bx, top, w_bar, bar_h, NEUTRAL, rx=2.5, flat_left=True)
                s.text(bx + w_bar + 8, yy, f"{val:.1f} s", SMALL, 600, INK, halo=True)
                plotted[(model, kind)] = round(val, 3)

        x_axis(s, x0, x1, y_axis, ticks, sc, [str(t) for t in ticks], size=SMALL)
        s.line(x0, y_top, x0, y_axis, ZERO, 1.0)
        s.text((x0 + x1) / 2, y_axis + 36, "Minutes since the fault", SMALL, 400, MUTED, anchor="middle")

    s.h = int(y_axis + 50)
    s.render("fig10_recovery_vs_restart")
    return plotted


# ==========================================================================
# fig11: Horizontal Stacked Phase Breakdown — Initial Failover Pause
# ==========================================================================
PHASES = (
    ("KV cache and buffer remap", GRAY_RAMP[0]),
    ("Spare-slot backing", GRAY_RAMP[1]),
    ("Weight copies", GRAY_RAMP[2]),
    ("Agreement", GRAY_RAMP[3]),
    ("Recompute after commit", GRAY_RAMP[4]),
)
SMALL = 13.5


def fig11():
    s = Svg(W, 376)
    s.key([("box", col, lab) for lab, col in PHASES[:3]], y=22, size=SMALL, gap=18)
    s.key([("box", col, lab) for lab, col in PHASES[3:]], y=44, size=SMALL, gap=18)

    bar_h = 22.0
    pitch = bar_h + BAR_GAP
    group_head, group_gap = 25.0, 26.0
    head_y = 74.0
    rows, y = [], 100.0
    for model, mname, _ in MODELS:
        hy = y
        y += group_head
        ys = []
        for mode, mlabel in MODES:
            ys.append((mode, mlabel, y))
            y += pitch
        rows.append((model, mname, hy, ys))
        y += group_gap - pitch + bar_h
    y_axis = rows[-1][3][-1][2] + bar_h / 2 + 12.0
    first_top = rows[0][3][0][2] - bar_h / 2 - 6.0

    ticks = [0, 1, 2, 3, 4, 5]
    cols = (("crash", "Rank crash", 5.0, 176.0, 448.0),
            ("node", "Node-process loss", 5.0, 496.0, 768.0))

    for model, mname, hy, ys in rows:
        s.text(L, hy, MODEL_SHORT[model], SMALL, 600, INK)
        for _, mlabel, yy in ys:
            s.text(L + 10, yy, mlabel, SMALL, 400, INK2)

    plotted = {}
    for kind, title, max_t, c0, c1 in cols:
        bx = c0
        sc = lambda v, c0=c0, c1=c1, max_t=max_t: c0 + (c1 - c0) * v / max_t  # noqa: E731
        s.text(c0, head_y, title, SMALL, 600, INK)
        for t in ticks[1:]:
            s.line(sc(t), first_top, sc(t), y_axis, GRID, 1.0)
        for model, _, _, ys in rows:
            for mode, _, yy in ys:
                parts, end = failover_phases(model, kind, mode)
                plotted[(model, kind, mode)] = (tuple(round(p, 3) for p in parts), round(end, 3))
                tot_w = max(8.0, sc(end) - bx)
                sum_p = sum(parts)
                widths = [tot_w * (p / sum_p) for p in parts]
                top = yy - bar_h / 2
                s.stacked_h(bx, top, bar_h, widths, [col for _, col in PHASES], rx=4, sep=True, outline=INK2,
                            flat_left=True)
                s.text(bx + sum(widths) + 8, yy, f"{end:.1f}", SMALL, 600, INK, halo=True)
        s.line(c0, first_top, c0, y_axis, ZERO, 1.1)
        x_axis(s, c0, c1, y_axis, ticks, sc, [str(t) for t in ticks], size=SMALL)
        s.text((c0 + c1) / 2, y_axis + 36, "Seconds since the fault", SMALL, 400, MUTED, anchor="middle")

    s.h = int(y_axis + 50)
    s.render("fig11_failover_phases")
    return plotted


REJOIN_PHASES = (("KV cache and buffer remap", "kv_cache_ms"), ("Weight copies", "weight_copies_ms"),
                 ("Coordination", "coordination_ms"))
REJOIN_COLORS = (GRAY_RAMP[0], GRAY_RAMP[2], GRAY_RAMP[3])


def rejoin_phases(model, kind, mode):
    code = {"m3": "m31"}.get(model, model)
    with open(os.path.join(DATA, "rejoin_phases_final_cells.csv")) as f:
        r = next(r for r in csv.DictReader(f)
                 if (r["model"], r["eplb"], r["kind"], r["conc"]) == (code, mode, kind, "512"))
    parts = [float(r[k]) / 1e3 for _, k in REJOIN_PHASES[:2]]
    end = float(r["total_ms"]) / 1e3
    parts.append(end - sum(parts))
    assert abs(parts[2] * 1e3 - float(r["coordination_ms"]) - float(r["spare_slot_backing_ms"])) <= 1.0, (
        model, kind, mode)
    return parts, end, int(r["n"])


def fig_rejoin_phases():
    colors = REJOIN_COLORS
    s = Svg(W, 300)
    bar_h = 22.0
    pitch = bar_h + BAR_GAP
    group_head, group_gap = 25.0, 26.0
    head_y = 52.0
    with open(os.path.join(DATA, "rejoin_phases_final_cells.csv")) as f:
        data = list(csv.DictReader(f))
    present = {r["eplb"] for r in data if r["conc"] == "512"}
    modes = [(mode, mlabel) for mode, mlabel in MODES if mode in present]
    cells = [rejoin_phases(model, kind, mode)
             for model, _, _ in MODELS for kind in ("crash", "node") for mode, _ in modes]
    max_end = max(end for _, end, _ in cells)
    # The KV segment is a few pixels wide, so its key entry carries its largest value.
    kv_max = math.ceil(max(parts[0] for parts, _, _ in cells) * 100) / 100
    labels = [f"{REJOIN_PHASES[0][0]} (under {kv_max:g} s)"] + [lab for lab, _ in REJOIN_PHASES[1:]]
    s.key([("box", col, lab) for lab, col in zip(labels, colors)], y=22, size=SMALL, gap=18)
    max_t = math.ceil(max_end / 0.5) * 0.5
    ticks = [i * 0.5 for i in range(int(max_t / 0.5) + 1)]
    rows, y = [], 78.0
    for model, mname, _ in MODELS:
        hy = y
        y += group_head
        ys = []
        for mode, mlabel in modes:
            ys.append((mode, mlabel, y))
            y += pitch
        rows.append((model, mname, hy, ys))
        y += group_gap - pitch + bar_h
    y_axis = rows[-1][3][-1][2] + bar_h / 2 + 12.0
    first_top = rows[0][3][0][2] - bar_h / 2 - 6.0
    cols = (("crash", "Rank crash", max_t, 176.0, 448.0), ("node", "Node-process loss", max_t, 496.0, 768.0))
    for model, mname, hy, ys in rows:
        s.text(L, hy, MODEL_SHORT[model], SMALL, 600, INK)
        for _, mlabel, yy in ys:
            s.text(L + 10, yy, mlabel, SMALL, 400, INK2)
    plotted = {}
    for kind, title, max_t, c0, c1 in cols:
        sc = lambda v, c0=c0, c1=c1, max_t=max_t: c0 + (c1 - c0) * v / max_t  # noqa: E731
        s.text(c0, head_y, title, SMALL, 600, INK)
        for t in ticks[1:]:
            s.line(sc(t), first_top, sc(t), y_axis, GRID, 1.0)
        for model, _, _, ys in rows:
            for mode, _, yy in ys:
                parts, end, n = rejoin_phases(model, kind, mode)
                plotted[(model, kind, mode)] = (tuple(round(p, 3) for p in parts), round(end, 3), n)
                tot_w = max(8.0, sc(end) - c0)
                widths = [tot_w * p / sum(parts) for p in parts]
                s.stacked_h(c0, yy - bar_h / 2, bar_h, widths, colors, rx=4, sep=True, outline=INK2,
                            flat_left=True)
                s.text(c0 + sum(widths) + 8, yy, f"{end:.1f}", SMALL, 600, INK, halo=True)
        s.line(c0, first_top, c0, y_axis, ZERO, 1.1)
        x_axis(s, c0, c1, y_axis, ticks, sc, [f"{t:g}" for t in ticks], size=SMALL)
        s.text((c0 + c1) / 2, y_axis + 36, "Seconds since the pause starts", SMALL, 400, MUTED, anchor="middle")
    s.h = int(y_axis + 50)
    s.render("fig_rejoin_phases")
    return plotted


# ==========================================================================
# fig11c: Rejoin Pause — pause survivors take to admit the relaunched ranks
# Reads data/rejoin_final.csv: rank 0's admission time (ended - began of the committed admission
# TransactionSummary) of the 3 rejoins per model x kind x EPLB mode in the final failover matrices.
# ==========================================================================
def rejoin_pause():
    cells = {}
    with open(os.path.join(DATA, "rejoin_final.csv")) as f:
        for r in csv.DictReader(f):
            raw = [float(r[f"rejoin{i}_s"]) for i in (1, 2, 3)]
            assert abs(median(raw) - float(r["median_s"])) < 1e-6, r
            cells[(r["model"], r["kind"], r["mode"])] = float(r["median_s"])
    return cells


def fig11c():
    rejoin = rejoin_pause()
    s = Svg(W, 300)

    bar_h = 22.0
    pitch = bar_h + BAR_GAP
    group_head, group_gap = 25.0, 26.0
    head_y = 28.0
    rows, y = [], 54.0
    for model, mname, _ in MODELS:
        hy = y
        y += group_head
        ys = []
        for mode, mlabel in MODES:
            ys.append((mode, mlabel, y))
            y += pitch
        rows.append((model, mname, hy, ys))
        y += group_gap - pitch + bar_h
    y_axis = rows[-1][3][-1][2] + bar_h / 2 + 12.0
    first_top = rows[0][3][0][2] - bar_h / 2 - 6.0

    max_s = 2.0
    ticks = [0, 0.5, 1, 1.5, 2]
    cols = (
        ("crash", "Rank crash", "1 rank", 176.0, 448.0),
        ("node", "Node-process loss", "4 ranks", 496.0, 768.0),
    )

    for model, mname, hy, ys in rows:
        s.text(L, hy, MODEL_SHORT[model], SMALL, 600, INK)
        for _, mlabel, yy in ys:
            s.text(L + 10, yy, mlabel, SMALL, 400, INK2)

    plotted = {}
    for kind, title, sub, c0, c1 in cols:
        sc = lambda v, c0=c0, c1=c1: c0 + (c1 - c0) * v / max_s  # noqa: E731
        s.text(c0, head_y, title, SMALL, 600, INK)
        s.text(c0 + text_width(title, SMALL, 600), head_y, f", {sub}", SMALL, 400, MUTED)

        for t in ticks[1:]:
            s.line(sc(t), first_top, sc(t), y_axis, GRID, 1.0)

        for model, _, _, ys in rows:
            for mode, _, yy in ys:
                v = rejoin[(model, kind, mode)]
                plotted[(model, kind, mode)] = round(v, 3)
                bw = max(6.0, sc(v) - c0)
                s.bar(c0, yy - bar_h / 2, bw, bar_h, NEUTRAL, rx=4, flat_left=True)
                s.text(c0 + bw + 8.0, yy, f"{v:.2f} s", SMALL, 600, INK, halo=True)

        s.line(c0, first_top, c0, y_axis, ZERO, 1.1)
        x_axis(s, c0, c1, y_axis, ticks, sc, [f"{t:g}" for t in ticks], size=SMALL)
        s.text((c0 + c1) / 2, y_axis + 36, "Rejoin pause (s), median of 3", SMALL, 400, MUTED, anchor="middle")

    s.h = int(y_axis + 50)
    s.render("fig11c_rejoin_latency")
    return plotted


# ==========================================================================
# fig_degraded: degraded throughput versus ranks lost, against the surviving-GPU share
# Reads data/opt_v2_failed_ranks_sweep.csv: offline EPLB, 32 req/GPU, mean of 2 failures per point.
# ==========================================================================
def fig_degraded():
    pts = collections.defaultdict(dict)
    with open(os.path.join(DATA, "opt_v2_failed_ranks_sweep.csv")) as f:
        for r in csv.DictReader(f):
            pts[r["model"]][int(r["failed_ranks"])] = float(r["degraded_pct"])
    total = 16
    ks = sorted(pts["DeepSeek-R1"])
    assert ks == sorted(pts["MiniMax-M3.1-Flash"]) == [0, 1, 2, 3, 4]

    s = Svg(W, 300)
    x0, right, top, bottom = 72.0, 560.0, 40.0, 248.0
    y_lo, y_hi = 70.0, 100.0
    sx = lambda k: x0 + (right - x0) * k / 4.0  # noqa: E731
    sy = lambda v: bottom - (bottom - top) * (v - y_lo) / (y_hi - y_lo)  # noqa: E731

    for yt in (70, 80, 90, 100):
        s.line(x0, sy(yt), right, sy(yt), AXIS if yt == y_lo else GRID, 1.0)
        s.text(x0 - 10, sy(yt), f"{yt}%", SMALL, mono=True, fill=TICK, anchor="end")
    s.text(L, top - 22, "Share of healthy throughput", SMALL, fill=MUTED)

    share = [(k, 100.0 * (total - k) / total) for k in ks]
    share_pts = " ".join(f"{sx(k):.2f},{sy(v):.2f}" for k, v in share)
    s.add(f'<polyline points="{share_pts}" fill="none" stroke="#A1A1AA" stroke-width="1.2" '
          'stroke-dasharray="4 3"/>')
    s.text(right + 10, sy(share[-1][1]), "Surviving GPUs", SMALL, 400, MUTED)

    models = (("DeepSeek-R1", INK, INK), ("MiniMax-M3.1-Flash", MUTED, WHITE))
    plotted = {}
    for model, col, dot_fill in models:
        line = [(k, pts[model][k]) for k in ks]
        plotted[model] = line
        s.add('<polyline points="' + " ".join(f"{sx(k):.2f},{sy(v):.2f}" for k, v in line) +
              f'" fill="none" stroke="{col}" stroke-width="2.2" stroke-linejoin="round"/>')
        for k, v in line:
            s.add(f'<circle cx="{sx(k):.2f}" cy="{sy(v):.2f}" r="3.8" fill="{dot_fill}" stroke="{col}" '
                  f'stroke-width="1.8"/>')
    r1_end, m3_end = pts["DeepSeek-R1"][4], pts["MiniMax-M3.1-Flash"][4]
    s.text(right + 10, sy(r1_end) - 7, "DeepSeek-R1", SMALL, 600, INK)
    s.text(right + 10, sy(m3_end) + 9, "MiniMax-M3.1-Flash", SMALL, 600, INK2)

    for k in ks:
        s.line(sx(k), bottom, sx(k), bottom + 3.5, AXIS, 1.0)
        s.text(sx(k), bottom + 17, str(k), SMALL, mono=True, fill=TICK, anchor="middle")
    s.text(sx(4), bottom + 34, "ONE NODE", SMALL, mono=True, fill=MUTED, anchor="middle")
    s.text((x0 + right) / 2, bottom + 36, "Ranks lost of 16", SMALL, 400, MUTED, anchor="middle")
    s.h = int(bottom + 52)
    s.render("fig_degraded_sweep")
    return plotted


# ==========================================================================
# Appendix: final-build failover matrix (build 79dc3673bb), 1 to 4 ranks lost, 16 GPUs per model.
# appendix_data() rebuilds data/appendix_{degraded,rejoin}_final.csv from logs/readout-<job>.csv; the job's
# model, mode and k come from the readout row and its load from the header of logs/opt2-matrix-<job>.out.
# To add a landed job: /usr/bin/python3.12 tools/readout_failover.py <job>, then re-run
#   cd design && PYTHONPATH=/tmp/svg_env python3 -c "import svg_charts as s; s.appendix_data()"
# (or render either figure, which calls it).
# ==========================================================================
FINAL_BUILD = "79dc3673bb"
LOGS = os.path.join(HERE, "..", "logs")
DEGRADED_CONC = 2048
APPX_MODEL = {"r1": "r1", "m31": "m3"}
APPX_MODES = (("none", "EPLB off"), ("offline", "EPLB offline"), ("online", "EPLB online"))
APPX_TOTAL_GPUS = 16


def final_build_jobs():
    """(job -> CONC) for every final-build matrix job, from its .out header, and the jobs with no readout yet."""
    conc, pending = {}, []
    for path in sorted(glob.glob(os.path.join(LOGS, "opt2-matrix-*.out"))):
        job = os.path.basename(path)[len("opt2-matrix-"):-len(".out")]
        head = subprocess.run(["head", "-n", "3", path], capture_output=True, text=True, timeout=60).stdout
        commit, c = re.search(r"commit=(\w+)", head), re.search(r"CONC=(\d+)", head)
        if not (commit and c and commit.group(1) == FINAL_BUILD):
            continue
        if os.path.exists(os.path.join(LOGS, f"readout-{job}.csv")):
            conc[job] = int(c.group(1))
        else:
            pending.append(job)
    return conc, pending


def appendix_data():
    """Write the two appendix CSVs, one row per fault, and return (degraded rows, rejoin rows, pending jobs)."""
    conc, pending = final_build_jobs()
    deg, rej = [], []
    for job, c in conc.items():
        src = f"logs/readout-{job}.csv"
        with open(os.path.join(LOGS, f"readout-{job}.csv")) as f:
            for r in csv.DictReader(f):
                assert r["commit"] == FINAL_BUILD, (job, r["commit"])
                if not re.fullmatch(r"k[1-4]", r["kind"]):
                    continue  # hang, crash and node cells are not ranks-lost sweeps
                model, mode = r["case"].split("_", 1)
                base = dict(model=APPX_MODEL[model], mode=mode, k=int(r["kind"][1:]), conc=c, job=job,
                            fault=int(r["i"]), failed_requests=int(r["failed_requests"]), readout=src)
                if c == DEGRADED_CONC:
                    deg.append(dict(base, healthy_tok_s=float(r["healthy_tok_s"]),
                                    degraded_tok_s=float(r["degraded_tok_s"]), degraded_pct=float(r["degraded_pct"])))
                if mode in ("offline", "online"):
                    rej.append(dict(base, rejoin_txn_s=float(r["rejoin_txn_s"])))
    order = lambda r: (r["model"], r["mode"], r["k"], r["conc"], r["job"], r["fault"])  # noqa: E731
    deg.sort(key=order)
    rej.sort(key=order)
    for name, rows, what in (
            ("appendix_degraded_final.csv", deg,
             f"Chart A: degraded over healthy throughput of each fault, build {FINAL_BUILD}, CONC {DEGRADED_CONC}"),
            ("appendix_rejoin_final.csv", rej,
             f"Chart B: rejoin transaction time of each fault, build {FINAL_BUILD}, every load")):
        with open(os.path.join(DATA, name), "w") as f:
            f.write(f"# {what}.\n# Jobs: {' '.join(sorted({r['job'] for r in rows}))}.\n")
            f.write("# Files: logs/readout-<job>.csv per job (tools/readout_failover.py), CONC from "
                    "logs/opt2-matrix-<job>.out.\n")
            f.write(f"# Not in yet (no readout): {' '.join(pending) or 'none'}.\n")
            f.write("# Regenerate: cd design && python3 -c \"import svg_charts as s; s.appendix_data()\".\n")
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return deg, rej, pending


def appendix_cells(rows, key):
    """(model, mode, k) -> (median of key, every value, jobs, loads)."""
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["model"], r["mode"], r["k"])].append(r)
    return {c: (median([r[key] for r in rs]), [r[key] for r in rs], sorted({r["job"] for r in rs}),
                sorted({r["conc"] for r in rs})) for c, rs in cells.items()}


def missing_note(label, ks):
    miss = [k for k in range(1, 5) if k not in ks]
    if not miss:
        return None
    if len(miss) == 4:
        return f"{label}: not run yet"
    return f"{label}: ranks {' and '.join(map(str, miss))} not run yet"


APPX_PANELS = (("r1", "DeepSeek-R1", 72.0, 372.0), ("m3", "MiniMax-M3.1-Flash", 452.0, 752.0))


def appendix_frame(s, top, bottom, y_ticks, y_fmt, y_of, x_label, fractions=False):
    """Two panels with the same y axis and one tick per rank lost; returns the x position of rank k per panel."""
    sxs = {}
    for model, name, a, b in APPX_PANELS:
        sxs[model] = lambda k, a=a, b=b: a + (b - a) * (k - 0.5) / 4.0  # noqa: E731
        for yt in y_ticks:
            s.line(a, y_of(yt), b, y_of(yt), AXIS if yt == y_ticks[0] else GRID, 1.0)
            s.text(a - 10, y_of(yt), y_fmt(yt), SMALL, mono=True, fill=TICK, anchor="end")
        s.text(a, top - 24, name, SMALL, 600, INK)
        for k in range(1, 5):
            s.line(sxs[model](k), bottom, sxs[model](k), bottom + 3.5, AXIS, 1.0)
            s.text(sxs[model](k), bottom + 17, str(k), SMALL, mono=True, fill=TICK, anchor="middle")
        s.text((a + b) / 2, bottom + (60 if fractions else 40), x_label, SMALL, 400, MUTED, anchor="middle")
    return sxs


def fig_degraded_final():
    deg, _, pending = appendix_data()
    cells = appendix_cells(deg, "degraded_pct")
    s = Svg(W, 330)
    top, bottom, y_lo, y_hi = 84.0, 276.0, 70.0, 100.0
    sy = lambda v: bottom - (bottom - top) * (v - y_lo) / (y_hi - y_lo)  # noqa: E731
    sxs = appendix_frame(s, top, bottom, [70, 80, 90, 100], lambda v: f"{v}%", sy, "Ranks lost", fractions=True)
    s.text(L, 20, "Share of healthy output", SMALL, 400, MUTED)

    style = {"none": (SLATE_MID, "circle", -7.0), "offline": (INK2, "square", 0.0), "online": (INK, "diamond", 7.0)}
    plotted = {}
    for model, _, a, b in APPX_PANELS:
        sx = sxs[model]
        for k in range(1, 5):
            gpus_left = APPX_TOTAL_GPUS - k
            s.text(sx(k), bottom + 34, f"{gpus_left}/{APPX_TOTAL_GPUS}", SMALL, mono=True, fill=MUTED, anchor="middle")
        s.add('<polyline points="' + " ".join(f"{sx(k):.2f},{sy(100.0 * (APPX_TOTAL_GPUS - k) / APPX_TOTAL_GPUS):.2f}"
                                              for k in range(1, 5))
              + '" fill="none" stroke="#A1A1AA" stroke-width="1.4" stroke-dasharray="4 3"/>')
        notes = []
        for mode, label in APPX_MODES:
            col, shape, dx = style[mode]
            pts = [(k, cells[(model, mode, k)]) for k in range(1, 5) if (model, mode, k) in cells]
            for k, (med, vals, _, _) in pts:
                plotted[(model, mode, k)] = (round(med, 2), tuple(round(v, 2) for v in vals))
            xs = lambda k, sx=sx, dx=dx: sx(k) + dx  # noqa: E731
            for k, c in pts:
                if len(c[1]) > 1:
                    s.line(xs(k), sy(max(c[1])), xs(k), sy(min(c[1])), col, 1.4)
            run = []
            for k in range(1, 5):
                if (model, mode, k) in cells:
                    run.append((k, cells[(model, mode, k)][0]))
                if (model, mode, k) not in cells or k == 4:
                    if len(run) > 1:
                        s.add('<polyline points="' + " ".join(f"{xs(kk):.2f},{sy(v):.2f}" for kk, v in run)
                              + f'" fill="none" stroke="{col}" stroke-width="2.0" stroke-linejoin="round"/>')
                    run = []
            for k, c in pts:
                x, y = xs(k), sy(c[0])
                if shape == "circle":
                    s.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.4" fill="{WHITE}" stroke="{col}" stroke-width="2"/>')
                elif shape == "square":
                    s.add(f'<rect x="{x - 4:.2f}" y="{y - 4:.2f}" width="8" height="8" fill="{col}" stroke="{WHITE}" '
                          'stroke-width="1.2"/>')
                else:
                    s.add(f'<polygon points="{x:.2f},{y - 5.6:.2f} {x + 5.6:.2f},{y:.2f} {x:.2f},{y + 5.6:.2f} '
                          f'{x - 5.6:.2f},{y:.2f}" fill="{col}" stroke="{WHITE}" stroke-width="1.2"/>')
            note = missing_note(label, {k for k, _ in pts})
            if note:
                notes.append(note)
        for j, note in enumerate(notes):
            s.text(a + 6, sy(71.9 + 2.6 * (len(notes) - 1 - j)), note, SMALL, 400, MUTED)
    kx, ky = 250.0, 20.0
    s.line(kx, ky, kx + 18, ky, "#A1A1AA", 1.4, dash="4 3")
    kx = s.text(kx + 24, ky, "GPUs left", SMALL, 400, INK2) + 14
    for mode, label in APPX_MODES:
        col, shape, _ = style[mode]
        x = kx + 6
        if shape == "circle":
            s.add(f'<circle cx="{x:.2f}" cy="{ky}" r="4.4" fill="{WHITE}" stroke="{col}" stroke-width="2"/>')
        elif shape == "square":
            s.add(f'<rect x="{x - 4:.2f}" y="{ky - 4}" width="8" height="8" fill="{col}"/>')
        else:
            s.add(f'<polygon points="{x:.2f},{ky - 5.6} {x + 5.6:.2f},{ky} {x:.2f},{ky + 5.6} {x - 5.6:.2f},{ky}" '
                  f'fill="{col}"/>')
        kx = s.text(kx + 17, ky, label, SMALL, 400, INK2) + 14
    s.h = int(bottom + 78)
    s.render("fig_degraded_final")
    return plotted


def fig_rejoin_pause_final():
    _, rej, pending = appendix_data()
    cells = appendix_cells(rej, "rejoin_txn_s")
    s = Svg(W, 330)
    top, bottom, y_hi = 84.0, 276.0, 2.0
    sy = lambda v: bottom - (bottom - top) * v / y_hi  # noqa: E731
    sxs = appendix_frame(s, top, bottom, [0, 0.5, 1.0, 1.5, 2.0], lambda v: f"{v:g}", sy, "Ranks lost")
    s.text(L, 20, "Rejoin pause (s)", SMALL, 400, MUTED)
    colors = (("offline", "EPLB offline", GRAY_RAMP[1]), ("online", "EPLB online", GRAY_RAMP[3]))
    bar_w, gap = 30.0, 4.0
    plotted = {}
    for model, _, a, b in APPX_PANELS:
        sx = sxs[model]
        notes = []
        for j, (mode, label, col) in enumerate(colors):
            x = lambda k, j=j, sx=sx: sx(k) + (j - 0.5) * (bar_w + gap) - bar_w / 2 + bar_w / 2  # noqa: E731
            have = set()
            for k in range(1, 5):
                if (model, mode, k) not in cells:
                    continue
                med, vals, _, loads = cells[(model, mode, k)]
                have.add(k)
                plotted[(model, mode, k)] = (round(med, 3), len(vals), tuple(loads))
                s.bar(x(k) - bar_w / 2, sy(med), bar_w, bottom - sy(med), col, rx=3)
                s.text(x(k), sy(med) - 11, f"{med:.2f}", SMALL, 600, INK, anchor="middle")
            note = missing_note(label, have)
            if note:
                notes.append(note)
        for j, note in enumerate(notes):
            s.text(a + 6, sy(1.9 - 0.2 * j), note, SMALL, 400, MUTED)
    s.key([("box", col, label) for _, label, col in colors], y=20, gap=18, x=300)
    s.h = int(bottom + 58)
    s.render("fig_rejoin_pause_final")
    return plotted


# ==========================================================================
# fig12: Paired Horizontal Stacked Bars — Coalesced VMM (-55% / -35%)
# ==========================================================================
OPT_PHASES = (
    ("Shrink KV & remap", SM_BAR),
    ("Back spares (VMM)", G_BAR),
    ("Weight copies", GL_BAR),
    ("Install & barrier", B_BAR),
)


def fig12():
    rows_by_key = {}
    with open(os.path.join(DATA, "opt_v1_failover.csv")) as f:
        for r in csv.DictReader(f):
            if r["job"] == "9447232":
                rows_by_key[(r["mode"], r["arm"])] = {k: float(v) for k, v in r.items() if k.endswith("_ms")}

    s = Svg(720, 260)
    s.key([("box", col, lab) for lab, col in OPT_PHASES], y=22, gap=14)

    p0, p1 = 192.0, 660.0
    bx = p0 + BAR_GAP
    xmax = 6.0
    ticks = [0, 1, 2, 3, 4, 5, 6]
    sc = lambda v: p0 + (p1 - p0) * v / xmax  # noqa: E731

    bar_h = 26.0
    pitch = bar_h + BAR_GAP
    y_b1 = 68.0
    y_a1 = y_b1 + pitch
    y_b2 = y_a1 + bar_h + 22.0
    y_a2 = y_b2 + pitch
    y_div = (y_a1 + bar_h / 2 + y_b2 - bar_h / 2) / 2
    y_top, y_axis = y_b1 - bar_h / 2 - 6.0, y_a2 + bar_h / 2 + 12.0

    for t in ticks[1:]:
        s.line(sc(t), y_top, sc(t), y_axis, GRID, 1.0)
    s.line(p0, y_top, p0, y_axis, ZERO, 1.0)
    s.line(L, y_div, p1 + 36, y_div, GRID, 1.0)

    groups = (
        ("online", "Online EPLB", y_b1, y_a1),
        ("none", "No EPLB", y_b2, y_a2),
    )
    plotted = {}
    for mode, mlabel, y_b, y_a in groups:
        s.text(L, (y_b + y_a) / 2, mlabel, GROUP, 600, INK)
        for arm, yy, alabel in (("before", y_b, "Initial FT"), ("after", y_a, "Coalesced VMM")):
            r_dict = rows_by_key[(mode, arm)]
            parts = [
                (r_dict["shrink_med_ms"] + r_dict["remap_med_ms"]) / 1e3,
                r_dict["back_med_ms"] / 1e3,
                r_dict["load_med_ms"] / 1e3,
                r_dict["other_ms"] / 1e3,
            ]
            tot = r_dict["total_med_ms"] / 1e3
            tot_w = max(8.0, sc(tot) - bx)
            sum_p = sum(parts)
            ws = [tot_w * (v / sum_p) for v in parts]
            s.text(p0 - 12, yy, alabel, 11.5, 600 if arm == "after" else 400,
                   INK if arm == "after" else MUTED, anchor="end")
            s.stacked_h(bx, yy - bar_h / 2, bar_h, ws, [c for _, c in OPT_PHASES], rx=4, sep=True,
                        outline=GREEN if arm == "after" else SLATE_DARK)
            s.text(bx + sum(ws) + 8, yy, f"{tot:.2f} s", VALUE, 600 if arm == "after" else 400,
                   GREEN_DARK if arm == "after" else INK2, halo=True)
            plotted[(mode, arm)] = (tuple(round(p, 3) for p in parts), round(tot, 3))

    x_axis(s, p0, p1, y_axis, ticks, sc, [str(t) for t in ticks])
    s.text((p0 + p1) / 2, y_axis + 34, "Median survivor restore time (seconds)",
           11.5, 400, MUTED, anchor="middle")
    s.h = int(y_axis + 50)
    s.render("fig12_opt_failover")
    return plotted


# ==========================================================================
# fig13: Shaded Area Time-Series — 52-Minute Open-Loop Serving
# ==========================================================================
OPEN_LOOP_BIN_S = 10.0
FAULT_NAMES = {"crash": "Rank crash", "node": "Node-process loss", "hang": "Hang"}
TIMELINE_X0, TIMELINE_RIGHT, TIMELINE_Y_MAX = 72.0, R, 80000.0


def throughput_axis(s, x0, right, top, bottom, sy):
    for yt in range(0, int(TIMELINE_Y_MAX) + 1, 20000):
        yy = sy(yt)
        s.line(x0, yy, right, yy, AXIS if yt == 0 else GRID, 1.0)
        s.text(x0 - 10, yy, "0" if not yt else f"{yt // 1000}k", SMALL, mono=True, fill=TICK, anchor="end")
    s.text(L, top - 22, "Output tok/s", SMALL, fill=MUTED)


def fault_marker(s, x, label, label_y, bottom):
    s.line(x, label_y + 14, x, bottom, RED, 1.2, dash="4 3")
    s.guard(x, label_y + 14, bottom)
    s.text(x, label_y, label.upper(), SMALL, mono=True, fill=RED_DARK, anchor="middle")


HERO_PAIR = os.path.join(DATA, "hero_pair_9551528")


def commented_csv(path):
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def fig02_hero(phases=False, pair=HERO_PAIR, name="fig02_hero"):
    t_lo, t_hi = -1.5, 8.5
    lines, events = collections.defaultdict(list), collections.defaultdict(list)
    for r in commented_csv(pair + ".csv"):
        lines[r["arm"]].append((float(r["t_min"]), float(r["tok_s"])))
    for r in commented_csv(pair + "_events.csv"):
        events[(r["arm"], r["event"])].append(float(r["t_s"]) / 60.0)
    series, base = lines["fault_tolerant"], lines["default"]
    assert all(t_lo <= t <= t_hi for t, _ in series + base), "data outside the window"
    crashes = sorted(events[("fault_tolerant", "crash")])
    rejoins = sorted(events[("fault_tolerant", "rejoin")])
    assert crashes[0] == 0.0 and events[("default", "crash")] == [0.0], "both arms are killed at time zero"
    assert all(t > t_hi for t in events[("fault_tolerant", "next_fault")]), "another fault falls inside the window"
    assert all(0.0 < t < t_hi for t in crashes[1:] + rejoins), "an event falls outside the window"
    restart_min = events[("default", "first_token")][0]
    assert restart_min < t_hi, "the default restart ends outside the window"

    s = Svg(W, 372)
    s.key([("line", GREEN, "Fault-tolerant Wide-EP"), ("line", "#A1A1AA", "Default Wide-EP")],
          y=16, size=SMALL, gap=22)
    x0, right, top, bottom = TIMELINE_X0, TIMELINE_RIGHT, 98.0, 320.0
    assert max(v for _, v in series + base) <= TIMELINE_Y_MAX, "data exceeds the fixed y axis"
    sx = lambda t: x0 + (right - x0) * (t - t_lo) / (t_hi - t_lo)  # noqa: E731
    sy = lambda v: bottom - (bottom - top) * v / TIMELINE_Y_MAX  # noqa: E731
    throughput_axis(s, x0, right, top, bottom, sy)

    tiers = (top - 22, top - 40)
    tier_end = [-1e9, -1e9]

    def label_y(x, label):
        half = text_width(label.upper(), SMALL, mono=True) / 2
        tier = 0 if x - half > tier_end[0] + 8 else 1
        tier_end[tier] = x + half
        return tiers[tier]

    fault_marker(s, sx(0.0), FAULT_NAMES["crash"], label_y(sx(0.0), FAULT_NAMES["crash"]), bottom)
    marks = [(t, FAULT_NAMES["crash"], RED, RED_DARK) for t in crashes[1:]]
    marks += [(t, "Rejoin", GREEN_MID, GREEN) for t in rejoins]
    for t, label, stroke, fill in sorted(marks):
        x, y = sx(t), label_y(sx(t), label)
        tick_end = sy(max(v for tt, v in series if abs(tt - t) <= 0.2)) - 8
        s.line(x, y + 14, x, tick_end, stroke, 1.2, dash="4 3")
        s.guard(x, y + 14, tick_end)
        s.text(x, y, label.upper(), SMALL, mono=True, fill=fill, anchor="middle")

    gray = " ".join(f"{sx(t):.2f},{min(sy(v), bottom - 1.5):.2f}" for t, v in base)
    s.add(f'<polyline points="{gray}" fill="none" stroke="#A1A1AA" stroke-width="2.5" '
          f'stroke-linejoin="round" stroke-linecap="round"/>')
    path = " ".join(f"{sx(t):.2f},{sy(v):.2f}" for t, v in series)
    s.add(f'<polyline points="{path}" fill="none" stroke="{GREEN}" stroke-width="2.5" '
          f'stroke-linejoin="round" stroke-linecap="round"/>')
    def span_label(label, t0, t1, line, color):
        mid = (t0 + t1) / 2
        half = (text_width(label, SMALL, 600) / 2 + 6) * (t_hi - t_lo) / (right - x0)
        peak = max(v for t, v in line if mid - half <= t <= mid + half)
        s.text(sx(mid), sy(peak) - 14, label, SMALL, 600, color, anchor="middle")

    zero = [t for t, v in base if t > 0 and v < 0.01 * TIMELINE_Y_MAX]
    span_label("Degraded serving", 0.0, rejoins[-1], series, GREEN_DARK)
    span_label("Restarting", zero[0], zero[-1], base, MUTED)

    ticks = list(range(-1, 9))
    x_axis(s, x0, right, bottom, ticks, sx, [fmt_minus(str(t)) for t in ticks], size=SMALL)
    s.text((x0 + right) / 2, bottom + 38, "Minutes since the first crash", SMALL, 400, MUTED, anchor="middle")
    if phases:
        spans = collections.defaultdict(dict)
        for r in commented_csv(pair + "_events.csv"):
            if r["arm"] == "fault_tolerant" and r["event"] in ("crash", "rejoin"):
                rank = re.search(r"rank (\d+)", r["detail"]).group(1)
                spans[rank][r["event"]] = float(r["t_s"]) / 60.0
        restarts = sorted((v["crash"], v["rejoin"]) for v in spans.values())
        assert [c for c, _ in restarts] == crashes and sorted(j for _, j in restarts) == rejoins, "unpaired events"
        y1 = bottom + 66
        a, b = sx(0.0), sx(rejoins[-1])
        s.line(a, y1, b, y1, INK2, 1.2)
        s.line(a, y1 - 6, a, y1, INK2, 1.2)
        s.line(b, y1 - 6, b, y1, INK2, 1.2)
        s.text(b + 12, y1 + 5, "Phase 1: keep serving".upper(), SMALL, mono=True, fill=INK2)
        y2 = y1 + 22
        for i, (c, j) in enumerate(restarts):
            yy = y2 + 12 * i
            s.rect(sx(c), yy, sx(j) - sx(c), 7, "#E4E4E7", rx=3.5)
            s.add(f'<circle cx="{sx(j):.2f}" cy="{yy + 3.5:.2f}" r="4.5" fill="{GREEN}"/>')
        s.text(b + 12, y2 + 12, "Phase 2: restart + rejoin".upper(), SMALL, mono=True, fill=INK2)
        s.h = int(y2 + 12 * len(restarts) + 14)
    s.render(name + "_phases" if phases else name)
    return dict(restart_min=round(restart_min, 2), crash_min=[round(t, 3) for t in crashes],
                rejoin_min=[round(t, 3) for t in rejoins], bins=len(series))


def fig13():
    with open(OPEN_LOOP) as f:
        d = json.load(f)
    wins = d["windows"]
    assert d["job_valid"] is True and len(wins) == 5 and all(w["valid"] is True for w in wins), "invalid run"
    series = [((b["t_rel_s"] + OPEN_LOOP_BIN_S / 2) / 60.0, b["tok_s"]) for b in d["job_series"]]
    steady = median([v for _, v in series])
    ordered = sorted(wins, key=lambda w: w["kill_unix"])
    counts = collections.Counter(w["kind"] for w in ordered)
    seen = collections.Counter()
    kills = []
    for w in ordered:
        seen[w["kind"]] += 1
        label = FAULT_NAMES[w["kind"]] + (f" {seen[w['kind']]}" if counts[w["kind"]] > 1 else "")
        kills.append(((w["kill_unix"] - d["first_send"]) / 60.0, label, w["kind"]))

    s = Svg(W, 322)
    x0, right, top, bottom = TIMELINE_X0, TIMELINE_RIGHT, 76.0, 268.0
    t_max = 52.0
    sx = lambda t: x0 + (right - x0) * t / t_max  # noqa: E731
    sy = lambda v: bottom - (bottom - top) * v / TIMELINE_Y_MAX  # noqa: E731
    throughput_axis(s, x0, right, top, bottom, sy)

    for t, _, kind in kills:
        if kind == "hang":
            hx0, hx1 = sx(t), sx(t + HANG_TIMEOUT_S / 60.0)
            s.rect(hx0, top, hx1 - hx0, bottom - top, "#F4F4F5", rx=0)
    s.line(x0, sy(steady), right, sy(steady), "#A1A1AA", 1.0, dash="4 3")

    tiers = (top - 40, top - 22)
    tier_end = [-1e9, -1e9]
    for t, label, _ in kills:
        x = sx(t)
        half = text_width(label.upper(), SMALL, mono=True) / 2
        tier = 0 if x - half > tier_end[0] + 8 else 1
        tier_end[tier] = x + half
        fault_marker(s, x, label, tiers[tier], bottom)

    path = " ".join(f"{sx(t):.2f},{sy(v):.2f}" for t, v in series)
    s.add(f'<polyline points="{path}" fill="none" stroke="{GREEN}" stroke-width="2.0" '
          f'stroke-linejoin="round" stroke-linecap="round"/>')

    ticks = [0, 10, 20, 30, 40, 50]
    x_axis(s, x0, right, bottom, ticks, sx, [str(t) for t in ticks], size=SMALL)
    s.text((x0 + right) / 2, bottom + 38, "Minutes since the run starts", SMALL, 400, MUTED, anchor="middle")
    s.render("fig13_openloop_timeline")
    return dict(bins=len(series), steady=round(steady), rate=round(d["achieved_rate"], 2), sent=d["sent"])


# ==========================================================================
# fig14: Horizontal Forest Plot — Steady-State Overhead
# ==========================================================================
MODEL_SHORT = {"r1": "DeepSeek-R1", "m3": "MiniMax-M3.1-Flash"}
NEUTRAL = INK2
BAND = "#F1F3F6"


def model_head(s, x, y, name):
    s.text(x, y, name, SMALL, 600, INK)


HEALTHY_PANELS = ((128, "Sustained throughput", "128 req/GPU"), (4, "Decode speed", "4 req/GPU"))
HEALTHY_LO, HEALTHY_HI, HEALTHY_TICKS = -4.0, 1.0, (-4, -3, -2, -1, 0, 1)
HEALTHY_BAND = (-2.0, 0.0)


def fig14():
    cells = healthy_shards()
    s = Svg(W, 300)
    s.key([("dot", NEUTRAL, "One shard"), ("tick", INK, "Mean")], y=22, size=SMALL, gap=20)

    head_y = 58.0
    pitch, group_head, group_gap = 24.0, 24.0, 10.0
    rows, y = [], 90.0
    for mode, mname in MODES:
        s.text(L, y, mname, SMALL, 600, INK)
        y += group_head
        ys = []
        for model, mlabel, _ in MODELS:
            s.text(L + 10, y, mlabel, SMALL, 400, INK2)
            ys.append((model, y))
            y += pitch
        rows.append((mode, ys))
        y += group_gap
    y_axis = y - group_gap - pitch + 18.0
    plot_top = 76.0

    plotted = {}
    lo, hi = HEALTHY_LO, HEALTHY_HI
    spans = ((192.0, 454.0), (514.0, 776.0))
    for (load, head, sub), (p0, p1) in zip(HEALTHY_PANELS, spans):
        sc = lambda v, p0=p0, p1=p1: p0 + (p1 - p0) * (v - lo) / (hi - lo)  # noqa: E731
        s.text(p0, head_y, head, SMALL, 600, INK)
        s.text(p0 + text_width(head, SMALL, 600), head_y, f", {sub}", SMALL, 400, MUTED)

        b0, b1 = (sc(v) for v in HEALTHY_BAND)
        s.rect(b0, plot_top, b1 - b0, y_axis - plot_top, BAND)
        s.text((b0 + b1) / 2, rows[0][1][0][1] - group_head, "WITHIN 2%", SMALL, fill=MUTED, anchor="middle",
               mono=True)
        for t in HEALTHY_TICKS:
            xx = sc(t)
            if t == 0:
                s.line(xx, plot_top, xx, y_axis, ZERO, 1.2, dash="4 3")
            elif not HEALTHY_BAND[0] < t < HEALTHY_BAND[1]:
                s.line(xx, plot_top, xx, y_axis, GRID, 1.0)

        for mode, ys in rows:
            for model, yy in ys:
                mean, shards = cells[(model, mode, load)]
                for v in shards:
                    s.add(f'<circle cx="{sc(v):.2f}" cy="{yy:.2f}" r="3.6" fill="{NEUTRAL}" '
                          f'stroke="{WHITE}" stroke-width="1.2"/>')
                s.line(sc(mean), yy - 7.5, sc(mean), yy + 7.5, INK, 2.0)
                plotted[(model, mode, load)] = (round(mean, 2), tuple(round(v, 2) for v in shards))

        labels = ["0%" if not t else fmt_minus(f"{t:+d}%") for t in HEALTHY_TICKS]
        x_axis(s, p0, p1, y_axis, HEALTHY_TICKS, sc, labels, size=SMALL)
        s.text((p0 + p1) / 2, y_axis + 38, "Change vs. default TRT-LLM", SMALL, 400, MUTED, anchor="middle")

    s.h = int(y_axis + 54)
    s.render("fig14_steady_state_overhead")
    return plotted


# ==========================================================================
# fig15: Grouped Vertical Attribution Chart — CUPTI Pure-Decode GPU Overhead
# ==========================================================================
def fig15():
    s = Svg(660, 286)
    s.key([("box", GL_BAR, "Slot-routing kernels"),
           ("box", B_BAR, "All-to-all (mask & abort)"),
           ("box", N_BAR, "Measured graph span")], y=22, gap=16)

    x_left, x_right = 68.0, 632.0
    y_top, y_bot = 68.0, 224.0
    lo, hi = -0.15, 0.80
    yticks = [-0.1, 0.0, 0.2, 0.4, 0.6, 0.8]
    sy = lambda v: y_bot - (y_bot - y_top) * (v - lo) / (hi - lo)  # noqa: E731

    for yt in yticks:
        yy = sy(yt)
        s.line(x_left, yy, x_right, yy, ZERO if yt == 0.0 else GRID, 1.1 if yt == 0.0 else 1.0)
        s.text(x_left - 10, yy, "0" if yt == 0.0 else fmt_minus(f"{yt:+.1f}"), 11.0, mono=True, fill=TICK, anchor="end")
    s.text(x_left - 10, y_top - 16, "ms", 11.0, 400, MUTED, anchor="end")

    # Raw CUPTI deltas from FTCOST_V4 (9419684, DEP16) & FTCOST_DEP32 (9419806, DEP32 ABBA):
    # Offline EPLB already runs slot routing (+0.007 ms) and A2A mask/abort adds +0.066 ms;
    # end-to-end GPU graph span is smaller than raw kernel sum due to GPU stream overlap.
    groups = (
        ("16 GPUs, Offline EPLB", 0.007, 0.066, -0.070, "-0.3%"),
        ("16 GPUs, No EPLB", 0.275, 0.210, 0.330, "+1.3%"),
        ("32 GPUs, No EPLB", 0.175, 0.641, 0.514, "+1.8%"),
    )
    centers = (164.0, 350.0, 536.0)
    bw, bgap, sep_gap = 38.0, 14.0, 30.0
    zy = sy(0.0)
    plotted = {}

    for (glab, r_ms, m_ms, net_ms, net_txt), cx in zip(groups, centers):
        tot_w = 3 * bw + bgap + sep_gap
        bx0 = cx - tot_w / 2
        bx1 = bx0 + bw + bgap
        bx2 = bx1 + bw + sep_gap

        if r_ms >= 0.02:
            s.bar(bx0, sy(r_ms), bw, max(6.0, zy - sy(r_ms)), GL_BAR, rx=4)
            s.text(bx0 + bw / 2, sy(r_ms) - 24, f"+{r_ms + 1e-9:.2f}", 10.8, 400, INK2, anchor="middle", halo=True)
            s.text(bx0 + bw / 2, sy(r_ms) - 10, "59 kernels", 9.6, 400, GREEN_DARK, anchor="middle", halo=True)
        else:
            s.bar(bx0, zy - 3.5, bw, 3.5, GL_BAR, rx=1.5)
            s.text(bx0 + bw / 2, zy - 12, f"+{r_ms:.2f}", 10.5, 400, MUTED, anchor="middle", halo=True)

        mh = max(6.0, zy - sy(m_ms))
        s.bar(bx1, zy - mh, bw, mh, B_BAR, rx=4)
        s.text(bx1 + bw / 2, zy - mh - 10, f"+{m_ms:.2f}", 10.8, 400, BLUE_DARK, anchor="middle", halo=True)

        if net_ms >= 0:
            nh = max(6.0, zy - sy(net_ms))
            s.bar(bx2, zy - nh, bw, nh, N_BAR, rx=4)
            s.text(bx2 + bw / 2, zy - nh - 11, fmt_minus(f"+{net_ms:.2f}"), 11.0, 600, INK, anchor="middle", halo=True)
        else:
            nh = max(8.0, sy(net_ms) - zy)
            s.bar(bx2, zy, bw, nh, N_BAR, rx=4)
            s.text(bx2 + bw / 2, zy + nh + 11, fmt_minus(f"{net_ms:.2f}"), 10.8, 600, INK, anchor="middle", halo=True)

        s.text(cx, y_bot + 20, glab, 11.8, 600, INK, anchor="middle")
        plotted[("gpu_delta_ms", glab)] = net_ms

    s.render("fig15_cupti_attribution")
    return plotted


# ==========================================================================
# fig16: Clean Paired Horizontal Bars — Grace Coherent Polling (Two Linear Scales)
# ==========================================================================
def fig16():
    s = Svg(720, 244)
    s.key([("box", SH_BAR, "Slots in GPU HBM"),
           ("box", G_BAR, "Slots in host RAM"),
           ("dash", INK2, "default TRT-LLM p90 (27.2 ms)")], y=22, gap=20)

    bar_h = 25.0
    pitch = bar_h + BAR_GAP
    y_b1 = 78.0
    y_a1 = y_b1 + pitch
    y_b2 = y_a1 + bar_h + 20.0
    y_a2 = y_b2 + pitch
    y_top, y_axis = y_b1 - bar_h / 2 - 6.0, y_a2 + bar_h / 2 + 12.0

    # ---- Left panel: p90 & p99 step latency (linear 0..100 ms) ----
    lx0, lx1 = 72.0, 358.0
    lbx = lx0 + BAR_GAP
    lmax = 100.0
    lsc = lambda v: lx0 + (lx1 - lx0) * v / lmax  # noqa: E731
    lticks = [0, 25, 50, 75, 100]
    s.text(lx0, 48, "Step tail latency", GROUP, 600, INK)
    for t in lticks[1:]:
        s.line(lsc(t), y_top, lsc(t), y_axis, GRID, 1.0)
    s.line(lx0, y_top, lx0, y_axis, ZERO, 1.0)
    # Default TRT-LLM p90 reference line
    s.line(lsc(27.22), y_top, lsc(27.22), y_a1 + bar_h / 2 + 5.0, INK2, 1.25, dash="4 3")

    plotted = {}
    for lbl, y_b, y_a, v_old, v_new in (("p90", y_b1, y_a1, 29.07, 27.86),
                                        ("p99", y_b2, y_a2, 80.78, 57.71)):
        s.text(lx0 - 12, (y_b + y_a) / 2, lbl, LABEL, 600, INK, anchor="end")
        s.bar(lbx, y_b - bar_h / 2, max(8.0, lsc(v_old) - lbx), bar_h, SH_BAR, rx=4)
        s.text(lsc(v_old) + 8, y_b, f"{v_old:.1f} ms", 11.5, 400, MUTED, halo=True)
        s.bar(lbx, y_a - bar_h / 2, max(8.0, lsc(v_new) - lbx), bar_h, G_BAR, rx=4)
        s.text(lsc(v_new) + 8, y_a, f"{v_new:.1f} ms", 11.5, 600, GREEN_DARK, halo=True)
        plotted[f"{lbl} step"] = (v_old, v_new)

    x_axis(s, lx0, lx1, y_axis, lticks, lsc, [str(t) for t in lticks])
    s.text((lx0 + lx1) / 2, y_axis + 34, "Host-step time (ms)", 11.5, 400, MUTED, anchor="middle")

    # ---- Right panel: Max spike (linear 0..2,000 ms) ----
    rx0, rx1 = 420.0, 650.0
    rbx = rx0 + BAR_GAP
    rmax = 2000.0
    rsc = lambda v: rx0 + (rx1 - rx0) * v / rmax  # noqa: E731
    rticks = [0, 500, 1000, 1500, 2000]
    s.text(rx0, 48, "Worst-case step spike", GROUP, 600, INK)
    for t in rticks[1:]:
        s.line(rsc(t), y_top, rsc(t), y_axis, GRID, 1.0)
    s.line(rx0, y_top, rx0, y_axis, ZERO, 1.0)

    mid_y = (y_top + y_axis) / 2
    y_mb, y_ma = mid_y - pitch / 2, mid_y + pitch / 2
    s.bar(rbx, y_mb - bar_h / 2, max(8.0, rsc(1818.0) - rbx), bar_h, SH_BAR, rx=4)
    s.text(rsc(1818.0) + 8, y_mb, "1,818 ms", 11.5, 400, MUTED, halo=True)
    s.bar(rbx, y_ma - bar_h / 2, max(8.0, rsc(599.0) - rbx), bar_h, G_BAR, rx=4)
    s.text(rsc(599.0) + 8, y_ma, "599 ms", 11.5, 600, GREEN_DARK, halo=True)
    plotted["Max spike"] = (1818.0, 599.0)

    x_axis(s, rx0, rx1, y_axis, rticks, rsc, ["0", "500", "1,000", "1,500", "2,000"])
    s.text((rx0 + rx1) / 2, y_axis + 34, "Max host-step time (ms)", 11.5, 400, MUTED, anchor="middle")

    s.h = int(y_axis + 50)
    s.render("fig16_opt_grace_polling")
    return plotted


# ==========================================================================
# fig17: Clean Paired Accuracy CIs (Tight & Cohesive)
# ==========================================================================
GSM_ROWS = (("P1 - B", "Healthy"),
            ("P2 - P1", "Degraded"),
            ("P3 - P1", "Rejoined"))


def fig17():
    vals, _, _ = gsm_rows()
    s = Svg(720, 300)

    x0, x1 = 184.0, 690.0
    lo_d, hi_d = -0.56, 0.56
    xticks = [-0.4, -0.2, 0.0, 0.2, 0.4]
    sx = lambda v: x0 + (x1 - x0) * (v - lo_d) / (hi_d - lo_d)  # noqa: E731

    pitch = 25.0
    heads, rows, y = [], [], 46.0
    for model, _, _ in MODELS:
        heads.append((model, y))
        y += 22.0
        for item, label in GSM_ROWS:
            rows.append((model, item, label, y))
            y += pitch
        y += 12.0
    y_top, y_axis = 32.0, rows[-1][3] + 18.0

    for t in xticks:
        s.line(sx(t), y_top, sx(t), y_axis, ZERO if t == 0.0 else GRID, 1.2 if t == 0.0 else 1.0,
               dash="4 3" if t == 0.0 else None)
    (margin,) = {m for (_, lb, m), _ in vals.values()}
    for model, hy in heads:
        model_head(s, L, hy, MODEL_SHORT[model])

    plotted = {}
    for model, item, label, yy in rows:
        col = NEUTRAL
        (mean, lb, _), _ = vals[(model, item)]
        assert lb > margin, (model, item, lb, margin)
        plotted[(model, label)] = (mean, lb)
        s.text(L + 10, yy, f"{label} vs {'default' if item == 'P1 - B' else 'healthy'}", SMALL, 400, INK2)
        # The lower bound is mean - z * SE of the per-question mean difference, so the
        # interval's upper end is the same distance above the mean.
        hi = 2 * mean - lb
        assert hi < hi_d, (model, item, hi)
        x_lo, x_m, x_hi = sx(lb), sx(mean), sx(hi)
        s.line(x_lo, yy, x_hi, yy, col, 1.9)
        for x in (x_lo, x_hi):
            s.line(x, yy - 5.5, x, yy + 5.5, col, 1.9)
        s.add(f'<circle cx="{x_m:.2f}" cy="{yy:.2f}" r="5.0" fill="{col}" stroke="{WHITE}" stroke-width="1.6"/>')

    x_axis(s, x0, x1, y_axis, xticks, sx, ["0" if t == 0.0 else fmt_minus(f"{t:+.1f}") for t in xticks],
           size=SMALL)
    s.text((x0 + x1) / 2, y_axis + 38, "GSM8K accuracy difference in percentage points", SMALL, 400, MUTED, anchor="middle")
    s.h = int(y_axis + 54)
    s.render("fig17_accuracy_ni")
    return plotted


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("fig02_hero", fig02_hero), ("fig02_hero_phases", lambda: fig02_hero(phases=True)), ("fig10", fig10), ("fig11", fig11),
                     ("fig_degraded", fig_degraded), ("fig_rejoin_phases", fig_rejoin_phases),
                     ("fig_degraded_final", fig_degraded_final), ("fig_rejoin_pause_final", fig_rejoin_pause_final),
                     ("fig13", fig13), ("fig17", fig17)):
        for k, v in fn().items():
            print(name, k, v)
