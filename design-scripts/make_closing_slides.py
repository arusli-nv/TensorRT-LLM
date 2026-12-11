# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone closing slides (plain, concise, non-AI phrasing):
  - summary_clean.pptx / .png      (3 plain takeaways + 4 headline numbers)
  - next_steps_clean.pptx / .png   (Clean 2-column What's next | Key challenge)

Leaves deck.pptx, wideep-ft-final.pptx, and talk.py untouched.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore make_closing_slides.py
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
from pptx.dml.color import RGBColor

import build

OUT_DIR = DESIGN_DIR.parent / "slides"
FONTS_DIR = SLIDES_DIR / "fonts"

C_WHITE = (255, 255, 255)
C_INK = (24, 24, 27)
C_MUTED = (113, 113, 122)
C_RULE = (228, 228, 231)
C_G5 = (27, 94, 32)
RGB_G5 = RGBColor(*C_G5)


def load_font(name: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), px)


def wrap_text(draw, text, font, max_w):
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if cur and draw.textlength(cand, font=font) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def build_summary():
    title = "Summary"
    rows = [
        ("Same CUDA graphs, zero standby HBM", "Unbacked VMM spare slots and remapped buffers"),
        ("Fault-tolerant host coordination", "Authority, NVLink host-RAM collectives, wait-for hang detection"),
        ("Background restart and clean rejoin", "Startup replay, step-boundary admission, cascading failures"),
    ]
    metrics = [
        ("1.6\u20133 s", "Failover (vs ~4 min restart)", True),
        ("0.3\u20131.4 s", "Rejoin pause", False),
        ("0", "Failed requests", True),
        ("0\u20131.8%", "Healthy throughput cost", False),
    ]
    notes = [
        "To wrap up, Wide-EP fault tolerance in TensorRT-LLM keeps serving through crashes, hangs, and node-process losses with three ideas:",
        "Keep the same CUDA graphs with zero standby HBM via unbacked VMM spare slots and remapped all-to-all buffers.",
        "Move host coordination onto a separate authority and NVLink host-RAM collectives, using a wait-for graph to isolate hangs.",
        "Restart failed ranks off the serving path via startup replay and admit them at a step boundary, even through cascading failures.",
        "On 16 GB200 GPUs across DeepSeek-R1 and MiniMax-M3.1-Flash in all EPLB modes: 1.6 to 3 second failover instead of a 4-minute restart, 0.3 to 1.4 second rejoin pause, zero failed requests across 38 faults, 0 to 1.8% healthy throughput cost, and GSM8K accuracy within 0.2 points.",
    ]

    d = build.Deck()
    s = d.titled(title)

    x0 = build.MARGIN_X
    cw = build.CONTENT_W

    y = 4.9
    pitch = 3.35
    for idx, (head, desc) in enumerate(rows):
        build.text_box(s, x0, y, cw, 1.05, [(head, build.INK)], 52, bold=True)
        build.text_box(s, x0, y + 1.15, cw, 1.4, [(desc, build.GRAY)], 38)
        if idx < len(rows) - 1:
            build.hairline(s, x0, y + pitch - 0.45, x0 + cw, build.RULE, 1.0)
        y += pitch

    y_rule = 15.85
    build.hairline(s, x0, y_rule, x0 + cw, build.INK, 1.75)

    mw = cw / 4.0
    my = y_rule + 0.95
    for i, (val, lab, is_green) in enumerate(metrics):
        mx = x0 + i * mw
        build.text_box(s, mx, my, mw - 0.6, 1.5, [(val, RGB_G5 if is_green else build.INK)], 68, bold=True)
        build.text_box(s, mx, my + 1.65, mw - 0.6, 1.4, [(lab, build.GRAY)], 34)

    build.set_notes(s, notes)
    out_pptx = OUT_DIR / "summary_clean.pptx"
    d.prs.save(str(out_pptx))

    # Preview PNG
    SW, SH = 2000, 1125
    sc = SW / build.SLIDE_W
    img = Image.new("RGB", (SW, SH), C_WHITE)
    draw = ImageDraw.Draw(img)

    f_title = load_font("NVIDIASans-Regular.ttf", int(round(88 * sc / 72)))
    f_head = load_font("NVIDIASans-Medium.ttf", int(round(52 * sc / 72)))
    f_desc = load_font("NVIDIASans-Regular.ttf", int(round(38 * sc / 72)))
    f_val = load_font("NVIDIASans-Medium.ttf", int(round(68 * sc / 72)))
    f_mlab = load_font("NVIDIASans-Regular.ttf", int(round(34 * sc / 72)))

    draw.text((int(x0 * sc), int(1.7 * sc)), title, font=f_title, fill=C_INK, anchor="lt")

    y = 4.9
    for idx, (head, desc) in enumerate(rows):
        draw.text((int(x0 * sc), int(y * sc)), head, font=f_head, fill=C_INK, anchor="lt")
        draw.text((int(x0 * sc), int((y + 1.18) * sc)), desc, font=f_desc, fill=C_MUTED, anchor="lt")
        if idx < len(rows) - 1:
            ly = int((y + pitch - 0.45) * sc)
            draw.line([(int(x0 * sc), ly), (int((x0 + cw) * sc), ly)], fill=C_RULE, width=2)
        y += pitch

    ry = int(y_rule * sc)
    draw.line([(int(x0 * sc), ry), (int((x0 + cw) * sc), ry)], fill=C_INK, width=3)

    for i, (val, lab, is_green) in enumerate(metrics):
        mx = x0 + i * mw
        draw.text((int(mx * sc), int(my * sc)), val, font=f_val, fill=C_G5 if is_green else C_INK, anchor="lt")
        for li, ln in enumerate(wrap_text(draw, lab, f_mlab, (mw - 0.7) * sc)):
            draw.text((int(mx * sc), int((my + 1.68 + li * 0.68) * sc)), ln, font=f_mlab, fill=C_MUTED, anchor="lt")

    out_png = OUT_DIR / "summary_clean.png"
    img.save(out_png)
    print(f"wrote {out_pptx} and {out_png}")


def build_next_steps():
    title = "Next steps"
    rows = [
        ("More MoE compute backends", "Tune active slots only (TRTLLM-Gen); active-only workspaces (DeepGEMM)"),
        ("More MoE all-to-all backends", "Add rank mask, abort, and fencing (DeepEP, NVSHMEM, NCCL, NIXL EP)"),
        ("Attention TP", "Fail and rejoin by TP group; fault-tolerant all-reduce"),
        ("Any speculative decoding", "Roll back drafter state on an aborted step (e.g. Eagle, standalone drafters)"),
        ("Linear attention and Mamba", "Roll back recurrent state on an aborted step"),
        ("Disaggregated serving", "Re-register replacement KV agent, retry KV transfers, weight router by active ranks"),
    ]
    notes = [
        "We kept the MVP scope deliberately narrow — here are the six main coverage gaps and what each needs:",
        "1. More MoE compute backends: TRTLLM-Gen currently profiles every local slot (including unbacked spares) during autotuning, so it must tune active slots only; DeepGEMM allocates workspace rows for every local slot instead of active slots only; MegaMoE fuses comm+compute and needs mask, abort, and remap.",
        "2. More MoE all-to-all backends: DeepEP, NVSHMEM, NCCL, and NIXL EP each need our 3-part comm contract — pointer-based active_rank_mask, abort polling inside waits, and late-write fencing (physical remap in NVLink, or RDMA memory-key revocation across domains).",
        "3. Attention TP: losing one GPU loses its TP group's attention shards, so failover and rejoin must happen by TP group and the TP all-reduce must survive an abort.",
        "4. Any speculative decoding: today we verified MTP (DeepSeek-R1) and DSpark (MiniMax-M3.1-Flash); general drafters (Eagle, standalone draft models) mutate per-request draft state/KV during a step, so accept_step needs to roll back drafter state on an aborted step.",
        "5. Linear attention and Mamba: unlike KV cache, recurrent state is overwritten in place during a forward pass, so aborting a step mid-flight requires snapshotting or rolling back recurrent state.",
        "6. Disaggregated serving: Context (prefill) instances send KV cache to Wide-EP Generation (decode) ranks over NIXL/UCX. When a Generation rank fails and restarts, the replacement's KV-transfer agent must register with Context instances, Context must retry failed KV transfers onto a survivor, and the router should weight the instance by active ranks.",
        build.EXTRA,
        "Also on the roadmap if asked: removing Rank 0 as SPOF (decouple frontend + consensus-backed authority), rebuilding the static ring backup while degraded for back-to-back node losses, faster hang detection, and elastic scale up/down.",
    ]

    d = build.Deck()
    s = d.titled(title)

    x0 = build.MARGIN_X
    cw = build.CONTENT_W
    w_left = 13.8
    gap = 1.2
    w_right = cw - w_left - gap

    y_hdr = 4.5
    y_rule = 5.45
    build.text_box(s, x0, y_hdr, w_left, 0.85, [("AREA", build.GRAY)], 32, font=build.MONO)
    build.text_box(s, x0 + w_left + gap, y_hdr, w_right, 0.85, [("MAIN CHALLENGE", build.GRAY)], 32, font=build.MONO)
    build.hairline(s, x0, y_rule, x0 + cw, build.INK, 1.75)

    y = 5.95
    pitch = 2.48
    for idx, (area, chal) in enumerate(rows):
        build.text_box(s, x0, y + 0.15, w_left, 1.6, [(area, build.INK)], 44, bold=True)
        build.text_box(s, x0 + w_left + gap, y + 0.18, w_right, 1.9, [(chal, build.GRAY)], 36)
        if idx < len(rows) - 1:
            build.hairline(s, x0, y + pitch - 0.3, x0 + cw, build.RULE, 1.0)
        y += pitch

    build.set_notes(s, notes)
    out_pptx = OUT_DIR / "next_steps_clean.pptx"
    d.prs.save(str(out_pptx))

    # Preview PNG
    SW, SH = 2000, 1125
    sc = SW / build.SLIDE_W
    img = Image.new("RGB", (SW, SH), C_WHITE)
    draw = ImageDraw.Draw(img)

    f_title = load_font("NVIDIASans-Regular.ttf", int(round(88 * sc / 72)))
    f_hdr = load_font("RobotoMono-Regular.ttf", int(round(32 * sc / 72)))
    f_area = load_font("NVIDIASans-Medium.ttf", int(round(44 * sc / 72)))
    f_chal = load_font("NVIDIASans-Regular.ttf", int(round(36 * sc / 72)))

    draw.text((int(x0 * sc), int(1.7 * sc)), title, font=f_title, fill=C_INK, anchor="lt")
    draw.text((int(x0 * sc), int(y_hdr * sc)), "AREA", font=f_hdr, fill=C_MUTED, anchor="lt")
    draw.text((int((x0 + w_left + gap) * sc), int(y_hdr * sc)), "MAIN CHALLENGE", font=f_hdr, fill=C_MUTED, anchor="lt")
    ry = int(y_rule * sc)
    draw.line([(int(x0 * sc), ry), (int((x0 + cw) * sc), ry)], fill=C_INK, width=3)

    y = 5.95
    for idx, (area, chal) in enumerate(rows):
        draw.text((int(x0 * sc), int((y + 0.22) * sc)), area, font=f_area, fill=C_INK, anchor="lt")
        for li, ln in enumerate(wrap_text(draw, chal, f_chal, w_right * sc)):
            draw.text((int((x0 + w_left + gap) * sc), int((y + 0.25 + li * 0.70) * sc)),
                      ln, font=f_chal, fill=C_MUTED, anchor="lt")
        if idx < len(rows) - 1:
            ly = int((y + pitch - 0.3) * sc)
            draw.line([(int(x0 * sc), ly), (int((x0 + cw) * sc), ly)], fill=C_RULE, width=2)
        y += pitch

    out_png = OUT_DIR / "next_steps_clean.png"
    img.save(out_png)
    print(f"wrote {out_pptx} and {out_png}")


if __name__ == "__main__":
    build_summary()
    build_next_steps()
