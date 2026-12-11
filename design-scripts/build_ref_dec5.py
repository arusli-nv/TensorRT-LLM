"""Build an updated reference copy of the talk deck (slides/wideep-ft-ref-dec5.pptx).

Leaves talk.py, build.py, deck.pptx, and slides/wideep-ft-final.pptx untouched.
Swaps slide 5 to the final-build paired single-crash hero (job 9608103, with phase bars),
fixes verified inaccuracies in speaker notes, and appends verified STUDY_GUIDE.md details,
pacing tags, and deep Q&A notes for the vLLM/SGLang and Next Steps slides.

Usage: PYTHONPATH=/tmp/pptx_env:/tmp/svg_env /usr/bin/python3.12 -W ignore build_ref_dec5.py
"""
from pathlib import Path
import struct
import sys
import types

try:
    import pymupdf  # noqa: F401
except ModuleNotFoundError:
    _fitz = types.ModuleType("pymupdf")

    class _Pixmap:
        def __init__(self, path):
            with open(path, "rb") as f:
                hdr = f.read(24)
            self.width, self.height = struct.unpack(">II", hdr[16:24])

    _fitz.Pixmap = _Pixmap
    sys.modules["pymupdf"] = _fitz

import build
import talk

EXTRA = build.EXTRA
OUT_PPTX = build.HERE.parent.parent / "slides" / "wideep-ft-ref-dec5.pptx"
OUT_NOTES = build.HERE.parent.parent / "slides" / "wideep-ft-ref-dec5-notes.txt"

# Per-slide patches keyed by slide number (1-indexed, matching talk.py order).
# Each entry may contain:
#   figure: override figure name
#   replace_notes: list of full replacement bullets (use EXTRA marker)
#   fix_text: list of (old_substring, new_substring) applied to existing notes
#   add_extra: list of extra bullets appended under Extra notes
PATCHES = {
    2: {
        "add_extra": [
            "[30-MIN PACING] Optional cut (or spend 10 s). Trimming 6-8 slides keeps the talk under 30 min without rushing.",
        ],
    },
    4: {
        "add_extra": [
            "[30-MIN PACING] Keep (~30 s). Frame Phase 1 (midpoint: keep serving) vs Phase 2 (new: restart + rejoin + MiniMax-M3.1).",
        ],
    },
    5: {
        "figure": "fig02_hero_single_phases",
        "replace_notes": [
            "[30-MIN PACING] Keep (~1 min). Updated figure: final-build paired single-crash hero on the same 4 nodes (job 9608103).",
            "DeepSeek-R1 serves on 16 GB200 GPUs at 41.9 req/s (open loop, 1024 output tokens). At t=0 we SIGKILL rank 5.",
            "Gray (default TRT-LLM): one dead rank stops all 16 GPUs. Full restart serves nothing for 5.6 minutes (first token at 337 s), fails 13,975 of 35,178 requests (39.7%), then spikes to 53.1k tok/s draining queued arrivals.",
            "Green (fault-tolerant): serving resumes 2.45 s after the kill (lowest bin 28k tok/s), keeps serving on 15/16 GPUs, and fails 0 of 35,178 requests.",
            "Bottom bars: Phase 1 (midpoint) is keeping the survivors serving while degraded; Phase 2 is restarting the lost rank off the serving path and rejoining at 4.6 min with a 0.32 s pause.",
            EXTRA,
            "Why no big green drain spike here (unlike the old two-crash run in A11)? A 2 s dip builds very little backlog; at 41.9 req/s, 15 GPUs keep up with arrivals. The two-crash run (9551528) built two backlogs (r5 at 0 s, r9 at 63 s -> 55-63k spikes).",
            "MiniMax-M3.1-Flash single-crash hero (job 9608292, same 4 nodes, 19,795 reqs): FT first token 1.79 s, 0 failed, rejoin at 226.5 s (0.30 s pause); Default first answer 583.1 s, 12,966 failed.",
            "DO NOT quote the old unpaired hero numbers (28% failed, 40,204 reqs, 0.2% retryable error) when showing this chart.",
        ],
    },
    6: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 recap — keep brief (~30 s, or merge with slide 7).",
        ],
    },
    7: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 recap — keep brief (~30 s). Say 'this is what we solved at the midpoint' and pivot to Phase 2.",
        ],
    },
    8: {
        "add_extra": [
            "[30-MIN PACING] Keep (~45 s). Be explicit about scope & SPOF.",
            "RANK 0 SPOF (STUDY_GUIDE 2.9): rank 0 starts the authority as its child (authority watches a pipe from rank 0 and aborts on close), runs the HTTP frontend + request fetch/broadcast, holds outstanding-request map, hands waiting queue to joiners, is the placement digest reference, and publishes the startup record. Ranks exit after 30 s of authority silence.",
        ],
    },
    9: {
        "fix_text": [
            ("228 to 378 s", "208 to 378 s across 52 runs (median 275 s R1, 305 s MiniMax-M3.1)"),
        ],
        "add_extra": [
            "[30-MIN PACING] Keep (~1 min) — this is the spine of the talk (5 problems -> 5 design ideas; row 5 is Phase 2).",
        ],
    },
    11: {
        "fix_text": [
            (
                "Part of it is known. On a development build, the rank-mask reads, the abort check and the slot table explained it at 32 per GPU, but not all of it at 128. It wasn't memory, since the KV cache was only 24 MiB smaller than default.",
                "Final build healthy cost (interleaved decode step): +0.20 ms (+1.3%) at 32 req/GPU like-for-like; +0.16 ms (+0.6%) at 128 req/GPU; +0.30 ms (+2.0%) EPLB off (~0.10 ms inferred static load-balancer share). Per-step check: +3.5 us GPU, +14 us host.",
            ),
        ],
        "add_extra": [
            "[30-MIN PACING] Keep brief (~30 s) or fold into slide 9.",
        ],
    },
    12: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 core — 30-45 s high level; save protocol internals for whiteboard.",
            "HOW MEMBERSHIP ARRIVES & STOPS AT ONE STEP (STUDY_GUIDE 2.2): each rank runs a MembershipClient thread (membership/liveness.py:221) with a TCP connection to the authority (reports alive/paused_at/replies; receives records via callback). The existing attention-DP allgather carries two extra flags (forward_vote, rank_failure_recovery.py:1004-1030): [own_batch_size, change_not_installed, release]. If ANY rank flags an uninstalled change, all ranks see it in the same vote and stop at the same step (paused rank votes batch_size=0).",
        ],
    },
    13: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 core — 30-45 s high level; deep dive on whiteboard if asked.",
        ],
    },
    14: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 core — 45 s high level. Rejoin reuses this exact 2-barrier protocol.",
            "NO ROLLBACK (STUDY_GUIDE 2.7): a change ends COMMITTED, Superseded (gen+1 with larger failed set; ranks raise _MembershipRestarted and redo from fixed bases: startup KV quota, freshly gathered slots, rerun epoch if needed), or ABORTED (rank 0 lost or survivor FAILED). Every record/report carries an incarnation so a dead process's reports are ignored.",
            "WHAT HAPPENS TO REQUESTS (STUDY_GUIDE 2.10): survivors rewind aborted step and re-enter as one context step (~90% prefix reuse, ~590 ms). Dead rank's requests: engine ends them with RankFailureError (rank_failure_recovery.py:832) and the frontend catches it and resubmits from tokens already sent to the client (executor/rank_failure_requests.py:89-98).",
        ],
    },
    15: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 core — 45 s high level; kernel details are great whiteboard material.",
            "EXACT KERNEL MECHANICS (STUDY_GUIDE 2.4, moeAlltoAllKernels.cu): (1) Rank mask: 256 ranks in four 64-bit words at fixed address (MoeExecutionState.active_rank_mask), loaded into registers (load_rank_mask_words), per-peer `if (!is_rank_active_in_words(mask, peer)) continue;` in dispatch & combine; overwritten in place by install_mask after device sync between rounds. (2) Incomplete round (mid-step crash across 59 MoE layers x 2 collectives in one CUDA graph): timed-out waiter writes round number to incomplete-round word on all active peers over NVLink (mark_round_incomplete) and counts 0 tokens from unfinished peers -> later kernels in the graph use only_own_rows_valid / keep_only_rank_in_words so graph finishes fast without waiting -> post-forward 1-thread kernel (moeA2ACheckIncompleteRoundKernel) does fence.sc.sys + read -> accept_step rewinds outputs. (3) Abort flag: pinned-host word polled only after kAbortPollCycles=100k cycles, so healthy steps never read host memory.",
        ],
    },
    16: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 core — 30-45 s high level.",
            "VMM MECHANICS (STUDY_GUIDE 2.8, unbackedSlotMemory.h): each EPLB slot tensor is one fixed virtual range mapped in allocation-granularity chunks. Healthy: spare chunks map shared scratch tiles (<=42 MiB/GPU). Failover: KV shrinks first (shedding newest requests 1,1,2,4...); one setBacked call coalesces adjacent chunks, unmaps scratch, cuMemCreate+cuMemMap+cuMemSetAccess, one cudaDeviceSynchronize, then copies experts staged through workspace. After rejoin commits: release back to scratch and regrow KV <=1 GiB per voted step boundary.",
        ],
    },
    17: {
        "add_extra": [
            "[30-MIN PACING] Phase 1 core — 30 s high level (ring = 1/N host RAM; online EPLB already keeps all experts).",
        ],
    },
    18: {
        "fix_text": [
            ("over 36 runs", "over 52 runs (median 275 s R1, 305 s MiniMax-M3.1)"),
        ],
        "add_extra": [
            "[30-MIN PACING] Candidate to cut — fold this 1-sentence setup directly into slide 19.",
        ],
    },
    19: {
        "add_extra": [
            "[30-MIN PACING] PHASE 2 CORE — spend ~1.5 min here.",
            "HOW THE STARTUP RECORD WORKS (STUDY_GUIDE 2.1): Rank 0 creates StartupRecord in its process memory (distributed/startup_record.py) and calls record() at startup (membership/startup.py:307). Every MnnvlDist host collective goes through one wrapper (distributed/host_exchange.py:613-616): on rank 0 it runs run() and appends payload bytes, rank-varying tag, reduce_op; named agreed values (KV quota, clock offset) go in values. At end of startup rank 0 pickles record + fingerprint (TRT-LLM version + checkpoint config.json hash) and publishes once under key 'agreed_startup' to a torch.distributed.TCPStore inside the authority process (rank 0's child on node 0, host RAM; HMAC-signed via SignedStore, 4 MiB chunks). Every rank also publishes autotuner results under tuned_tactics/<rank>.",
            "HOW THE REPLACEMENT REPLAYS IT (startup.py:213-220, 342-351): node supervisor sets env var '<rank>,<world>,<gpus_per_node>,True'. Replacement fetches 'agreed_startup' ONCE over network, checks fingerprint (mismatch -> exit 78, never restarted), calls record.replay(agreed_startup) + _take_tuned_tactics + _start_alone (group-of-1 mpi_comm), waits for COMMITTED without its rank so GPU memory is free (startup.py:514-548), then runs normal worker_main. Each collective hits the same wrapper, pops entry _replayed_exchanges, verifies collective kind/reduce_op/own payload == predecessor's, returns all ranks' recorded payloads with no network call. Exceptions: rank-varying skips equality; min takes predecessor (fails/retries if own lower); max takes own error; pause()/resume() skips KV sizing & autotune. close() checks exact entry count consumed, else exit 78.",
            "Verified startup times: 208-378 s across 52 runs (NOT 36); median 275 s R1, 305 s MiniMax-M3.1.",
        ],
    },
    20: {
        "add_extra": [
            "[30-MIN PACING] PHASE 2 CORE — spend ~1.5 min here.",
            "EXACT REJOIN SEQUENCE (STUDY_GUIDE 2.3): Joiner (_join, rank_failure_recovery.py:341-347) calls _end_eplb_iterations(), reports joining_ready=True, runs _change_membership(), then calls resume_at_iteration(resume + 1) — NO catch-up iterations! Authority computes resume = max(paused_at) over SURVIVORS ONLY. At INSTALL (_finish_install, lines 703-729), every active rank runs in lockstep: (1) cuda.synchronize, (2) map host_exchange_rows/<gen>, (3) prepare (survivors retire in-flight batch; joiner enters at rank 0's epoch), (4) request gather + rank 0 sends waiting queue to joiner, (5) plan placement, (6) fresh-rows check (rejoin needs none) + A2A remap, (7) sha256 digest check (16 hex chars vs rank 0; 'A93F' in fig is illustrative) + restore (EPLB off/offline: 0 experts loaded, KV unchanged), (8) rearm + install_mask, (9) INSTALLED (barrier 2) -> COMMITTED.",
            "VERIFIED PAUSE NUMBERS (STUDY_GUIDE 3.3): R1 EPLB off crash median pause 0.31 s (n=3: 0.30/0.31/0.43 s); every rejoin <1.5 s (max 1.467 s). Whole txn (propose->commit) median 0.61 s offline / 1.30 s online R1; 0.63 / 0.92 s MiniMax. Breakdown of 0.31 s: ~1/2 request gather (142-197 ms, waiting for joiner executor thread), ~1/3 placement (survivors 16 ms, waiting on joiner plan 7-9x slower), ~1/8 hand-off (44 ms host-collective install), ~5% barrier 1, ~5% remap (~10 ms, NO KV work, 0 experts). Online EPLB 1.39 s reloads 820-840 experts due to placement drift.",
            "DO NOT SAY: 'the joiner runs to the resume iteration', '0.37 s' for R1 EPLB off pause, 'KV 10 ms', or 'weight copies' when EPLB is off.",
        ],
    },
    21: {
        "add_extra": [
            "[30-MIN PACING] Candidate to move to appendix / whiteboard (can cover in 1 sentence on slide 20: 'a failure mid-recovery just supersedes the generation, no rollback').",
        ],
    },
    22: {
        "add_extra": [
            "[30-MIN PACING] Keep (~1.5-2 min) — high-value discussion slide; fold slide 23 (Trade-offs) into this slide to save time.",
            "DEEP Q&A — WHY ARCHITECTURE DRIVES EVERY ROW:",
            "1) Communicator & requests: vLLM's DP engines each own their own requests (frontend routes directly to an engine), so on failure the dead engine's requests fail (HTTP 503 during recovery) and vLLM rebuilds Gloo under an external orchestrator. In TRT-LLM, rank 0 fetches and broadcasts requests to all ranks every step: a communicator rebuild can't abort in-flight waits early, drops mid-handout requests that some survivors already consumed, and in our 4-GB200 NCCL test cost ~1.7 s per rebuild + 206 us/step vs ~71 us ours. Keeping data in MNNVL host-exchange memory lets survivors read rank 0's already-landed data cleanly.",
            "2) Detection: Per-peer timeouts work in vLLM/SGLang because each engine gets its own requests, so peers only wait on the hung rank. In TRT-LLM, when rank 7 hangs, ranks 3-6 wait on 7, and ranks 0-2 end up waiting on rank 0's next handout — a per-peer timeout would blame rank 0 and kill the deployment. The wait-for graph follows arrows to the sink (waits on nobody) and evicts only that rank.",
            "3) Memory vs speed: vLLM/SGLang keep redundant expert slots in HBM all the time (real win: balances hot experts too, and covered experts recover by reroute alone; vLLM reloads uncovered ones from disk, SGLang from host RAM). Covering a full node loss that way would cost ~6-9 GB KV/GPU on R1 continuously. Our unbacked spare slots cost <=42 MiB/GPU healthy and borrow KV only while degraded, backed by 92 GiB/node host ring copy (or online EPLB's existing 366 GiB/node full host copy).",
            "4) Rejoin & elastic scaling (the honest gap): Our automatic per-rank rejoin beats manual relaunch, and our 0.31-1.4 s pause is close to vLLM's 0.82 s scale-up commit (16->20 GB200). Our real gap is elastic scaling ABOVE launch size (and planned scale-down): vLLM and SGLang (PR 33111) resize on orchestrator command by pre-reserving max_ep_size. That is Phase 3 for us (needs max_ep_size virtual ranges/mask + weight transfer from live peers).",
        ],
    },
    23: {
        "add_extra": [
            "[30-MIN PACING] Candidate to cut/merge into slide 22 (Comparison with vLLM and SGLang).",
        ],
    },
    25: {
        "add_extra": [
            "[30-MIN PACING] Keep (~1 min).",
            "VERIFIED FAILOVER BREAKDOWN (STUDY_GUIDE 3.2 — R1 EPLB off, 1 crash, median 2.2 s; runs 1.9, 2.2, 3.3 s): KV shrink 0.51 s (slowest rank; budget policy even when ~85 GB free vs 6.3 GB needed), workspace remap 0.14 s (3.77 GB fresh pages), backing+copies 0.75 s (backing ~0.70 s nearly fixed per call [r=-0.41 vs experts], real copies ~0.04 s), plan+install 0.18 s (plan 136-138 ms), hand-off 0.09 s, agreement 0.01 s (detect +3 ms, READY +10 ms), recompute 0.53 s (one context step ~590 ms vs ~190 ms normal context / 15 ms decode; prefix reuse keeps ~90%: 4,152 new vs 39,471 cached tokens on rank 0).",
            "DO NOT SAY: 'agreement 0.27 s', 're-prefills all its requests'.",
        ],
    },
    26: {
        "add_extra": [
            "[30-MIN PACING] Keep (~45 s). Great intuition check: at 128 req/GPU batches are full -> tracks GPU fraction; at 32 req/GPU batches absorb lost rank's load -> beats GPU fraction (86% R1 / 82% M3.1 on node loss); M3.1 k=1 dip is likely CUDA graph padding 34.5 -> 40.",
        ],
    },
    27: {
        "fix_text": [
            (
                "The cost is paid every step, by the rank-mask reads, the abort check and, with EPLB off, the slot table.",
                "On the final build (interleaved decode step), like-for-like cost is +0.20 ms (+1.3% of ~15 ms) at 32 req/GPU and +0.16 ms (+0.6%) at 128 req/GPU; EPLB off adds ~0.10 ms more (+0.30 ms total, +2.0%) from the static load balancer's slot lookup.",
            ),
        ],
        "add_extra": [
            "[30-MIN PACING] Keep (~1 min).",
            "VERIFIED ATTRIBUTION (STUDY_GUIDE 3.1): Most of the +0.20 ms is 118 A2A calls/step (59 MoE layers x dispatch+combine incl. MTP), loading the rank mask + incomplete-round word + per-peer branch AFTER cudaGridDependencySynchronize (on critical path). Mask read IS real (register variant saved 0.65 us dispatch, cost 0.36 us combine, job 9116386). Exact split among mask/word/branches is NOT measured. Per-step incomplete-round check (outside graph): +3.5 us GPU, +14 us host. EPLB-off extra ~0.10 ms is inferred (diff-of-diffs), not profiled.",
            "HOW TO CUT IT (not measured): load mask before cudaGridDependencySynchronize (host only writes between steps); capture per-step check in decode graph; fuse slot lookup into MoE kernel (MegaMoE already does; R1 runs use CuteDSL); add rank mask to MiniMax's faster small-decode A2A path.",
            "DO NOT SAY: '0.13 ms', '0.18 ms' (old build), or 'the mask read is cheap'.",
        ],
    },
    28: {
        "add_extra": [
            "[30-MIN PACING] Candidate to move to appendix if you keep slide 29 (Cascading failures) — or keep this and move 29. Showing both costs ~2 min.",
        ],
    },
    29: {
        "add_extra": [
            "[30-MIN PACING] Keep (~1 min) — strongest Phase 2 proof (3 overlapping crashes -> 13/16 GPUs -> 3 automatic rejoins, 0/45,792 failed).",
        ],
    },
    30: {
        "add_extra": [
            "[30-MIN PACING] Candidate to move to appendix (say 1 sentence on slide 32: 'GSM8K across healthy, degraded and rejoined stayed within 0.5 points').",
        ],
    },
    32: {
        "add_extra": [
            "[30-MIN PACING] Keep (~45 s).",
            "Additional single-crash hero numbers (final build): R1 9608103 (2.45 s, 0/35,178 failed, rejoin 0.32 s); MiniMax-M3.1 9608292 (1.79 s, 0/19,795 failed, rejoin 0.30 s).",
        ],
    },
    33: {
        "add_extra": [
            "[30-MIN PACING] Keep (~1.5-2 min) — high-value discussion slide for staff engineers.",
            "DEEP Q&A — COVERAGE COLUMN (WHAT EACH ACTUALLY NEEDS):",
            "- More MoE compute backends: Cutlass + CuteDSL NVFP4 work; TRTLLM-Gen falls back to Cutlass and DeepGEMM is rejected because they must accept VMM-backed spare-slot tensors and tune/dispatch only active slots.",
            "- More comm backends (DeepEP / NVSHMEM / NCCL): need (1) rank mask + abort check in kernels, (2) fencing / MR revocation against late writes (RDMA revokes MRs instead of fresh MNNVL pages), (3) dynamic shrink/grow without rebuilding the whole communicator or hanging on dead peers.",
            "- Attention TP: fails and rejoins as a TP group (losing 1 GPU loses that group's attention shards), and TP all-reduce must abort cleanly and re-form on rejoin.",
            "- Any spec decode / linear attn & Mamba: MTP and DSpark are done; arbitrary drafters need draft-state rewind on aborted step; Mamba/linear attention need recurrent state checkpoint/rewind or recompute (cannot rely on KV prefix reuse alone).",
            "- Disaggregated serving: KV transfer endpoints (NIXL/UCX) must drop dead decode/prefill ranks and register rejoined ranks without stalling live transfers.",
            "DEEP Q&A — RECOVERY COLUMN (CONCRETE ENGINEERING LEVERS & NUMBERS):",
            "- Faster failover (currently 2.2 s): (1) Overlap backing (~0.70 s) with remap collective (~0.14 s) -> est. ~0.27 s saved; (2) Resume survivors as plain decode on intact KV (rewind like rejected drafts) -> up to ~0.5 s saved, blocked on restoring MTP draft + overlap-scheduler state; (3) Fix KV shrink policy (spent 0.51 s even with 85 GB free vs 6.3 GB needed). NOTE: one physical allocation for all tensors is NOT viable (cuMemMap maps a handle from offset 0 only).",
            "- Hangs found in seconds (currently 60 s): safe timeout is blocked by long un-heartbeated host work (Python GIL, grammar compile); 5 s caused false eviction. Fix: heartbeat/progress reporting from slow host ops or move them off the step loop.",
            "- Faster rejoin (currently 0.31 s EPLB off / 1.39 s online): joiner is on the critical path twice (executor thread start + plan 7-9x slower). Reporting joining_ready only after executor loop is running & plan is done -> est. ~0.10-0.12 s; moving host-collective install out of pause -> ~50 ms. Vectorized planner helps online EPLB (0.86 -> 0.70-0.82 s) but not static (0.41 -> 0.41 s).",
            "- Lower healthy cost (+0.20 ms like-for-like): hoist rank-mask load before cudaGridDependencySynchronize; capture per-step incomplete-round check in decode graph; fuse slot lookup into MoE kernel (like MegaMoE); add rank mask to MiniMax's faster small-decode A2A path.",
            "- Back-to-back node losses: spare slots size for 1 node loss, and ring backup puts node X+1's only copy on node X. Fix: rebuild host backup onto surviving nodes in background while degraded, and allow multi-node spare sizing or graceful load shedding.",
            "- No SPOF (rank 0 / node 0): decouple HTTP frontend + request queue + authority from rank 0; run authority externally (or Raft/replicated) with startup record persisted outside node 0, and promote another rank as digest reference.",
            "- Phase 3 elastic resize: pre-reserve max_ep_size virtual ranges / mask bits + weight copy from live peers (like vLLM/SGLang PR 33111).",
        ],
    },
    34: {
        "add_extra": [
            "[30-MIN PACING] Keep brief (~20-30 s). Honest PR status: first 4-5 approved, CI approvers adding multi-GPU label, 18/18 E2E cases verified on GB200.",
        ],
    },
    35: {
        "add_extra": [
            "[30-MIN PACING] End of 30-min talk. Leave time for reflection + Q&A; save deep dives for the 1-hr whiteboard.",
        ],
    },
    # Appendix slides (slide 36 is the Appendix section header; A1 starts at slide 37)
    37: {
        "add_extra": [
            "CODE DETAILS (STUDY_GUIDE 2.6, membership_mnnvl_memory.py): rows_needing_fresh_pages is all-or-nothing (if ANY active rank maps an inactive rank's row or an asymmetric row -> remap ALL rows, else none). Borrows 3.77 GB/survivor from KV cache on R1 until the old process exits; a 1 s poll of free memory regrows the pool. Rejoin needs no fresh pages.",
        ],
    },
    42: {
        "add_extra": [
            "VERIFIED CRITICAL-PATH BREAKDOWN (STUDY_GUIDE 3.2 — R1 EPLB off, 1 crash, median 2.2 s): KV shrink 0.51 s | workspace remap 0.14 s | backing+copies 0.75 s (backing ~0.70 s, copies ~0.04 s) | plan+install 0.18 s (plan 136-138 ms) | hand-off 0.09 s | agreement 0.01 s | recompute 0.53 s (~90% prefix reuse, 4,152 new vs 39,471 cached tokens on rank 0, ~590 ms context step).",
            "DO NOT SAY: 'agreement 0.27 s', 're-prefills all its requests'.",
        ],
    },
    44: {
        "add_extra": [
            "VERIFIED R1 EPLB OFF CRASH PAUSE (STUDY_GUIDE 3.3): median 0.31 s (n=3: 0.30 / 0.31 / 0.43 s); max across all rejoins 1.467 s. Whole txn median: 0.61 s offline / 1.30 s online R1; 0.63 / 0.92 s MiniMax.",
        ],
    },
    45: {
        "fix_text": [
            (
                "The KV cache step is under a tenth of a second, since the replacement brings its own memory.",
                "With EPLB off/offline, KV does NO work and 0 experts are loaded (~10 ms is all-to-all workspace remap).",
            ),
            (
                "while every rank maps the replacement's host memory, gathers requests and runs to the agreed resume step.",
                "while every rank maps the replacement's host memory and gathers requests. (The joiner calls resume_at_iteration(resume+1) and runs NO catch-up iterations!)",
            ),
        ],
        "add_extra": [
            "VERIFIED BREAKDOWN OF 0.31 s PAUSE (R1 EPLB off crash, STUDY_GUIDE 3.3): ~1/2 request gather (142-197 ms, waiting for joiner executor thread to start, device sync, prepare, admission-epoch poll, allgather) | ~1/3 placement (survivors 16 ms, waiting on joiner plan 7-9x slower) | ~1/8 hand-off (44 ms host-collective install) | ~5% barrier 1 | ~5% remap (~10 ms, NO KV work, 0 experts). Online EPLB: 1.39 s (plan ~0.5 s, copies ~0.4 s for 820-840 experts reloaded).",
            "DO NOT SAY: '0.37 s', 'KV 10 ms', 'weight copies' (EPLB off), 'the joiner runs to the resume iteration'.",
        ],
    },
    46: {
        "add_extra": [
            "CAVEAT (STUDY_GUIDE 3.3): Vectorized planner helps online EPLB (0.86 -> 0.70-0.82 s) but NOT static/EPLB-off (0.41 -> 0.41 s), and currently lives on a local branch, in no PR.",
        ],
    },
    47: {
        "add_extra": [
            "NOTE: This is the two-crash paired run (job 9551528: r5 at 0 s, r9 at 63 s; rejoins 207 s, 268 s; 55-63k drain spikes came from two backlogs). Slide 5 now uses the single-crash paired run (job 9608103).",
        ],
    },
}


def patch_notes(slide_num, notes):
    p = PATCHES.get(slide_num)
    if not p:
        return notes
    out = list(p["replace_notes"]) if "replace_notes" in p else list(notes)
    for old, new in p.get("fix_text", []):
        out = [b.replace(old, new) if isinstance(b, str) else b for b in out]
    if p.get("add_extra"):
        if EXTRA not in out:
            out.append(EXTRA)
        out.extend(p["add_extra"])
    return out


class RefDeck(build.Deck):
    def __init__(self):
        super().__init__()
        self._num = 0

    def _next(self):
        self._num += 1
        return self._num

    def title(self, title, speaker, event, notes):
        n = self._next()
        super().title(title, speaker, event, patch_notes(n, notes))

    def agenda(self, items, notes):
        n = self._next()
        super().agenda(items, patch_notes(n, notes))

    def section(self, word, notes, start_appendix=False):
        n = self._next()
        super().section(word, patch_notes(n, notes), start_appendix=start_appendix)

    def figure(self, title, figure, notes, width=build.CONTENT_W):
        n = self._next()
        p = PATCHES.get(n, {})
        fig = p.get("figure", figure)
        super().figure(title, fig, patch_notes(n, notes), width=width)

    def statement(self, paras, notes, size=72, width=build.CONTENT_W):
        n = self._next()
        super().statement(paras, patch_notes(n, notes), size=size, width=width)

    def lines(self, title, items, notes, size=64, pitch=2.5, width=build.CONTENT_W):
        n = self._next()
        return super().lines(title, items, patch_notes(n, notes), size=size, pitch=pitch, width=width)

    def columns(self, title, cols, notes, size=52, pitch=2.1):
        n = self._next()
        super().columns(title, cols, patch_notes(n, notes), size=size, pitch=pitch)

    def table(self, title, header, rows, notes, widths, size=44, pitch=2.0, accent_col=None, quiet_col=None):
        n = self._next()
        super().table(title, header, rows, patch_notes(n, notes), widths, size=size, pitch=pitch,
                      accent_col=accent_col, quiet_col=quiet_col)

    def code(self, title, text, notes, size=44):
        n = self._next()
        super().code(title, text, patch_notes(n, notes), size=size)

    def save_ref(self):
        OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(OUT_PPTX))
        build.write_notes(self.prs, OUT_NOTES)
        print(f"wrote {OUT_PPTX} ({len(self.prs.slides)} slides) and {OUT_NOTES}")


if __name__ == "__main__":
    d = RefDeck()
    talk.talk(d)
    d.save_ref()
