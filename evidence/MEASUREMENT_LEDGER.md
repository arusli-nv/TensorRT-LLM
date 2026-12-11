# Wide-EP Fault Tolerance — Measurement Ledger & Evidence Provenance

Complete raw tables, build provenance, and Slurm job IDs backing [DESIGN_DOC.md](../design/DESIGN_DOC.md).

## Evidence-generation ledger

Measurements come from two consecutive builds of the same C++ engine (`main` baseline `678cdbf0ee`):

| Dataset / build | Scope & sample unit | Figures & sections |
|---|---|---|
| Matched validation suite (`3306c2bc75` C++ + Python) | 16-GPU closed-loop crash/hang/node-process loss (`n=1` per model × mode × kind), main warm restarts, pooled 16/32-pass GSM8K non-inferiority | Figs 10, 11, 17; recovery latency, failover breakdown, degraded throughput, GSM8K accuracy |
| Extended validation suite (`28b978bae3`, same C++ binary + 3 Python fixes) | Sharded 8-worker steady-state overhead (`2` shards/cell), CUPTI DEP16/DEP32, 4-shard R1 open-loop (`4` shards across 3 seeds), in-flight GSM8K, 5-rank cascade, 10-cycle soak, DEP32 scale probe, unforced MTP | Figs 13, 14, 15; open-loop multi-fault, steady-state overhead, CUPTI profiling, stress validation, 32-GPU scaling |
| Post-MVP optimization suite (`wide-ep-ft/opt-v1`, head `d514d08e7b` over `28b978bae3`) | Paired 16-GPU R1 failover (`9447232`, `9445092`) and interleaved ABCA steady-state (`9448353`, `9445093`) on identical 4-node GB200 allocations; unit/live tests (`9442531`, `9443300`) | Figs 6, 12, 16; `data/opt_v1_failover.csv`; coalesced VMM backing, Grace coherent host polling |

## 1. Pure-decode GPU & host attribution (`l128`, CUPTI CUDA-graph replays)

Isolated pure-decode `cudaGraphLaunch` replays (>=1,000 kernels, zero prefill, zero client lag) on DeepSeek-R1-0528 NVFP4 (`f4-ftcost-v4 9419684` at DEP16; `f4-ftcost-dep32 9419806` full 4-arm ABBA at DEP32; build `28b978bae3`):

| Scale & EPLB mode | Arm | Pure-decode GPU graph time | Delta vs `main` | Extra GPU kernels / step | Waiting-rank D2H poll rate (`waitForSlots`) |
|---|---|---:|---:|---:|---:|
| DEP16, `offline` EPLB | `main` | 25.818 ms | — | 0 | 0 / s |
| DEP16, `offline` EPLB | `ftoff` | 25.808 ms | -0.010 ms (-0.04%) | 0 | 0 / s |
| DEP16, `offline` EPLB | `ft` | 25.748 ms | -0.070 ms (-0.27%) | 0 | 42k-55k / s |
| DEP16, `none` EPLB | `main` (2-arm mean) | 25.881 ms | — | 0 | 0 / s |
| DEP16, `none` EPLB | `ftoff` | 25.727 ms | -0.154 ms (-0.59%) | 0 | 0 / s |
| DEP16, `none` EPLB | `ft` | 26.211 ms | +0.330 ms (+1.28%) | +59 `moeComputeRouteNoRedundant` (+0.275 ms) + A2A mask (+0.21 ms) | 42k-55k / s |
| DEP32, `none` EPLB | `main` (ABBA arms 1+4) | 28.015 ms | — | 0 | 0 / s |
| DEP32, `none` EPLB | `ft` (ABBA arms 2+3) | 28.529 ms | +0.514 ms (+1.83%) | +59 `moeComputeRouteNoRedundant` (+0.175 ms) + A2A mask (+0.64 ms) | 63k-77k / s |

## 2. Extended validation runs (`28b978bae3`)

| Check | Job ID | Scope & config | Outcome & key numbers |
|---|---|---|---|
| 5-rank cascade | `9417607` (`f4-CASCADE`) | R1 DEP16, sequential 16→15→14→13→12→11→16 | **VALID / PASS**; all 5 drops committed and rejoined cleanly |
| 32-GPU node-process loss & rejoin | `9403609` (`online`) & `9417719` (`none`) | R1 DEP32, 2 runs per mode | **VALID / PASS**; `online` (`9403609`): `kill->commit` 2.26–2.49 s, 28 survivors at 91.3–93.8% healthy tok/s; `none` (`9417719`): `kill->commit` 2.3–3.0 s, rejoin pause 0.67–0.69 s |
| In-flight GSM8K (R1) | `9421196` (`f4-INFLIGHT-K-R1`) | R1 DEP16, online EPLB, 3 consecutive node losses | **PASS**; 192/192 in-flight answered, 0 err, 0 malformed, paired `losses-wins` = +1, -1, 0 (net 0); rejoin pause 3.89 s |
| In-flight GSM8K (MiniMax) | `9421195` (`f4-INFLIGHT-K-DS`) | MiniMax-M3.1-Flash DEP16, online EPLB, 3 windows | **2/3 valid windows PASS** (128/128 in-flight, 0 err, 0 malformed, `losses-wins` 0, +2); `w0` also recovered unplanned >60 s rank-14 stall in main's MSA sparse-prefill `build_k2q_csr`; `w2` invalid (harness missed restarted rank-14 PID) |
| 10-cycle crash/rejoin soak | `9420812` (`f4-VERIFY28B-B2`) | R1 DEP16, EPLB `none`, 10 kill/rejoin cycles (1h42m) | **10/10 back at N, LIFECYCLE PASS; FAILED pre-registered `DRIFT_FLAG`** (`/dev/shm` flat +-1 MiB). Post-run attribution: node-0 `AnonPages` +745.5 MiB/cycle = benchmark client `maxrss` +729 MiB/cycle (`10926->18216 MiB`, 97.8%); 4 GPUs +81..+133 MiB/cycle OLS over `c2..10` caused by single cycle-2 dip (all 16 GPUs ended `c10` -458 to -2,276 MiB below `c1`) |
| Fence vs auto A2A on `main` | `9421583` (`f4-P1S-A2A`) | MiniMax-M3.1-Flash + DSpark DEP16, `none`, `client_procs=8`, `l32` | **Incomplete under standing rule (warmup-only lag); informational readout +0.10% median (+0.50% mean)**: `main-fence` median 52,591 vs `main-auto` median 52,539 tok/s (9% p95 client CPU, <=2.0 ms measured lag) |
| KV block reuse + MTP | `9421584` (`f4-KVREUSE-normal`) | R1 DEP16, online EPLB, `enable_block_reuse: true` + MTP | **3/3 FAIL (stall, main MLA `split_kv` race)**: arm 1 hung before kill; arms 2 & 3 committed the node loss and resumed serving (32 recomputed requests), then hit the MLA race during rejoin; `kv_preempted` check failed on all 3 arms and load client ran at 108% CPU |
| Open-loop R1 hang & timelines | `9420791` (`f4-OLH`) + `9426291` (`f4-OLHR`) | R1 DEP16, `none`, 3 shards + same-seed `s0` re-run (`s0r`), 5 failures/shard, 0.8× Poisson rate | **4/4 shards VALID, AUDIT PASS (0 issues), LIFECYCLE PASS**: pooled across all 4 shards: 4/4 valid hang (mean peak 166.9% at +180 s; per-window 161.3–203.0%; 3-shard `s0r+s1+s2` mean peak 156.2%), 10/12 crash (`s0r` 5/5 valid), 3/4 node loss (`s0r` `kill->commit` 7.7 s, rejoin pause 0.65 s). Rank-0 `EXECUTOR_STAGES` logs prove degraded slowdowns (`wall` up to 160.4 ms, `thread_cpu` 132.5 ms/step) are `O(inflight)` rank-0 host backlog (`inflight > 1,500–2,000`), not joining-node startup contention |

## 3. Sharded-client healthy throughput (`f4-P1S-1..4` jobs `9421578`–`9421582`, plus completion packs `9434605` `f4-P1S-R1C` & `9434606` `f4-P1S-M3E`, `client_procs=8`)

Every shard ran a symmetric 5-launch palindrome (`2× FT-on`, `2× FT-off`, `1× main`) on the same 4 nodes (`15 shards × 5 launches × 2 loads = 150` measured runs in `../design/data/p1s_healthy.csv`). Across all 150 measured runs, `0` measured heartbeats exceeded 10 ms lag. Five of six `(model × EPLB)` cells have **2/2 strict-valid shards** (`PASS`); MiniMax-M3.1-Flash `online` has `1/2` strict-valid shards (`s3` strict PASS, `s2` warmup-only lag `13–29 ms` during `warmup-l128`, `0` timed-window lag).

Because MiniMax-M3.1-Flash completes a short `l4` burst in ~45 s (`~3.4 ms/step`), a single ~0.9 s online-EPLB weight rebalance inside a 45 s burst raises `p99_ttft` from ~430 ms to 1,350–2,005 ms and swings raw `l4` wall-clock `output_throughput` by ~6–9% even between identical runs (`FT-on / main` `-6.37%`), while steady decode speed (`1/p50 TPOT`) shifts by only `-1.23%` (`+1.24%` TPOT). Accordingly, Figure 14 plots paired sustained `output_throughput` at `l128` alongside paired decode speed (`1/p50 TPOT`) at `l4`; both raw `output_throughput` and `p50_tpot_ms` are preserved in `p1s_healthy.csv`.

| Model & EPLB mode | Strict shards | `l128` `FT-on / main` tok/s | `l4` `FT-on / main` `1/p50 TPOT` | `l4` `FT-on / main` raw tok/s | Verdict (strict) |
|---|---:|---:|---:|---:|---|
| DeepSeek-R1, `none` | 2/2 (`s0`, `9434605/s0`) | `-1.73%` | `-1.59%` | `-1.59%` | **PASS (2/2 strict)** |
| DeepSeek-R1, `offline` | 2/2 (`s1`, `9434605/s1`) | `-1.37%` | `-0.43%` | `-0.42%` | **PASS (2/2 strict)** |
| DeepSeek-R1, `online` | 2/2 (`s1`, `9434605/s2`) | `-2.04%` | `-1.43%` | `-1.39%` | **PASS (2/2 strict)** |
| MiniMax-M3.1-Flash, `none` | 2/2 (`9421581/s0,s1`) | `-1.05%` | `-1.74%` | `-0.97%` | **PASS (2/2 strict)** |
| MiniMax-M3.1-Flash, `offline` | 2/2 (`9434606/s0,s1`) | `-0.93%` | `-1.01%` | `-0.53%` | **PASS (2/2 strict)** |
| MiniMax-M3.1-Flash, `online` | 1/2 (`9434606/s3`; `s2` warmup-only lag) | `-1.21%` | `-1.23%` | `-6.37%` (rebalance TTFT jitter) | 1/2 strict + 1 warmup-only |

## 4. Real MTP acceptance (`f4-MTPR`, job `9421580`, R1 DEP16 `none`, `mtp_force=0`, 2 shards × ABBA, `n=4` pairs)

Formally `incomplete` under the standing strict rule due to warmup-only `warmup-l32` lag (`18–42 ms`; all measured runs `<= 2.0 ms`) and a generic validator rule requiring `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1`. Informational paired readout (`n=4` pairs, 95% t-CI):

| Load | Acceptance length (`FT vs main`) | Output `tok/s` (`FT vs main`) | `TPOT p50` (`FT vs main`) | Mean effective tokens/step (`main` / `FT`) |
|---|---:|---:|---:|---:|
| `l32` | `-0.038% [-0.243%, +0.168%]` | `-1.17% [-1.97%, -0.36%]` | `+1.66% [+0.99%, +2.33%]` | `1.9466` / `1.9458` |
| `l128` | `+0.007% [-0.067%, +0.082%]` | `-0.70% [-3.74%, +2.35%]` | `+0.57% [-3.39%, +4.53%]` | `1.9464` / `1.9466` |

## 5. Closed-loop downtime summary (matched validation suite, `n=1` per EPLB mode)

Full conservative 1 s timestamp-granularity `[lo, hi]` brackets from `design/data/failover.v2.csv` and `m3_failover.v2.csv`; `DESIGN_DOC.md` reports the exact interval midpoints (R1: `2.7–3.4 s` crash, `7.3–8.8 s` node-process loss, `64.1–64.3 s` hang; MiniMax-M3.1-Flash: `1.8–2.9 s` crash, `3.7–4.7 s` node-process loss, `61.8–63.9 s` hang).

| Failure | Main warm restart, R1 | Main warm restart, MiniMax-M3.1-Flash | FT server downtime `[lo, hi]` / client max ITL, R1 | FT server downtime `[lo, hi]` / client max ITL, MiniMax-M3.1-Flash |
|---|---|---|---|---|
| Rank crash | 4.9–8.4 min | 6.8–7.9 min | 2.2–3.9 s / 4.4–5.8 s | 1.3–3.4 s / 3.4–4.8 s |
| Node-process loss | >=4.9–8.4 min (not measured) | >=6.8–7.9 min (not measured) | 6.8–9.3 s / 9.9–11.2 s | 3.3–5.2 s / 6.0–7.8 s |
| Rank hang | 9.9–13.4 min (est.: 300 s + restart) | 11.8–12.9 min (est.: 300 s + restart) | 63.6–64.8 s / 60.6–61.0 s | 61.4–64.4 s / 60.5–63.8 s |

## 6. Post-MVP optimization validation (`wide-ep-ft/opt-v1`, head `d514d08e7b`, pushed to `fork`)

Three PR-grade commits over `28b978bae3`: `3be5b9fb39` (`HostExchange` Grace `HOST_NUMA + FABRIC` coherent atomic-acquire polling, 0 GPU HBM, 0 GDRCopy), `01c0ff1eab` (`UnbackedSlotMemory` dynamic run-coalescing + lazy `{32, 8, 2} MiB` scratch tiles), `9dd095cad3` (`EplbExpertRestore` async `non_blocking=True` `/dev/shm` copies), plus test stub `d514d08e7b`.
- **Build & unit/live verification:** `9442531` (`moeLoadBalancerTest` 27/27 PASS), `9443300` (`test_host_exchange.py` + `test_spare_slots.py` 103/103 PASS; 4-GPU live check `host_accessible=True, local_device_bytes=0`), cross-node probe `9442059` (`0` torn reads / 80k packets, `29.2 us` RTT).
- **Paired 16-GPU R1 node-process-loss failover (`design/data/opt_v1_failover.csv`, Figure 12, 3,072/3,072 reqs, 0 errors, full rejoin):**
  - `9447232` (`nvl72097-T[10-13]`, Online EPLB): VMM `back`+GDR med `3,236 -> 705 ms` (`4.6x`), total survivor restore med `4,362 -> 1,969 ms` (`-54.9%`, max `4,753 -> 2,045 ms`), rank-0 failover `host_step_time` `5,192 -> 2,483 ms` (`2.09x`), failover-window `max_itl` `8.60 -> 7.62 s` (`kill->commit` `4.88 -> 2.37 s`; full-run `max_itl` hit `11.80 s` ~90 s later during degraded serving under continuous 1-layer/iter rebalancing).
  - `9447232` (`nvl72097-T[10-13]`, No EPLB): VMM `back` med `2,798 -> 534 ms` (`5.2x`), combined `back + load` wall `4,274 -> 2,468 ms` (`-42.3%`), total restore `5,376 -> 3,520 ms` (`-34.5%`), client `max_itl_ms` `8.90 -> 8.34 s`.
  - `9445092` (independent rack `nvl72155-T[09-12]`, No EPLB): VMM `back` med `2,532 -> 489 ms` (`5.2x`), combined `back + load` wall `4,063 -> 2,280 ms` (`-43.9%`), total restore `4,963 -> 3,645 ms` (`-26.6%`, `remap` spiked `135.5 -> 613.0 ms`), client `max_itl_ms` `9.92 -> 8.45 s`.
  - *Async copy attribution:* Async `/dev/shm` copies sped up isolated 4-GPU copy microbenchmarks `3.4–6.7x` (`9442081`), but end-to-end post-`back` collective `load` did not shrink (`0.34 -> 0.33 s` online EPLB; `1.31 -> 1.75 s` on `9447232` and `1.27 -> 1.53 s` on `9445092` no-EPLB because faster `back` stopped hiding node-0 staging behind slower-`back` peers and exposed NCCL `allgather` + Python overhead).
  - Steady-state GPU memory delta: `{32, 8, 2} MiB` tiled scratch adds `+31 to +41 MiB` peak HBM over MVP baseline (`82–102 MiB` total peak HBM vs `main`, `-41 MiB` KV quota at `0.5x`, `< 0.1%` of KV cache).
- **Single-shard 16-GPU R1 interleaved ABCA steady-state (`c=4, 32, 128` req/GPU, pinned tactics):**
  - `9448353` (`nvl72171-T[02-03,05,18]`, Offline EPLB, 4 parallel clients at `c=2048`, `n=2` repeats): `main_a`/`main_b` brackets matched (`bs=128` `host_step_time` med `26.04`/`26.08 ms`, p90 `27.21`/`27.23 ms`, mean `97.5k tok/s`). Pooled `before -> after` at `bs=128`: p90 `29.07 -> 27.86 ms`, p99 `80.78 -> 57.71 ms` (max `1,818 -> 599 ms`), throughput `90.7k -> 95.1k tok/s` (`-2.4%` vs `main`). Repeat variance was wide (`before`: `r0=83.3k, r1=98.1k`; `after`: `r0=96.3k, r1=93.9k`), so multi-shard confirmation matching Figure 14's protocol is needed for steady-state throughput claims.
  - `9445093` (`nvl72156-T[03-04,06-07]`, No EPLB): **excluded from `DESIGN_DOC.md`** — config omitted top-level `max_batch_size: 128`, causing unplanned 60 s hang evictions during `c2048_r1` on `before` and `after` and aborting `04_main_b`.
