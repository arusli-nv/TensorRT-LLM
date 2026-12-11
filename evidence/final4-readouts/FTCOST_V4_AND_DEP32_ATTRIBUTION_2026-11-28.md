# `l128` Decode-Step Attribution on Shipping `28b978bae3` (`f4-ftcost-v4` 9419684 + `f4-ftcost-dep32` 9419806)

Audited 2026-11-28 22:10 PT directly from `prof-l128` (`torch.profiler` CUPTI traces, isolating full-model `cudaGraphLaunch` decode replays with >=1,000 kernels to exclude prefill and single-proc client lag) and `EXECUTOR_STAGES` (`TLLM_EXECUTOR_STAGE_TIMING=1`).

---

## 1. Pure GPU Decode-Graph Replay (Zero Prefill, Zero Client Lag)

### 1A. DEP16 (`f4-ftcost-v4` `9419684`, R1 NVFP4, 4 nodes × 4 GB200, `l128`, rank 0 median across full decode graphs)

| Arm | Commit | Graphs | Kernels/graph | GPU Graph Span (ms) | `a2a_disp` | `a2a_comb` | `a2a_sani` | `route_no_red` | `attn_mla` | `gemm` | Wall step (ms, ranks 0/4/8/12) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `01-none-main` | `ad2ed4a46f` | 9 | 1,938 | **25.848** | 1.634 | 4.974 | 0.879 | 0.000 | 5.647 | 14.360 | 35.74 |
| `07-none-main2` | `ad2ed4a46f` | 9 | 1,938 | **25.914** | 1.606 | 4.991 | 0.851 | 0.000 | 5.658 | 14.310 | 38.33 |
| `02-none-ftoff` | `28b978bae3` | 9 | 1,938 | **25.727** | 1.624 | 4.831 | 0.866 | 0.000 | 5.638 | 14.376 | 38.52 |
| **`03-none-ft`** | `28b978bae3` | 8 | **1,997 (+59)** | **26.211 (+0.330 ms / +1.28%)** | 1.690 | 5.094 | 0.893 | **0.275** | 5.643 | 13.998 | **39.15** |
| `04-offline-main` | `ad2ed4a46f` | 19 | 1,997 | **25.818** | 1.792 | 3.675 | 0.990 | 0.515 | 5.642 | 14.310 | 36.61 |
| `05-offline-ftoff` | `28b978bae3` | 15 | 1,997 | **25.808 (-0.010 ms / -0.04%)** | 1.867 | 3.739 | 1.063 | 0.517 | 5.641 | 14.306 | 38.45 |
| **`06-offline-ft`** | `28b978bae3` | 19 | **1,997 (+0)** | **25.748 (-0.070 ms / -0.27%)** | 1.784 | 3.809 | 0.930 | 0.522 | 5.640 | 14.284 | **39.52 (+2.91 ms)** |

### 1B. DEP32 (`f4-ftcost-dep32` `9419806`, R1 NVFP4, 8 nodes × 4 GB200, `l128`, rank 0; COMPLETE ABBA BOOKEND)

| Arm | Graphs | Kernels/graph | GPU Graph Span (ms) | `a2a_disp` | `a2a_comb` | `a2a_sani` | `route_no_red` | `attn_mla` | `gemm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01-none-main` | 20 | 1,938 | **28.083** | 1.940 | 7.458 | 1.025 | 0.000 | 6.776 | 12.689 |
| `04-none-main2` | 20 | 1,938 | **27.946** | 2.065 | 7.469 | 1.154 | 0.000 | 6.588 | 12.563 |
| **`main` ABBA mean** | 40 | 1,938 | **28.015** | 2.003 | 7.464 | 1.090 | 0.000 | 6.682 | 12.626 |
| `02-none-ft` | 20 | **1,997 (+59)** | **28.432** | 2.232 | 7.446 | 1.314 | **0.175** | 6.609 | 12.455 |
| `03-none-ft2` | 20 | **1,997 (+59)** | **28.625** | 2.421 | 7.487 | 1.493 | **0.175** | 6.737 | 12.459 |
| **`ft` ABBA mean** | 40 | **1,997 (+59)** | **28.529 (+0.514 ms / +1.83%)** | **2.327 (+0.324)** | **7.467 (+0.003)** | **1.404 (+0.314)** | **0.175 (+0.175)** | 6.673 | 12.457 |

---

## 2. Host-Side Bottleneck Discovered in `prof-l128` + `EXECUTOR_STAGES`

Why did `06-offline-ft` take **+2.91 ms/step** longer wall time (`39.52 ms` vs `36.61 ms`) when its GPU decode graph was **-0.07 ms faster** (`25.748 ms` vs `25.818 ms`)?

- In `EXECUTOR_STAGES` (steady-state `iter=1499..2999`, rank 0), `process_prev` jumped **`+2.68 ms`** in offline (`12.11 -> 14.79 ms`) and **`+3.88 ms`** in none (`12.16 -> 16.04 ms`).
- In `prof-l128` `cuda_runtime` events, **`cudaStreamSynchronize` + `cudaMemcpy2DAsync` counts** on Node 0 (ranks `0, 1, 2, 3`) and remote ranks (`4, 8, 12`) were:
  - `main` (`01-none-main`, `04-offline-main`) & `ftoff`: **0** `cudaStreamSynchronize` calls.
  - **`06-offline-ft` (DEP16, ~1.0 s window):**
    - Node 0: `r0: 3,359 (29 ms)`, **`r1: 50,872 (439 ms)`, `r2: 42,403 (475 ms)`, `r3: 42,663 (471 ms)`**
    - Remote nodes: `r4: 55,481 (473 ms)`, `r8: 55,383 (481 ms)`, `r12: 55,798 (490 ms)`
  - **`02-none-ft` / `03-none-ft2` (DEP32, ~1.4 s window):**
    - Node 0: `r0: 756 (7 ms)`, **`r1: 107,747 (893 ms)`, `r2: 92,921 (1,018 ms)`, `r3: 93,180 (1,015 ms)`**
- **Root cause in `cpp/tensorrt_llm/nanobind/runtime/hostExchange.cpp:229-258` + `tensorrt_llm/_torch/distributed/mnnvl_host_exchange.py:177`:**
  - `_SPIN_S = 150e-3` (150 ms) causes every waiting rank (`r1..rN-1`) to spin in a zero-sleep `while (true)` loop calling `cudaMemcpy2DAsync(D2H) + cudaStreamSynchronize(stream)` every **`~10.5 µs`** while Rank 0 completes its CPU-bound `process_prev` + `schedule` + HTTP IPC (`~10–15 ms` at `l128`).
  - That generates **~135k–293k CUDA D2H copies + stream syncs per second on Node 0 alone** (3 cores + copy engines + CUDA driver contention on the exact host running Rank 0 and the HTTP frontend).
- **Cross-check to run on `SMOKE-FIN4S` / `P1S` (`client_procs=4`):** Check how much of the `+2.7–3.9 ms` `process_prev` delta remains once the single-process client on Node 0 is replaced by sharded `client_procs=4`, and note reducing `_SPIN_S` (e.g. `150 ms -> 0.5-1 ms`, or polling host-mapped memory instead of `cudaMemcpy2DAsync + cudaStreamSynchronize`) as a concrete, high-impact optimization in Future Work / PR H.
