Title: [None][perf] Wide-EP fault tolerance: replacement rank reads ahead only its load plan
Base: feat/wide-ep-ft-mvp (draft)

## Summary

Stacked on #23193. Once #23193 is updated, only the last commit is new.

A replacement rank now reads ahead only the checkpoint bytes that it loads. Rank-striped read-ahead splits the checkpoint's reads among the ranks of a node and coordinates them with collectives. A replacement starts alone, so in #23193 it falls back to native checkpoint I/O and reads its weights through page faults. With this change it reads ahead by itself, without collectives, and only the byte ranges of the tensors that its weight mapper's load plan selects. For DeepSeek-R1 on 16 GPUs the plan is about 50 GB of a 413 GB checkpoint. The bytes read from storage barely fall, because the page faults of an unplanned replacement already read about the same amount. The gain comes from reading ahead in the right order, not from reading less.

## What changes

- **`Distributed.starts_alone`** returns whether this rank replays its startup as a replacement. The weight loader asks it, so the startup no longer overrides a replacement's checkpoint I/O policy, and a replacement keeps the deployment's policy.
- **Read-ahead of the load plan.** On a rank that starts alone, `open_weight_session` turns the plan's exact selection into byte ranges, joins the tensors that are adjacent in a file, and reads the ranges ahead with one local reader. `build_local_plan` now takes `(path, offset, length)` ranges, and a whole file is `(path, 0, size)`. The memory admission and the page-fault refresh count only the bytes that are read ahead. The weights still map every file, so a tensor that the plan misses is read by its page faults.
- **Fallback.** Without an exact plan, a rank that starts alone loads natively with the native prefetch, which it runs alone. With the native policy, a replacement loads natively as the original ranks do.
- **`DeepseekV3HfWeightMapper`** builds an exact plan for `DeepseekV3ForCausalLM` and `DeepseekV32ForCausalLM`. The plan holds:
  - every tensor that is not a routed expert's;
  - the routed experts that each MoE layer loads, which are its initial local experts and, with online EPLB host weights, the experts whose host weights this rank shares;
  - the MTP layers' experts, mapped to the checkpoint's MTP layers as `DeepseekV3WeightLoader` maps them;
  - every expert's scalar scales, which the quantization methods reduce over all experts.
- `model_loader` passes the weight mapper into the weight session.

With fault tolerance off nothing changes. `starts_alone` is false without a startup record, only a rank that starts alone builds a load plan, and whole-file ranges give the same read-ahead plan as before.

## Results

A replacement now loads its model in less than half the time, and it rejoins more than 2 minutes sooner. No request failed.

| Replacement rank | Model loading | Weight population | Removal commit to rejoin |
|---|---|---|---|
| Rank 4, before | 251 s | 203 s | 341 s |
| Rank 4, after | 118 s | 75 s | 206 s |
| Rank 8, before | 215 s | 176 s | 311 s |
| Rank 8, after | 88 s | 48 s | 173 s |

The run did not pass the rule we fixed before it, on two of its four criteria.

- **Load window under 120 s.** Rank 8's replacement took 100 s from its process start to its loaded model, but rank 4's took 132 s. Both were faster than the same ranks' first starts, at 177 s and 178 s. The 120 s budget assumed that the load is bound by its reads. The reads ended 35 s after the read-ahead started. What follows is weight population, the copies into the model, which took 75 s on rank 4 and 48 s on rank 8. This change removes the part of population that waited on page faults, and what remains is the floor that a first start also pays.
- **Major page faults at most twice the first start's.** The replacements took about 6 to 7 times as many, 77 k and 82 k against 11 k and 13 k. The extra faults all fall inside the read-ahead window. The loader maps and touches tensors while the read-ahead still reads them. Each replacement read 90.0 GB (rank 4) and 92.0 GB (rank 8) from storage against the 52 GB it read ahead, and the control's replacements read 95 to 97 GB. The extra faults are an unverified sign that part of the checkpoint is read twice. Page faults may reach a range before the reader does, or the file system's fault read-ahead may pull in neighboring experts that the plan skips. We did not separate these. The faults did not lengthen the reads, which took 35 s against a first start's 42 s.

The other two criteria passed. Each replacement read ahead with one local reader and was assigned 50.4 GB, inside the bound we set, and 0 of 43,008 requests failed in each cycle. The remaining ranks' degraded throughput was the same as before within noise.

## Known limitations and follow-ups

- The "activated" log line prints the plan's bytes under `checkpoint_bytes` for a rank that reads alone, not the checkpoint's size.
- A checkpoint MoE layer with no matching model module drops its experts from the plan, and the plan still counts as exact. Those tensors are read by page faults, which is correct but slower.

Method: DeepSeek-R1-0528 NVFP4 at DEP16 on 4 GB200 nodes, offline EPLB, 2,048 concurrent requests. One launch killed rank 4's process and then rank 8's, and each replacement loaded and rejoined, so each row is one replacement. The "before" rows come from an earlier launch of #23193 with the same harness and kills, on other nodes. The measured build was this change on an earlier revision of #23193, with an unrelated MLA fix applied. A sampler read each process's `/proc` counters every 2 s; the load window runs from a process's first sample to its model-loaded log line, and the other times come from the loader's model loading metrics and the membership log.

## Test coverage

- `test_rank_striped_read_ahead.py`
  - `test_rank_that_starts_alone_reads_ahead_only_its_load_plan`: with an exact plan, a replacement reads exactly the selected bytes with one reader and no collectives, and the weights still hold every tensor; with a conservative plan, it loads natively with prefetch and reports why.
  - `test_extent_plan_reads_exactly_the_given_byte_ranges`: `build_local_plan` splits the given ranges into chunks and assigns exactly their bytes.
  - `test_load_plan_ranges_join_tensors_adjacent_in_the_file`: adjacent tensors become one range.
  - `test_extent_plan_is_complete_disjoint_and_fair` now passes whole-file ranges.
- `test_deepseek_v3_weight_mapper.py`: both architectures get the mapper for HF and MX checkpoints, and its exact plan selects every other tensor, each layer's loaded experts, the shared host-weight experts, the MTP layers' experts and the scalar scales.
- `test_startup_record.py` `test_only_a_replaying_replacement_starts_alone`: `starts_alone` is true only while a replacement replays its startup.
- `test_startup_group.py` `test_replacement_starts_alone`: a replacement keeps every checkpoint I/O policy and still skips the KV cache estimation.
- `test_model_loader_checkpoint_io.py` `test_read_ahead_copies_inside_weight_session_and_reports_its_timings`: the model loader passes the weight mapper into the weight session.
- `test_weight_loader.py` runs unchanged, for the native loader's prefetch on a rank that starts alone.
