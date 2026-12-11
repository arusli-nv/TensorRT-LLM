# Survivor KV quota after rejoin (commit 79dc3673bb; RFM = `_torch/pyexecutor/rank_failure_memory.py`)
Verdict: the quota formula behaves as designed (no ratchet). Device memory outside the KV pool leaks at the first
restore on DeepSeek-R1 only. Every R1 run loses about 1.2 GB per survivor; 7 of 12 runs lose about 8.7 GB (15%).
That memory never becomes free, so the pool, which grows only into free memory, never takes it back. The cause is
not yet attributed. No throughput cost at the benchmark loads. It is a bug against the design's intent.
Mechanism
- Shrink (RFM:268-331): quota = startup - backed spare slots - restore_bytes (RFM:100). `free_to_keep` = free memory
  plus the pool's deficit, read before the shrink (RFM:296-300, 323). That is F0, the pre-failure baseline.
- (1) gen1 "needed" = 2,357,198,848 experts + 3,768,582,144 = `workspace_bytes()` (own row on fresh pages, recovery
  :880-883; execution_state.py:177) = 6,125,780,992 exactly. Nothing else; alloc-unit rounding is 14.7 MB.
- Release (RFM:439-535): target = startup - backed, 1 GiB per step, but `fit_kv_cache` grows only into memory
  free beyond F0 (`shortfall`, RFM:103-116). A short pool stays "owed" and polls once a second for +half a row
  (RFM:482-492, 531-534). The design calls this "capped by the memory actually free".
- (2) gen2 grew 0 although 2.36 GB of spare slots were freed. Identity free+quota+backed: before gen1, 141.28 GB;
  1 s after gen1, 132.38 GB (free 78.82, from the logged 6.18 GB short); at gen3, the "owed" 8.66 GB. Replacing
  W0 with W1 should net 0, so ~8.9 GB went missing at gen1. Releasing 2.36 GB cannot cover it, so the release grows 0.
- (3) Old rows: remap releases this rank's handles at once (membership_mnnvl_memory.py:159-177;
  mnnvl_memory.py:972-993). The pages free when the last importer, the killed process, ends. That works at later
  crashes: gen3 and gen7 return one row (3.76 / 3.89 GB) within 3 s. At gen1 in bad runs nothing returns in 4 min,
  even after the replacement started on the same GPU, which means the predecessor had ended. So it is not just
  "the excluded process still maps W0": the hold is ~2.3 rows, persists, and is unattributed.
  The host-exchange scratch row (`absent_rows_on_scratch`, mnnvl_host_exchange.py:67) is host-side only.
- (4) No ratchet: the loss is one-time. Bad runs stay at 8.9 / 8.66 / 8.83 GB over gens 1-8; good runs at 1.24 GB
  over 16 gens. DESIGN.md:530 ("repeated failures do not ratchet it down") holds. The rejoin-returns-memory intent
  (RFM:17-20; FT dev guide 225-227) fails. Owed bytes come out of the pool at the next shrink (gen3: 8.66 GB),
  so free memory stays at F0 and nothing OOMs.
Generality (survivor first incarnations; final = quota at log end; bad/good is nondeterministic, same injections)
| model | mode | jobs | startup GB | final GB | % kept mean (min) |
|---|---|---|---|---|---|
| R1 | offline | 9551777 / 9554905 / 9554909* | 57.34 | 48.7 / 48.9 / 48.7 | 85.0 / 85.3 / 85.0 (83.6) |
| R1 | offline | 9551781 | 57.34 | 56.0 | 97.7 (97.5) |
| R1 | none | 9554907 / 9556161 | 58.85 | 50.5 / 51.4 | 85.8 / 87.3 (85.1) |
| R1 | none | 9551779 / 9553669 | 58.85 | 57.6 / 57.7 | 97.9 / 98.0 (97.7) |
| R1 | online | 9556124 / 9557542 | 57.28 | 50.1 / 49.9 | 87.5 / 87.2 (85.6) |
| R1 | online | 9555541 / 9556942 | 57.28 | 56.2 / 56.0 | 98.1 / 97.8 (97.6) |
| M3.1 | none/offline/online | 9551776/78/80/82, 9554906/08, 9556162/678, 9557846, 9560035 | 61.6-64.5 | = startup | 100.0 (99.9) |
(*9554909 ran f38a8d59ff.) In the same runs, M3.1's 3.23 GB rows return within 1 s with 0 short; the leak is R1-specific.
Throughput impact: none at 32-128 req/GPU. Worst case per GPU: 128 x 2304 tokens x 35,136 B (MLA 576 x 61 layers,
fp8 KV) = 10.4 GB. The lowest quota seen (34.8 GB, during a node loss) and the lowest final (~48 GB) are 3-5x that.
Every restore line in every job logs 0 requests preempted, and max_batch_size 128 binds first. Only prefix-reuse
capacity shrinks. It does cut headroom for longer max_seq_len, and it falsifies any "quota fully restored" claim.
Smallest principled fix: attribute before fixing (one probe, no redesign). On one R1 survivor, log
`mem_get_info`, `memory_allocated`/`reserved` and per-pid used memory before and after the gen1 remap and the
restore, and after the predecessor exits. If the hold is pages of the startup row still referenced by this process
(an exported or duplicated POSIX-fd/fabric handle left open), close every reference to replaced pages at remap,
next to `cuMemRelease`. If it is a live allocation from the R1 restore path (the ~1.2 GB common part), free it
when the restore ends. Keep the "capped by free memory" accounting: it is what turned the leak into a quota gap
instead of an OOM.
