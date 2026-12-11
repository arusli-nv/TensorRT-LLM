# Why DeepSeek-R1's weight copies take 2.3 s after a node-process loss with online EPLB (Dec 4 09:14 PT, worker r103)

Read-only analysis; no job run. Source: each survivor's "restored membership generation" line (phase `load`), from
`grep -rh "restored membership generation" logs/opt2-matrix-<job>/r1_*` tabulated by node and local GPU.

## Per-survivor `load` ms (n<node>g<local GPU>; each survivor loads 7.6 to 8.1 GB)

| fault (job, generation, node lost) | first token | node 0 | node 1 | node 2 | node 3 |
|---|---|---|---|---|---|
| 9555541 gen 8, node 3 | 4.224 s | 784 865 1100 1032 | 799 752 1010 1006 | **1761 1768 2294 2298** | lost |
| 9555541 gen 13, node 1 | 3.056 s | 729 791 1083 1017 | lost | 790 796 1028 1032 | 724 726 1048 977 |
| 9588754 gen 5, node 2 | 4.341 s | 787 742 1101 1088 | 753 814 1079 1066 | lost | **1897 1881 2131 2037** |

For contrast, with EPLB off (9551779 gens 8 and 13) and offline (9551781 gens 22 and 27), a node-process loss gives
0.60 to 0.92 s, and the four GPUs of a node stay within about 3% of each other.

## Findings (verified)
- The 2.3 s is the slowest survivor's `load`, not the bytes: every survivor loads about 8 GB.
- In two of the three faults, all four survivors on one node took 1.76 to 2.30 s while the other eight took 0.74
  to 1.10 s. Both times that node paired with the lost one (node 2 when node 3 was lost, node 3 when node 2 was);
  with only two cases this may be chance. The third fault had no slow node, and its slowest copy was 1.08 s.
- With online EPLB only, local GPUs 2 and 3 take longer than GPUs 0 and 1 on every node: about a third longer on
  the nodes without the slowdown (1.05 against 0.77 s on average over 14 survivors each).
- Code at 79dc3673bb: with online EPLB each survivor loads its experts from its own node's host weights in
  /dev/shm (`tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py:17-21`). The `load` phase spans page-locking
  the source ranges (`cudaHostRegister`), staging through the all-to-all workspace, the local copies and a stream
  synchronize (`:959-964`). Each local rank loads and shares a contiguous quarter of the node's host weights in its
  own segment (`moe_load_balancer.py:116-127`, `rank_expert_ids`).

## Hypotheses (inferred, not verified)
- GPUs 2 and 3: the host weight pages sit mostly in the first Grace CPU's memory, so the GPUs attached to the
  second CPU read across sockets. Check: `/proc/<pid>/numa_maps` of the /dev/shm segments on one node.
- The slow node: page-locking contends there (four processes lock overlapping ranges of the same segments), or
  part of its pages were not resident. Decisive probe: split `load` into lock and copy times in the restore line
  and rerun one online node-process loss (one 4-node job; needs a code change and GPU time, so it waits for the
  lead and the user).
