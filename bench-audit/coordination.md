# What "coordination" is (final build 79dc3673bb, 32 req/GPU)
Sources: TransactionSummary (detected/began/ready/ended, ms), "restored membership generation" lines, the metrics iteration lines, and readout-<job>.csv (kill_unix, first chunk after commit). Scripts: `coordination_split.py` writes `coordination_split.csv` (chart 1, 12 cells), and `coordination_rejoin.py` writes `coordination_rejoin.csv` (chart 2, 24 rows). Every split sums to the chart value to within 1 ms.

**Speaker sentence.** Coordination is mostly the first step after COMMIT, which recomputes every survivor's interrupted requests (0.32-0.45 s). The rest is noticing the failure and stopping every survivor's in-flight step: about 0.01-0.17 s for a crash, and up to 0.56 s when a node's four processes exit one after another. On R1 there is also a host-side placement plan of about 0.1-0.3 s.

## Chart 1 timelines (seconds from SIGKILL)
- R1 crash, EPLB off, 9551779 fault 0, rank 4: detected and PROPOSE at +0.007. All survivors READY at +0.152. All 15 ranks finish their restores within 11 ms of each other (1234-1245 ms), because the restores are paced by collectives. COMMIT at +1.517 and first token at +1.891. The interrupted step (iter 9223) logs 2071 ms. The first step after COMMIT (iter 9224, 32 requests on rank 0) takes 428 ms and the next takes 92 ms; steady state is 15 ms.
- R1 node loss, EPLB off, 9551779 fault 1, ranks 12-15: detected at +0.008. Four PROPOSEs follow (generations 10-13), one per process whose socket closes, and each supersedes the previous one. READY at +0.039, restore on rank 3 takes 2.414 s, COMMIT at +2.614, first token at +2.987. After COMMIT the steps take 528 ms, then 472 ms.
- The instrumented build (9511334, R1 crash) shows the parts that the final logs merge. Each survivor's own PROPOSE-to-READY is 130-141 ms, so barrier 1 is the time to drop the in-flight step, not message passing. Setting up fresh host-collective segments after INSTALL takes 54 ms. COMMIT arrives ≤1 ms after the last INSTALLED. The first sampled step comes 334 ms after COMMIT.

## Chart 1 coordination, decomposed (s)
| cell | detect + stop (kill→READY) | plan + hand-off | of which plan | recompute (COMMIT→first token) | coordination |
|---|---|---|---|---|---|
| R1 off crash / node | .15 / .04 | .36 / .47 | .24 / .31 | .37 / .37 | .89 / .88 |
| R1 offline crash / node | .01 / .56 | .23 / .39 | .14 / .30 | .32 / .36 | .56 / 1.31 |
| R1 online crash / node | .17 / .04 | .24 / .38 | .13 / .23 | .45 / .45 | .85 / .87 |
| M3 off crash / node | .01 / .03 | .13 / .16 | .05 / .09 | .40 / .39 | .54 / .57 |
| M3 offline crash / node | .14 / .56 | .18 / .13 | .05 / .09 | .41 / .39 | .74 / 1.08 |
| M3 online crash / node | .07 / .20 | .07 / .14 | .04 / .07 | .35 / .36 | .49 / .70 |

Method:
- Detect + stop is ready_unix_ms minus kill_unix. Detection itself is 1-23 ms in 10 of the 12 cells, and 61 ms and 104 ms in the two offline node cells.
- Plan is the slowest survivor's logged restore total minus its KV shrink, remap, back and load phases. That remainder is the untimed placement plan plus the release wait, install and rearm; the instrumented build measured the plan alone at 136-138 ms on R1.
- Hand-off is (ended − ready) − restore total, plus prepare and request gather (2-13 ms). It covers INSTALL, the fresh host-collective segments and the INSTALLED→COMMIT message.

**Recompute dominates in 9 of the 12 cells.** It is about 0.4 s in every cell and does not depend on the fault kind or the EPLB mode. Every survivor's step is interrupted, so every survivor recomputes all of its own requests: 32 requests × (1024 prompt tokens + their output so far). That makes the first step a full-batch prefill. At 2048 req/GPU it grows to about 1.4 s (DIGEST).

The 0.5-0.56 s outliers (both offline node cells) come from the staggered exit of the node's four processes: four PROPOSEs over about 0.5 s in 9551781, generations 19-22.

**No "waiting for the slowest rank" segment exists.** The ranks end their restores together, and ranks that load nothing spend that time waiting inside their own "load" phase (rank 0: load 644 ms, 0 experts). That wait sits in the charted phases, not in coordination.

## Chart 2 rejoin pause (PROPOSE→COMMIT, slowest rank; ms, mean of the two rows = the chart's median)
- R1 crash, EPLB off, 371 ms: barrier 1 is 18, the request gather is 170, the placement plan is 128, hand-off is 42, KV is 10 and the weight copies are 4. The request gather is the survivors waiting for the joiner to reach the resume iteration. The instrumented build split this wait into run to resume iteration (92-145), admission epoch (16) and the gather itself (27-43), and the totals match.
- R1 node loss, EPLB online, 1429 ms: barrier 1 is 56, prepare is 29, the gather is 71, the plan is 508 (online EPLB's larger placement plan), hand-off is 300, KV is 63 and the weight copies are 404. In the instrumented build, a node's host-exchange install alone took 158-165 ms.
- From the instrumented build's commit 9cb74b9f60 to 79dc3673bb (a rebased equivalent, not an ancestor), the code changes are:
  - the timing instrumentation is removed (`rank_failure_recovery.py` loses 41 lines; prepare now absorbs device sync and admission epoch; plan, release wait and workspace-rows check are no longer timed);
  - HostExchange writes its wake word atomically;
  - an error message changes;
  - an unrelated MLA kernel fix lands.

  None of this changes the protocol, so the instrumented composition carries over to the final build.

## Recommendation
- Chart 1: replace "Coordination" with three measured parts: "Detect and stop" (0.01-0.56 s), "Placement plan and hand-off" (0.07-0.47 s) and "Recompute after commit" (0.32-0.45 s), using the table above. Together they explain every bar, including the two 1.1-1.3 s offline node outliers.
- Chart 2: split coordination into "Wait for the joiner" (barrier 1 + prepare + gather; 189 / 156 ms for the two bars), "Placement plan" (128 / 508) and "Hand-off" (42 / 300).
