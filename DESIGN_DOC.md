# Wide-EP fault tolerance in TensorRT-LLM

[Wide expert parallelism (Wide-EP)](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.html) serves a large Mixture-of-Experts (MoE) model across dozens of GPUs as one instance. It combines data-parallel attention, custom all-to-all kernels over GB200 multi-node NVLink (MNNVL), and an expert-parallel load balancer (EPLB) that places and replicates hot experts, either from offline statistics or online while serving. Each GPU holds fewer experts, which frees GPU HBM for larger batches and cuts the weights read per decode step.

But the GPUs depend on each other. Every MoE layer exchanges tokens across all ranks, so one crashed or hung process stalls the whole instance. Recovery today is a full restart. It takes minutes, drops every in-flight request, and happens more often the wider the deployment.

Wide-EP fault tolerance in TensorRT-LLM keeps a large MoE deployment serving through process failures. Surviving GPUs take over the lost experts and resume in seconds, where a full restart takes minutes. The failed rank restarts off the serving path and rejoins, bringing the deployment back to every GPU. A healthy cluster keeps no standby expert weights in GPU HBM.

## Why one failure stops Wide-EP

Consider an 8-expert MoE model on four GPUs with DEP4, meaning data-parallel attention and expert-parallel MoE, with one rank per GPU. Each GPU runs attention on its own requests, then exchanges tokens over NVLink all-to-all to reach the experts it needs. When GPU 2 crashes, experts E4 and E5 are lost and every peer stalls in the all-to-all.

To keep serving, the survivors must take over E4 and E5. In our design, each GPU keeps a few spare expert slots, and survivors load E4 and E5 there and continue without GPU 2 (Figure 1). GPU 2 relaunches in the background and rejoins once ready.

![Wide-EP execution under GPU failure](figures/fig01_architecture.png)

*Figure 1. Four GPUs (DEP4) after the process on GPU 2 crashes. Survivors skip GPU 2 in scheduling and the all-to-all, take over E4 and E5, and keep replaying the same captured CUDA graphs.*

![Throughput through rank crashes versus a full restart](figures/fig02_hero.png)

*Figure 2. Output throughput through rank crashes. Fault-tolerant TensorRT-LLM dips for seconds at each of its two crashes, a minute apart, while default TensorRT-LLM serves nothing until its full restart ends. DeepSeek-R1 on 16 GPUs.*

When one peer stops, default Wide-EP breaks in several ways.

- Collectives block. MPI, NCCL, and Gloo wait on the dead peer, and admitting a replacement means rebuilding the communicator.
- Heartbeats evict the wrong ranks. A hung peer closes no socket, and the peers blocked on it look hung too.
- CUDA graphs break. Loading experts into new GPU HBM buffers invalidates the captured graphs, and the system cannot serve until it recaptures them.
- Late writes corrupt memory. A hung rank that wakes up still holds NVLink handles to receive buffers the survivors reuse.
- Rejoin stalls everyone. A replacement rank runs cluster-wide startup collectives that would pause live decoding.

The design rests on three ideas.

1. Ranks coordinate without a shared communicator, so failover and rejoin never wait on a dead peer, and a hang is attributed to the rank that caused it.
2. CUDA graphs stay frozen while the memory behind them moves, so survivors fail over and serve degraded with the graphs they captured while healthy.
3. A replacement restarts off the serving path and rejoins at a step boundary, so survivors keep serving until it is ready.

## Idea 1. Coordination without a shared communicator

Every rank runs in its own 1-rank MPI world, and a separate process, the authority, owns cluster membership. Host collectives go through `HostExchange`, a new transport that stops waiting on a peer once the authority removes it. Each rank owns one segment of host RAM, with one row per sender. A sender's GPU copy engines write its row into every live peer's segment over NVLink (Figure 3).

![Per-rank host RAM segments](figures/fig03a_host_exchange_mech.png)

*Figure 3. Each rank reads only its own host RAM and waits only on the ranks the authority lists, so Rank 2's row stays empty and nobody waits on it.*

Each 8-byte packet in a row carries the round's 32-bit epoch beside its data. A packet with the current epoch is fresh, so a reader needs no separate ready flag, but only if the copy engine writes each packet in one transaction. CUDA does not document single-transaction writes, so we stress-tested them on GB200 and saw no torn packet.

A thread on each rank receives every membership update from the authority and stops the step in flight. Recovery then installs that same membership as both the ranks `HostExchange` waits on and the GPU rank mask the all-to-all reads (Figure 6).

### Coordinating failover

The authority runs on the CPU and tags each failover with an increasing generation number, so a second fault starts a newer generation instead of contending for a lock. A per-node supervisor relaunches each evicted rank on the same GPU.

Failover crosses two barriers at the authority (Figure 4, top).

1. Survivors abort the stuck all-to-all, discard the partial step, and wait until every survivor is paused.
2. Survivors plan the same expert-to-slot layout. Before writing any slot, the survivors gather every plan's digest, and each checks that its own matches the lowest active rank's. Each survivor then borrows KV pages, remaps the all-to-all buffer, restores the lost experts, and rewrites its GPU tables. Once all report success, the authority releases them into the same CUDA graph.

![Failover and rejoin through the authority's two barriers](figures/fig04_recovery_protocol.png)

*Figure 4. Failover (top) and rejoin (bottom) over time. A failure or a Ready report starts the same two barriers at the authority.*

In-flight requests recover through TensorRT-LLM's KV recompute path, and no streamed token is sent twice.

| Request at failure | Recovery |
|---|---|
| On a surviving rank | Recomputed on the same rank |
| On the lost rank, nothing streamed yet | Rerun on a survivor from the prompt that the frontend on rank 0 still holds |
| On the lost rank, tokens already streamed, one plain sequence | Resumed on a survivor from the prompt plus the streamed tokens |
| On the lost rank, tokens already streamed, any other request | A retryable error, since the prompt and streamed tokens do not hold a grammar's state, a logits processor's state, or multimodal input |

### Finding a hung rank

A crash closes the rank's TCP connection to the authority, and the authority notices at once. A hang closes nothing, so each rank's host thread also reports which peers it waits on and a progress counter. The authority builds a wait-for graph (Figure 5) and evicts a rank only when all three conditions hold.

1. At least one peer waits on it.
2. It waits on nobody, or only on ranks in a wait cycle with it.
3. Its progress counter stays flat for 60 s.

A rank whose node supervisor reports its hang detector paused, as when rank 0 waits for requests, is never evicted as hung, so a deadlock inside such a call goes undetected.

![Wait-for graph hang attribution](figures/fig05_hang_chain.png)

*Figure 5. A wait-for graph across eight ranks with Rank 7 hung. Every arrow points to the rank a peer waits on.*

The peers stalled behind the hung rank fail rule 2, since each waits on a rank outside any wait cycle with it, so only the rank at the end of the chain is evicted.

A shorter window would catch a hang sooner but evict healthy ranks during Python GIL stalls, so the 60 s window is sized to outlast them, at the price of a minute of downtime per hang.

## Idea 2. Frozen CUDA graphs over moving memory

A captured CUDA graph never changes, so everything failover changes lives at fixed addresses the graph already reads (Figure 6). In GPU HBM, a slot table maps each expert to the slot that serves it, so E4 and E5 move to slots 2 and 5, the spare slots on GPU 0 and GPU 1. A rank mask skips dead peers in the all-to-all. In pinned host RAM, an abort flag lets a blocked all-to-all exit without a CUDA error.

![GPU data plane reading fixed-address tables](figures/fig03b_gpu_tables.png)

*Figure 6. Failover rewrites only the highlighted cells.*

### Spare slots on borrowed KV pages

CUDA virtual memory management (VMM) lets survivors add expert weights with no standby copies in GPU HBM and no new graph addresses. At startup, each GPU reserves virtual address ranges for enough spare expert slots to take its share of one lost node's experts. It maps them all to a few shared scratch tiles that serve no expert, at most 42 MiB per GPU however many slots it reserves, and captures its CUDA graphs against those fixed addresses. On failover, each survivor shrinks its KV cache by the bytes the lost experts and the remapped all-to-all buffer need, recomputing its newest requests later if the pages in use don't fit, maps the freed physical pages behind its spare slots, and loads the lost experts (Figure 7).

Reserving GPU HBM for the spare slots instead would skip the shrink, but it would cost that memory every healthy hour, while borrowed pages cost only a smaller batch while degraded.

![Demand-paged spare slots via CUDA VMM](figures/fig06_vmm_lifecycle.png)

*Figure 7. A GPU's spare slots while healthy and during failover, at the same virtual addresses.*

Restored weights come from host RAM, which costs no GPU HBM while healthy and reads far faster than local NVMe or a checkpoint store. The node that holds a copy reads it over Grace C2C and forwards it over NVLink to the survivors that need it. Online EPLB already keeps a host-RAM copy of every expert.

With EPLB off or offline, a full copy on every node would let each GPU restore its own share but cost the most host RAM, so each node instead keeps a backup of the next node's experts, forming a ring. The ring costs each node about one node's share of the experts, so on N nodes it takes about 1/N of the host RAM a full copy per node would.

In a node-process loss, every rank process on one node dies at once while the node's supervisor survives. The ring's backup node then becomes the bottleneck. When Node 1 is lost, Node 0 holds the only host-RAM copy of its experts and must feed every survivor that takes them over (Figure 8).

![Ring host-RAM backup](figures/fig07_ring_backup.png)

*Figure 8. After Node 1 fails, Node 0 restores E3 over C2C and sends E4 and E5 over NVLink to Nodes 2 and 3.*

### Isolating late NVLink writes

A rank evicted for a hang can wake up and write into the all-to-all receive buffer through its old NVLink handle. The buffer's per-sender slices move with each step's largest per-rank batch, so a write at the old offset can hit another rank's live tokens if the survivors reuse the same physical pages (Figure 9).

![A late write at the old offset lands on Rank 1's rows](figures/fig08_fencing_buffer.png)

*Figure 9. Each slice holds the tokens one rank sent. Rank 2's late write uses its old offset, which in the next step falls on Rank 1's last two rows.*

Survivors make such writes harmless by remapping the all-to-all and `HostExchange` memory at every membership change, failover or rejoin, because they cannot tell a dead rank from one that may wake. Remapping gives the survivors fresh pages behind the same virtual buffer, with handles exported only to live peers, so the old handle points at memory nobody reads. The old pages stay allocated until the evicted process lets go of them, so they never return to the KV cache while that process can still write.

## Idea 3. Off-path restart and rejoin

A replacement takes minutes to start, so it starts off the serving path. Survivors pause only at the step where it joins.

### Replaying startup from a log

Startup runs cluster-wide collectives that size the KV cache, align clocks, and split communicators. Running them live with a replacement would stall every surviving GPU for minutes.

Instead, rank 0 records the result of every startup collective during the initial launch, tagged with a hash of the TensorRT-LLM version and the checkpoint's model config. After the supervisor relaunches an evicted rank, its replacement verifies the hash and loads weights. It then keeps its predecessor's KV cache size and captures graphs, taking each recorded collective's result from the log (Figure 10). A hash mismatch, an input that does not match its predecessor's, or a collective the log does not hold stops the replacement instead of retrying.

The log sits below the model layer, so replay needs no per-model code. Survivors never recapture CUDA graphs; the replacement captures its own during startup, off the serving path. Memory handles are not replayed: the all-to-all buffers and `HostExchange` segments are mapped live when the rejoin installs the new membership.

![Deterministic startup record and replay](figures/fig09_offpath_replay.png)

*Figure 10. Survivors keep serving while the replacement replays startup from the log, then rejoins at a step boundary.*

### Rejoining at a step boundary

Rejoin crosses the same two barriers as failover, at a step boundary and without aborting a step (Figure 4, bottom). The replacement reports ready once its startup ends, and every rank, the replacement included, compares its placement digest before any expert moves. A replacement whose placement does not match is turned away, and a survivor whose placement does not match stops the deployment rather than serve the wrong experts.

After serving resumes, the survivors release their emptied spare slots in the background, and at later step boundaries the KV cache grows back as far as free memory allows. The deployment is then back to healthy serving on every rank, ready for the next failure.

## Evaluation

While healthy, fault-tolerant TensorRT-LLM costs 0 to 1.8% of throughput against default TensorRT-LLM on the same all-to-all path, and up to 3.8% against default out of the box. It fails over from a crash in seconds, keeps most of its throughput while degraded, and pauses for a second or two when the replacement rejoins.

We served DeepSeek-R1-0528 with MTP and MiniMax-M3.1-Flash with DSpark speculative decoding, both with NVFP4 experts on 16 GB200 GPUs (DEP16) and 1,024 input and 1,024 output tokens per request. EPLB ran off (one slot per expert, never rebalanced), offline, and online. We injected rank crashes with `SIGKILL`, hangs with `SIGSTOP`, and node-process losses. We compared healthy performance against default TensorRT-LLM on the same nodes, and compared failure recovery against a full restart with fault tolerance off.

- Each failover and rejoin bar is a median of three failures. Each full restart in Figure 11 is a median of three, with every cache on each node's local disk, and Figure 2's is a single run.
- Figure 2 ran fault-tolerant and default TensorRT-LLM one after the other on the same nodes with the same requests, one run each, and the fault-tolerant run lost a second rank a minute after the first.
- Degraded and post-rejoin throughput are means of two failures, against healthy throughput on the same nodes.
- The healthy cost runs default TensorRT-LLM on fault tolerance's all-to-all path, default out of the box, and fault-tolerant TensorRT-LLM back to back on the same nodes with EPLB off, then again in reverse order, to reduce run-order drift. Each value is the mean of four such pairs, two on each of two sets of nodes.
- The healthy cost per EPLB mode runs default TensorRT-LLM on fault tolerance's all-to-all path and fault-tolerant TensorRT-LLM the same way. Each value is the mean of eight such pairs, except MiniMax-M3.1-Flash with offline EPLB, a mean of six.
- The two healthy-cost tables come from separate runs. With EPLB off at 128 requests per GPU they differ by 1.6 points on MiniMax-M3.1-Flash. A stall of 0.5 to 1 second in the first prefill burst of some runs explains the gap. It hit the fault-tolerant runs behind the first table and the default runs behind the second. Over the steady decoding that follows, every one of these runs puts fault tolerance 0.3 to 0.5% slower.
- Figure 2, the failover and rejoin phase breakdowns, and both healthy-cost tables ran on the final build. The degraded-serving sweep, the long run, and accuracy ran on development builds.
- A separate test polled 166 billion `HostExchange` packets, 94 billion of them across nodes, and saw no torn packet.

### Healthy cost

On the same all-to-all path as default TensorRT-LLM, fault tolerance costs 0 to 1.8% of throughput while healthy, at every load and EPLB mode we measured. Against default out of the box, MiniMax-M3.1-Flash pays more at low load. With a BF16 combine, default TensorRT-LLM uses a faster all-to-all mode for small decode steps, and fault tolerance turns it off because that mode cannot yet apply the rank mask. That mode makes MiniMax-M3.1-Flash's default about 2.5% faster at 4 requests per GPU. Our DeepSeek-R1 deployment uses a low-precision combine, which that mode does not support, so its default already takes the same path.

| Model | Requests per GPU | Against default on the same path | Against default out of the box |
|---|---|---|---|
| DeepSeek-R1 | 4 | −1.6% | −1.3% |
| DeepSeek-R1 | 128 | −0.4% | 0.0% |
| MiniMax-M3.1-Flash | 4 | −1.3% | −3.8% |
| MiniMax-M3.1-Flash | 128 | −1.4% | −1.0% |

Each step pays for three things. Routing goes through the EPLB slot table, which fault tolerance needs even with EPLB off. The all-to-all loads the rank mask. And a check confirms that no abort cut the step's all-to-all short.

In the table below, a negative value means fault-tolerant TensorRT-LLM is slower than default TensorRT-LLM on the same all-to-all path. Where fault tolerance measured faster, we count that as no cost rather than a gain.

| Model | EPLB | Throughput at 32 requests per GPU | Throughput at 128 requests per GPU |
|---|---|---|---|
| DeepSeek-R1 | Off | −1.3% | −0.1% |
| DeepSeek-R1 | Offline | −0.6% | −0.2% |
| DeepSeek-R1 | Online | −1.8% | −1.3% |
| MiniMax-M3.1-Flash | Off | 0.0% | +0.2% |
| MiniMax-M3.1-Flash | Offline | −0.7% | −0.2% |
| MiniMax-M3.1-Flash | Online | +0.5% | −0.6% |

### Failover

Rank crashes and node-process losses recover in seconds on both models, with medians of 1.6 to 3.0 s from the fault to the first streamed token with EPLB off, where a full restart takes about 4 minutes on either model (Figure 11). In two separate probes with four MiniMax-M3.1-Flash crashes on the final build, streaming resumed 1.4 to 1.9 s after each kill, then paused once more for about half a second; no kernel compiled in that window, and we have not found why. A replacement skips the restart's first warmup pass, which sizes the KV cache, because it replays the recorded KV cache size. A hang adds its 60 s detection window before the same failover, so its first token comes about 62 s after the fault.

Across 38 failures, 19,275 requests were streaming at the fault and every one finished; none of the 283,648 requests failed, while the default restart in Figure 2 failed 24% of that run's requests, as it did in a second pair on other nodes.

![Recovery time versus full restart](figures/fig10_recovery_vs_restart.png)

*Figure 11. Time from the injected fault to the first streamed token after a rank crash and a node-process loss, beside the replacement's off-path startup and a full restart with fault tolerance off. Both models on 16 GPUs with EPLB off.*

Each of the four phases before the commit takes at most 1.1 s, except the weight copies after a DeepSeek-R1 node-process loss with online EPLB, 2.3 s (Figure 12). A node-process loss backs four times as many experts yet adds at most 0.6 s of backing, because each tensor's spare slots are backed by one allocation.

Copy bandwidth does not set the failover time. The weight copies run far below NVLink speed, and we have not yet split where their time goes. Around them, backing the spare slots tensor by tensor takes 0.2 to 0.8 s on the slowest survivor, the barrier that shrinks and remaps the KV cache 0.2 to 0.9 s, and the agreement and the recompute after the commit 0.5 to 1.5 s together.

![Failover phase breakdown](figures/fig11_failover_phases.png)

*Figure 12. Each bar splits the median of three failovers into its four phases and the recompute after the commit, on the slowest survivor that restores experts, per failure kind and EPLB mode, ending at the first token after the failure. Both models on 16 GPUs.*

With EPLB off or offline, DeepSeek-R1's ring backup takes about 92 GiB of `/dev/shm` per node, a tenth of a node's 920 GiB. Online EPLB keeps every expert on every node, about 366 GiB per node.

### Degraded serving

With a quarter of its GPUs gone, the cluster still serves over 80% of its healthy throughput (Figure 13). This sweep keeps 512 requests in flight with offline EPLB, 32 per GPU while healthy, which is below saturation. Survivors absorb the extra requests in larger batches, so throughput mostly falls slower than the GPU count.

MiniMax-M3.1-Flash loses more at one lost rank than its batch growth predicts, likely because each survivor's batch, now about 35 requests, pads up to the next captured CUDA graph size of 40.

![Degraded throughput versus ranks lost](figures/fig_degraded_sweep.png)

*Figure 13. Throughput while degraded, as a share of healthy throughput, for one to four lost ranks, beside the share of GPUs that survive. Both models on 16 GPUs.*

### Rejoin and recovery

A replacement starts in three and a half to six minutes, off the serving path, mostly loading weights and capturing CUDA graphs (Figure 11). On DeepSeek-R1, fault-tolerant startup loads weights about twice as slowly as default TensorRT-LLM even after default launches warm the page cache on the same nodes, so a cold read does not explain the gap. In that paired probe, rank 5 and its replacement each spent about 80 s populating weights, against about 30 s for default, even though the replacement reattached its existing host copies and spent no time on checkpoint finalization. The cause remains open. A replacement skips the warmup pass that a full restart runs to size the KV cache, since it replays the recorded size. The rejoin itself pauses serving for under 1.5 s (Figure 14), though clients can see output gaps a few tenths of a second longer. With EPLB off or offline, the placement is fixed, so the replacement already loaded its experts during startup and the pause is mostly coordination. Online EPLB keeps the survivors' placement from degraded serving, which no longer matches the startup placement the replacement loaded. The rejoin therefore plans the replacement's slots around the survivors' placement and copies the experts that differ.

![Rejoin pause phases](figures/fig_rejoin_phases.png)

*Figure 14. Each bar splits the serving pause at rejoin into its phases on the critical path, after a rank crash or a node-process loss, for each EPLB mode. Both models on 16 GPUs.*

After the rejoin, both models return to full healthy throughput.

In the rejoin pause, coordination stops every rank at a step boundary, maps the new `HostExchange` segments, gathers requests, and runs every rank to the agreed resume step. Output then resumes after a first step of 0.2 to 0.9 s instead of tens of milliseconds, and we have not found why.

### Beyond a single failure

Through five faults in 52 minutes of open-loop traffic at 42 req/s, the cluster never restarted, and all but 0.2% of requests completed, the rest getting a retryable error (Figure 15). We served DeepSeek-R1 and injected three crashes, one hang, and one node-process loss.

![Open-loop multi-fault timeline](figures/fig13_openloop_timeline.png)

*Figure 15. Output throughput over the 52-minute run, with each injected fault marked. The shaded band is the hang's 60 s detection window, and the dashed line is the run's median throughput. DeepSeek-R1 on 16 GPUs.*

In two more DeepSeek-R1 runs on different nodes, we crashed three ranks a minute apart under open-loop traffic, each while the earlier replacements were still starting. Each crash got its own failover, and output resumed about 2 seconds after each one. Each replacement rejoined in its own admission with a pause of about a third of a second, and both runs completed every request.

If a rank fails during a failover or a rejoin, the authority drops the change in progress and proposes a newer one without the failed rank, so recovery never waits on the second fault. Replacements still starting are unaffected, and one that fails while joining is left out. On one node of 4 GPUs, tests crash a second rank while a replacement is admitted and while the survivors install it, and unit tests cover a fault in each phase of a recovery.

A second failure before the rejoin is recovered only while the spare slots and host copies still cover every lost expert. The spare slots hold one lost node's experts, so a second node-process loss stops the deployment. With EPLB off or offline, a node-process loss also takes that node's backup of the next node's experts, so a failure on the next node before the lost node rejoins stops it too.

### Accuracy

Fault tolerance has no measurable effect on GSM8K accuracy. The mean differences range from a 0.2-point drop to a 0.1-point gain, for a healthy fault-tolerant cluster against default TensorRT-LLM and for degraded and rejoined clusters against the healthy one (Figure 16).

![GSM8K accuracy](figures/fig17_accuracy_ni.png)

*Figure 16. Accuracy difference for each comparison over all 1,319 GSM8K questions, with its confidence interval. Zero means no change.*

## Related work

vLLM and SGLang have similar work on elastic expert parallelism, and the three designs share most of their shape. Each removes a failed rank, keeps the survivors' CUDA graphs, and serves on with the experts spread over fewer GPUs.

| | [vLLM Elastic EP](https://vllm.ai/blog/2026-10-19-elastic-ep-near-zero-downtime) | [SGLang + Mooncake](https://www.lmsys.org/blog/2026-03-25-eep-partial-failure-tolerance/) | This work |
|---|---|---|---|
| Lost experts from | Redundant slots, reload from disk | Redundant slots, host-RAM backup | Host-RAM copy |
| Healthy GPU HBM cost | Redundant slots | Redundant slots | No standby experts |
| Detection | Per-peer timeout | Per-peer timeout | Wait-for graph |
| Recovery driven by | External orchestrator | Engine | Engine and authority |
| Rejoin | Planned scale-up only | After a manual relaunch | Automatic for a lost rank, at a step boundary |
| Resizes on request | Up and down | Up and down | No |

Each choice has a real upside. Redundant slots also balance hot experts while healthy, so their GPU HBM is not idle. A per-peer timeout catches a hang within seconds, where our wait-for graph waits a minute, but a timeout can evict a peer that is only stalled. An external orchestrator keeps the engine simpler and fits deployments that already run one. And vLLM and SGLang can grow and shrink a deployment on request, so an orchestrator can follow load, while our design keeps a fixed size.

Sources: vLLM [May 2026](https://vllm.ai/blog/2026-05-14-elastic-expert-parallelism), [October 2026](https://vllm.ai/blog/2026-10-19-elastic-ep-near-zero-downtime), and [PR #46370](https://github.com/vllm-project/vllm/pull/46370); SGLang [March 2026](https://www.lmsys.org/blog/2026-03-25-eep-partial-failure-tolerance/), [PR #15771](https://github.com/sgl-project/sglang/pull/15771), [PR #33111](https://github.com/sgl-project/sglang/pull/33111), and [arXiv:2605.10670](https://arxiv.org/abs/2605.10670).

General fault-tolerant runtimes such as Open MPI ULFM, Gloo, and Ray recover from failed processes, but none of them keeps captured CUDA graphs valid or isolates late NVLink writes. ULFM shrinks a job to its survivors, and in our tests with Open MPI 5 it could not admit a restarted process.

## Next steps

### Recovery

- **Faster failover.** Expert backing can overlap with weight copies, a one-step KV rollback can replace recompute, and progress counters outside the Python GIL can shorten the hang window to seconds.
- **Faster rejoin.** With online EPLB, the placement plan can be computed before the rejoin instead of during it, and vectorized instead of the per-expert slot search in Python, which takes up to 0.5 s on DeepSeek-R1.
- **Lower healthy cost.** The faster all-to-all mode for small decode steps needs the rank mask so fault tolerance can keep it on.
- **Back-to-back failures.** With EPLB off or offline, survivors can rebuild a lost node's ring backup on another node while serving degraded, so the next node's experts keep a host copy.
- **No single point of failure.** A restartable frontend and authority would let node 0 fail too.

### Coverage

- **More MoE backends.** The TRTLLM-Gen, DeepGEMM, and MegaMoE compute backends need demand-paged spare slots and autotuning over active experts only. The DeepEP, NVSHMEM, and NCCL communication backends need the rank mask, the abort flag, and a way to cut off a dead peer's writes, such as remapping its buffers or revoking its RDMA keys.
- **Lamport synchronization.** Buffers synchronized by Lamport flags wait forever on a dead peer's flag. They need a local unblock and a reset of the triple buffer on failover.
- **Attention TP.** A lost GPU takes its whole TP group's attention shards with it, so the group must fail and rejoin as a unit. The blocker is the NCCL all-reduce inside the group, which needs an abortable NVLink replacement.
- **General speculative decoding.** Every drafter needs to commit and roll back a step, including separate draft KV caches and external drafters.
- **Hybrid linear-attention and Mamba models.** Recurrent state changes every step, so it must roll back on abort and stay out of the KV pages that survivors lend.
- **Disaggregated serving.** KV transfer setup must route through the same coordination, and its descriptors must stay valid when the KV cache shrinks and point to the replacement after rejoin.

## How to use it

### Prerequisites

- GPU: GB200 NVL72, all ranks in one MNNVL domain.
- OS: Linux on the Grace (aarch64) host.
- Drivers, container, and IMEX: as for [Wide-EP](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/wide_ep/README.md#prerequisites), with an IMEX channel mounted in the container.
- MPI: Open MPI with `mpirun --enable-recovery`.
- GDRCopy: for online EPLB only.
- Model: DeepSeek-V3 and R1, Qwen3-235B-A22B, or MiniMax-M3. We benchmarked DeepSeek-R1 and MiniMax-M3.1-Flash, and CI tests DeepSeek-V3-Lite, Qwen3-235B-A22B, and MiniMax-M3.1-Flash on 4 GPUs.
- Parallelism: attention DP, with tensor and expert parallelism over all ranks.
- Speculative decoding: off, MTP, or a DSpark drafter with its own checkpoint, with a fixed draft length.
- Host RAM: room in `/dev/shm` on every node for the host copies of the experts, about 92 GiB for DeepSeek-R1 on 4 nodes with EPLB off or offline and 366 GiB with online EPLB.
- KV cache: room in each rank's pool for its share of a lost node's experts. With DeepSeek-R1 NVFP4, `num_slots: 256`, and 4 GPUs per node, a multi-node deployment needs at least 4 nodes.
- Slurm: a `--no-requeue` allocation, since Slurm would start a requeued job as a new deployment.

The process of any rank except rank 0 can fail. Losing rank 0, node 0, the authority, or a whole node rather than only its processes ends the deployment.

Startup rejects most unsupported settings, such as FP8 experts, and names the reason. TRTLLM-Gen falls back to Cutlass; DeepGEMM and MegaMoE are rejected.

### Steps

1. Add to your config. The EPLB settings are the usual ones, and spare slots need no setting:

```yaml
enable_wide_ep_fault_tolerance: true
enable_attention_dp: true
enable_chunked_prefill: true    # or max_seq_len <= max_num_tokens
kv_cache_config:
  use_kv_cache_manager_v2: true
moe_config:
  load_balancer:                # required, any EPLB mode
    num_slots: 256              # the expert count or more
    layer_updates_per_iter: 0   # above 0 is online EPLB, which also needs GDRCopy
```

2. On one node, `trtllm-serve` needs no launcher. On several nodes, launch from node 0 with a new secret and a free port outside the ephemeral range. `mpirun` starts one supervisor per node, which launches and relaunches that node's ranks:

```bash
export TLLM_FAULT_TOLERANCE_SHARED_SECRET=$(openssl rand -hex 32)
export TLLM_FAULT_TOLERANCE_RENDEZVOUS=<node 0 hostname>:29600
mpirun --enable-recovery -np <nodes> --map-by ppr:1:node --bind-to none \
  -x TLLM_FAULT_TOLERANCE_SHARED_SECRET -x TLLM_FAULT_TOLERANCE_RENDEZVOUS \
  trtllm-llmapi-launch <command>
```

3. The supervisor relaunches lost ranks automatically, a node-process loss included. If a node's supervisor dies too (every process of a node other than node 0), restart it on that node as a one-task step of the same job and container, with the same settings and the same two variables:

```bash
trtllm-llmapi-launch --rejoin-node <i> --nodes <n> <command>
```

## The code

The feature lands as eight pull requests on the `feat/wide-ep-ft-mvp` branch, in review order:

1. [#22600](https://github.com/NVIDIA/TensorRT-LLM/pull/22600): the `enable_wide_ep_fault_tolerance` setting and the fault-tolerant MoE all-to-all, with its rank mask and abort flag (Idea 2).
2. [#22674](https://github.com/NVIDIA/TensorRT-LLM/pull/22674): unbacked spare expert slots in EPLB and the expert restore into them (Idea 2).
3. [#22675](https://github.com/NVIDIA/TensorRT-LLM/pull/22675): the membership record, the authority process, and the rendezvous store (Idea 1).
4. [#22676](https://github.com/NVIDIA/TensorRT-LLM/pull/22676): MNNVL memory over a changing membership (Ideas 1 and 2).
5. [#22729](https://github.com/NVIDIA/TensorRT-LLM/pull/22729): independent rank startup and the node supervisor (Ideas 1 and 3).
6. [#22730](https://github.com/NVIDIA/TensorRT-LLM/pull/22730): executor failover and rejoin (all three ideas).
7. [#22731](https://github.com/NVIDIA/TensorRT-LLM/pull/22731): serving across a lost rank, multi-node launch, documentation, and end-to-end tests.
8. [#23193](https://github.com/NVIDIA/TensorRT-LLM/pull/23193): MiniMax-M3 and DSpark support, resuming streamed requests on a survivor, and faster expert restore and rejoin.
