"""The talk's slides and speaker notes. Layout lives in build.py; numbers come from DESIGN_DOC.md."""

from build import EXTRA, GRAY

M = "\u2212"


def talk(d):
    d.title(
        "Wide Expert Parallelism\vFault Tolerance in TRT-LLM", "Andrew Rusli",
        "Internship Final Presentation - Dec 7, 2026\nMentor: Chien-Chun Hung\nManager: Patrice Castonguay",
        ["Thanks to Chien-Chun and Patrice for mentoring and steering this project.",
         "It keeps a large MoE deployment serving when one GPU process dies."])

    d.agenda(["Background", "Design", "Results", "Conclusion"],
             ["Four parts, ending with how to turn fault tolerance on."])

    d.section("Background", ["First, the goal, what Phase 1 built, and why Phase 2 is hard."])

    d.statement(
        ["Keep Wide-EP deployments serving through process failures,",
         ("while failed ranks restart in the background and then rejoin the deployment.",
          GRAY)],
        ["Wide-EP, wide expert parallelism, spreads a mixture-of-experts model over dozens of "
         "GPUs. Today one failed GPU process stops them all until a full restart.",
         "A rank is one GPU's serving process, and a node has four. A rank can crash or hang, or "
         "a node can lose all four while the machine stays up.",
         "After a crash, survivors take over the lost experts and serve again in seconds at "
         "reduced capacity. A hang first costs a one-minute detection window.",
         "In the background, a supervisor process on each node restarts the lost ranks on their "
         "own GPUs, and they rejoin, so the deployment is back on every GPU, with no one "
         "stepping in.",
         "Here's the result first.",
         EXTRA,
         "If a node's supervisor dies too, the rest keep serving, and the operator runs one "
         "command, trtllm-llmapi-launch with rejoin-node, to bring that node's ranks back "
         "together.",
         "One flag turns it on, enable_wide_ep_fault_tolerance, and the launcher needs a "
         "shared secret and a rendezvous address on node 0."])

    d.figure(
        None, "fig02_hero_single",
        ["Here's the result first. DeepSeek-R1 serves on 16 GPUs at about 42 requests per "
         "second, and at time zero we kill one rank's process.",
         "Gray is TensorRT-LLM today. One dead rank stops every GPU, so the deployment restarts "
         "and serves nothing for about four minutes while it relaunches, reloads weights, sizes "
         "the KV cache and captures CUDA graphs.",
         "That restart failed 28% of the run's 40,204 requests, those in flight at the kill and "
         "nearly all sent while it was down.",
         "Green is fault tolerance. Serving resumes in seconds as the survivors take over the "
         "lost experts, then holds around 35,000 output tokens per second on 15 of 16 GPUs, "
         "against 41,000 before.",
         "The failed rank restarts off the serving path. Requests keep arriving at the same "
         "rate, so a backlog builds while degraded.",
         "Once the replacement rejoins, throughput surges as the full deployment drains that "
         "backlog, then settles back. Gray has no surge because the restart failed the requests "
         "sent while it was down.",
         EXTRA,
         "Gray is main with fault tolerance off, job 9509779. Its 266 s are 70 s to relaunch, "
         "including 8.7 s until the GPUs were free, 64 s of weights, and 132 s of KV sizing and "
         "graph capture.",
         "Green is the first crash of the 52-minute run on a development build, job 9426291, EPLB "
         "off. The two lines are separate runs at the same load. That run logged no rejoin "
         "time, so REJOIN marks where the surge starts, and 0.2% of its requests got a "
         "retryable error, which the final code no longer gives.",
         "On the final build, a paired run on the same nodes gave the same picture, shown "
         "before the cascading failures: a 3.8 minute restart failing 24% against none."])

    d.figure(
        None, "s_fig01_healthy",
        ["Here's why, in a toy deployment of eight experts on four GPUs. Each GPU runs attention "
         "on its own requests, attention data parallelism, and keeps their KV cache.",
         "Each MoE layer sends a token to a few experts. Follow one on GPU 0 whose router picks "
         "E4.",
         "The all-to-all, every GPU sending to every other, carries it to GPU 2 and back. No GPU "
         "finishes the layer until all four have sent, so they run in lockstep.",
         "EPLB, the expert load balancer, places experts and replicates busy ones. It runs off, "
         "offline from past routing, or online while serving.",
         "The dashed circles are spare slots, holding no weights and almost no memory until a "
         "GPU dies, so the KV cache keeps that space.",
         EXTRA,
         "Lockstep isn't specific to TensorRT-LLM. vLLM's docs say its data-parallel MoE ranks "
         "must align their forward passes, with idle ranks running empty dummy passes, because "
         "the expert layers synchronize on every pass.",
         "Each GPU receives into one region per sender, sized to the most tokens any rank has "
         "that step, so every rank needs every rank's token count before each step.",
         "Lockstep is the price of going wide. The payoff is fewer experts per GPU, which frees "
         "memory for bigger batches and cuts the weights each decode step reads."])

    d.figure(
        None, "s_fig01_failed",
        ["Now rank 2's process dies. E4 and E5 are gone, and the other GPUs stall in the "
         "all-to-all, waiting for tokens that never come.",
         "In our design, the survivors drop rank 2 from scheduling and the all-to-all, so no GPU "
         "waits on it.",
         "Survivors can recompute rank 2's requests from their tokens, but tokens on every GPU "
         "still need E4 and E5.",
         "So GPU 0 and GPU 1 load them into spare slots from a host-memory backup, borrowing KV "
         "cache memory.",
         "They keep replaying their CUDA graphs, each step's GPU work recorded at startup, so "
         "serving resumes in seconds.",
         "That's what Phase 1 built. Next, what Phase 2 adds.",
         EXTRA,
         "Each node keeps a host copy of the next node's experts in /dev/shm, about 92 GiB per "
         "node on DeepSeek-R1 with EPLB off."])

    d.figure(
        "Project scope", "figs.scope",
        ["Phase 1, done by the midpoint, kept DeepSeek-R1 with MTP serving on fewer GPUs. "
         "Phase 2 brings lost ranks back and adds MiniMax-M3.1-Flash with DSpark.",
         "Any rank can fail except rank 0. Losing rank 0, node 0 or the authority that decides "
         "membership ends the deployment, and machine failures are out of scope.",
         "We rely on one GB200 NVLink domain, so our all-to-all and coordination can write into "
         "any peer's GPU or host memory.",
         "We also rely on attention data parallelism, so no tensor-parallel collective spans "
         "ranks.",
         "Phase 3, scaling on demand, comes next. So why is this hard?",
         EXTRA,
         "Rejoin forced a new coordination layer. Open MPI's fault-tolerance extension, ULFM, "
         "shrinks a job to its survivors, but in our tests with Open MPI 5 it could not admit "
         "a restarted process. Respawn hung across nodes, and connecting a new process failed.",
         "Rank 0 holds the frontend and starts the authority, so neither adds a failure domain "
         "beyond node 0. A restartable frontend and authority are a listed next step.",
         "MTP and DSpark are speculative decoding. A small drafter proposes several tokens per "
         "step and the full model checks them in one pass."],
        width=30.0)

    d.table(
        "What breaks when one rank fails",
        ["Problem", "Consequence"],
        [["Every collective waits on the dead GPU", "The whole deployment stalls"],
         ["A hang closes no connection", "Its waiting peers look hung too"],
         ["CUDA graphs fix every buffer address", "New memory means recapture"],
         ["A hung GPU can wake and write", "Over memory others now use"],
         ["Startup runs collectives with every rank", "A restart stalls the survivors"]],
        ["One dead rank breaks five things, and the design fixes them in order.",
         "MPI, NCCL, Gloo and our all-to-all wait for every member, so one dead rank stalls "
         "every GPU, and a replacement needs a new communicator.",
         "A crash closes the process's connections, but a hang closes nothing, and the peers "
         "blocked behind it stop too, so a timeout can blame them.",
         "CUDA graphs record every buffer address, so experts in new memory would break them, "
         "and recapturing takes about 40 seconds on DeepSeek-R1.",
         "A hung rank that wakes can still write into peers' buffers over NVLink, over the "
         "survivors' tokens.",
         "A replacement's startup runs collectives with every rank to size the KV cache and "
         "split communicators, which would stall every survivor for minutes. That last one is "
         "Phase 2's new problem.",
         EXTRA,
         "A restart captures the graphs twice, once to size the KV cache and once to serve, 38 "
         "to 46 s each on DeepSeek-R1, jobs 9551528 and 9509779. A recapture needs only the "
         "second.",
         "A replacement's KV setup and graph capture took 76 to 240 s in our runs, even though "
         "it skips the KV sizing warmup.",
         "In total, a DeepSeek-R1 replacement takes 228 to 378 s, versus 229 s for the paired "
         "full restart. It runs off the serving path, so the survivors serve the whole time."],
        widths=[21.0, 15.0], size=52, pitch=2.5, quiet_col=1)

    d.section("Design", ["Now the design. Its three ideas are coordination without a "
                         "communicator, CUDA graphs that survive memory changes, and restarts "
                         "off the serving path.",
                         "First, the requirements."])

    d.table(
        "Maximize throughput through a failure",
        ["When", "Requirement"],
        [["While healthy", "No standby experts: that memory stays KV cache"],
         ["On a failure", "Serve again in seconds, on the same CUDA graphs"],
         ["While degraded", "The survivors keep serving"],
         ["On rejoin", "Full capacity again, without stalling the survivors"]],
        ["Our goal is the most tokens served across the whole failure, the area under the "
         "throughput curve, so no failed requests and serving again within seconds.",
         "While healthy, standby experts would take KV cache memory and shrink every batch, so "
         "we keep none.",
         "On a failure, survivors resume on their CUDA graphs, since recapturing takes about 40 "
         "seconds without serving. A hang adds its one-minute detection first.",
         "While degraded, the survivors serve every request, the failed rank's included.",
         "On rejoin, the replacement starts alone and joins at one step, so the survivors don't "
         "wait out its startup collectives.",
         "Coordination comes first.",
         EXTRA,
         "On the final build, fault-tolerant throughput was 0 to 1.8% lower than default on the "
         "same all-to-all path, and up to 3.8% lower than MiniMax's out-of-the-box default.",
         "Part of it is known. On a development build, the rank-mask reads, the abort check and the "
         "slot table explained it at 32 per GPU, but not all of it at 128. It wasn't memory, "
         "since the KV cache was only 24 MiB smaller than default.",
         "A full restart takes about 4 minutes on either model, all at zero throughput."],
        widths=[11.0, 25.0], size=52, pitch=2.6, quiet_col=0)

    d.figure(
        "Coordination without a communicator", "figs.coordination",
        ["In TensorRT-LLM, every step, rank 0 hands out new requests and every rank shares its "
         "load, so all ranks route requests the same way.",
         "On main, all ranks share one MPI job: one death ends it, and a restarted rank can't "
         "rejoin. MPI's fault-tolerance extension can't add a restarted process, so with fault "
         "tolerance on, each rank is its own MPI world. If MPI gains that, it could replace "
         "ours.",
         "Instead, the authority keeps the member list. Each rank owns host memory with one row "
         "per sender, and peers' GPUs write into it over multi-node NVLink.",
         "A rank waits only on listed ranks. When the authority drops one, a flag ends every "
         "wait on it within a millisecond, with no timeout to wait out. A replacement joins "
         "just by being added back, with nothing to rebuild.",
         "If another rank dies mid-handout, some ranks have already used their requests while "
         "others are still waiting. This is where keeping the data in memory pays off: the "
         "waiting ranks read rank 0's data that already landed, so every survivor gets the same "
         "requests and no rank takes back the ones it already used.",
         "vLLM rebuilds its Gloo group after a failure, which suits them because each engine "
         "owns its requests. For us, a rebuild can't end waits on the dead rank early, drops "
         "requests some ranks already used, and, in our NCCL test, slowed every healthy step.",
         "SGLang uses Mooncake, whose GPU kernels skip a peer that misses a 1 s deadline. "
         "TensorRT-LLM already ships Mooncake for KV-cache transfer, so adopting it here could "
         "work, but it's definitely nontrivial: it means replacing our all-to-all and host "
         "transport.",
         EXTRA,
         "MPI's fault-tolerance extension (ULFM) shrinks a job, but respawn, connect/accept "
         "and a shared runtime all failed to admit a restarted process.",
         "NCCL rebuild, 4 GB200: about 1.7 s per change; per step 206 us vs 92.5 us MPI vs "
         "about 71 us ours.",
         "SGLang with Mooncake: in-flight requests fail and the client retries; rejoin is a "
         "manual relaunch."])

    d.figure(
        "Finding a hung rank", "fig05_hang_chain",
        ["So how do we find a failure? Crashes are the common case and the simple one. A "
         "rank's process can die from a bug, a CUDA error, or being killed for running out of "
         "memory.",
         "Every rank keeps a TCP connection to the authority. When the process dies, the "
         "connection closes and the authority knows right away.",
         "Hangs are trickier. A hung process looks the same as a slow one, and the hang "
         "spreads. If rank 7 stops, ranks 3 to 6 wait on it, and ranks 0 to 2 wait on them.",
         "So every rank reports whom it is waiting on. That's either the peers whose data "
         "hasn't arrived yet, or rank 0 when it's waiting for requests.",
         "The reports form a directed graph. We follow the arrows to the one rank that waits "
         "on nobody, and we evict only that rank.",
         "This matters in TensorRT-LLM because rank 0 receives every request and hands it "
         "out. After a hang, everyone ends up waiting on rank 0. We can't survive losing rank "
         "0 yet, so blaming it would end the deployment.",
         "vLLM and SGLang use a per-peer timeout. If a rank waits on a peer longer than a set "
         "time, it reports that peer as failed. That works for them because requests go to "
         "each engine directly, so the hung rank is the only one the others wait on.",
         "We wait 60 seconds for now to be safe, because a healthy rank can stall while "
         "Python holds the GIL. When we tried 5 seconds, it evicted a healthy rank. The "
         "timeout is a single value, so finding the shortest safe one is an easy next step."])

    d.figure(
        "Failover", "s_fig04_failover",
        ["When a rank fails, the survivors have to agree on three things before serving again: "
         "who is still in, which step to resume from, and where each lost expert now lives.",
         "The authority settles this in two rounds. First it proposes the new member list. "
         "Each survivor aborts its current step, so nothing waits on the dead rank anymore, "
         "and replies ready with where it stopped.",
         "That's barrier 1. No one touches shared buffers until every survivor has stopped, "
         "since a rank still in the old step could be reading them. Survivors can stop one "
         "step apart, so the authority picks the furthest step reached and everyone resumes "
         "from the next one together.",
         "Each survivor then plans the new expert placement from the same inputs and checks it "
         "against rank 0's with a short hash, the 7C1E here. A mismatch means a bug, so we "
         "stop rather than send tokens to the wrong experts.",
         "Then each survivor loads its lost experts and replies installed. That's barrier 2. "
         "No one resumes until everyone has the new layout; otherwise a rank could send "
         "tokens to an expert that isn't loaded yet.",
         "A second failure mid-way doesn't deadlock. The authority starts a newer generation "
         "with the larger failed set, and the survivors drop the half-done install and start "
         "over. It still needs room: if the remaining spare slots and host copies can't cover "
         "every lost expert, or rank 0 is lost, the deployment stops.",
         "Requests survive too. Survivors recompute their interrupted requests from their "
         "tokens, like a preemption, and the frontend resubmits the failed rank's requests. "
         "Across our 38 test failures, no request failed.",
         "vLLM and SGLang fail the failed rank's requests and leave the retry to the client, "
         "which is simpler. But the survivors can still serve those requests, so we keep "
         "them: a streaming client sees a pause of seconds after a crash, and about a "
         "minute after a hang, instead of an error, and "
         "keeps the tokens it already has.",
         "The next slides open three pieces: how the step aborts without new CUDA graphs, the "
         "spare slots that experts go into, and the host backup they come from.",
         EXTRA,
         "A survivor that replies FAILED ends the deployment; a replacement that fails is just "
         "left out.",
         "A request that already streamed but can't continue gets the error, for example one "
         "with guided decoding, a logits processor or multimodal input.",
         "vLLM also returns HTTP 503 during recovery and reloads experts from disk. SGLang's "
         "recovery takes 6 to 21 s."])

    d.figure(
        "Keeping the same CUDA graphs", "figs.graph_tables",
        ["First, the CUDA graphs. A graph replays the same kernels on the same addresses every "
         "step, so failover changes only what those addresses hold.",
         "The slot table in GPU memory names each expert's slot. When E4 and E5 load into spare "
         "slots 2 and 5, the load balancer rewrites their entries.",
         "The rank mask has a bit per rank, and the all-to-all skips any peer whose bit is 0, "
         "here rank 2.",
         "The abort flag sits in pinned host memory, where the CPU can raise it mid-kernel. The "
         "all-to-all polls it, so waits on a dead peer end.",
         "A removal raises the flag. At install, with every survivor idle, each clears it and "
         "writes the new mask and table, so no kernel sees them change.",
         "Reusing EPLB pays off here. The slot table is online EPLB's own, so fault tolerance "
         "adds little beyond the mask and the flag.",
         "So survivors never recapture.",
         EXTRA,
         "While healthy, each all-to-all call adds two loads, the mask and a word that marks an "
         "unfinished round, and each step adds one system fence and one load per workspace.",
         "SGLang's Mooncake EP follows the same idea, with an active-ranks mask in its dispatch "
         "and combine kernels.",
         "The mask holds up to 256 ranks in four 64-bit words, and with fault tolerance off the "
         "kernels compile without it."])

    d.figure(
        "Spare expert slots", "figs.spare_slots",
        ["Remapping memory behind fixed addresses also gives lost experts a home. Graphs fix every slot's address at "
         "capture, so spare slots must exist before a failure, but not their memory.",
         "At startup each GPU reserves spare slots for its share of one lost node's experts, "
         "mapped to shared scratch tiles, at most 42 MiB per GPU.",
         "At failover a survivor shrinks its KV cache and maps the freed pages behind its spare "
         "slots, recomputing requests that no longer fit.",
         "vLLM and SGLang keep redundant experts instead, a real strength, since the copies also "
         "balance hot experts and a lost one needs only a reroute.",
         "For us they'd cost about 6 to 9 GB of KV cache per GPU on DeepSeek-R1 by our estimate, "
         "all the time. Spare slots cost batch size only while degraded.",
         "Empty spare slots still need the lost weights from somewhere, the next slide.",
         EXTRA,
         "DeepSeek-R1 on 16 GPUs reserves 6 spare slots per GPU, since a node loss spreads 64 "
         "experts over 12 survivors.",
         "A startup check rejects a KV cache too small to lend the largest failure's restore; "
         "DeepSeek-R1 on 4 GPUs was 19.5 GB short.",
         "Only Cutlass and the CuteDSL NVFP4 grouped GEMM support spare slots today; other MoE "
         "backends fall back to Cutlass or are rejected."])

    d.figure(
        "Ring backup in host RAM", "fig07_ring_backup",
        ["Spare slots start empty, so lost experts need a copy that outlives their GPU. Online "
         "EPLB already keeps every expert in each node's host RAM, and we reuse it.",
         "With EPLB off or offline, each node keeps only the next node's experts, a ring.",
         "Here node 1 is lost, so node 0, with the only copy, sends E4 and E5 to nodes 2 and 3 "
         "and loads E3 itself.",
         "That's the payoff. Survivors copy only lost experts, up to 9.3 GB each on DeepSeek-R1, "
         "in 0.7 to 1 second, while a restart reloads whole shards from storage for about a "
         "minute.",
         "The cost is about 92 GiB of host RAM per node on DeepSeek-R1, a tenth of the node's "
         "920 GiB, for one copy of each expert.",
         "vLLM reloads lost experts from disk, which needs no extra host RAM but makes each "
         "failover wait on storage.",
         "SGLang also backs experts up in host RAM, next to its redundant experts, paying a "
         "similar cost for fast recovery.",
         "That completes failover. Next, getting back to full size.",
         EXTRA,
         "The copies live in named shared memory, so they outlive the rank that wrote them; a "
         "replacement reattaches its predecessor's copy instead of reloading it.",
         "In a DeepSeek-R1 node-process loss with EPLB off, node 0's GPUs loaded 6.2 GB each and "
         "staged 18.3 GB out through the idle all-to-all buffer, and nodes 2 and 3 loaded 9.3 GB "
         "each, job 9403565.",
         "Online EPLB keeps every expert on every node, about 366 GiB per node on DeepSeek-R1, so "
         "no loss leaves an expert without a host copy."])

    d.statement(
        [("Startup takes minutes and runs collectives with every rank.", GRAY),
         "How does a new rank join without stalling the others?"],
        ["Failover leaves us on fewer GPUs. Getting back needs a replacement that loads weights, "
         "sets up its KV cache and captures graphs, three and a half to six minutes in our runs.",
         "Startup also runs collectives that every rank must join, to agree on the KV cache size "
         "or to align clocks.",
         "Joining them would stop the survivors for minutes, the very restart we set out to "
         "avoid.",
         "So how can a new rank start alone and still get the values the survivors agreed on?",
         EXTRA,
         "Replacement startup took 208 to 378 s over 36 runs on both models; a full restart with "
         "fault tolerance off took about 4 min on either model."])

    d.figure(
        "Restarting a failed rank", "figs.restart",
        ["When a rank's process dies, its node supervisor, the process that launched it, reruns "
         "the same command on the same GPU, with no operator.",
         "The replacement can't run startup collectives with busy survivors, so at first "
         "startup rank 0 logs every host collective's result in call order, kept by the "
         "authority.",
         "The replacement runs its normal startup alone. Each collective returns the logged "
         "result instead of waiting, and fails at once if its input differs from its "
         "predecessor's.",
         "vLLM's scale-up also prepares new workers alone, masking remote peers during warmup "
         "and copying weights from running workers, which suits a planned scale-up.",
         "SGLang gives a relaunched rank a process group of only itself, the same idea, though "
         "there an operator or controller relaunches it.",
         "This is where the log pays off. The replacement ends up with the exact KV cache size "
         "and shapes the survivors' graphs were built for.",
         EXTRA,
         "Startup took 208 to 378 s on both models, about 20 s to relaunch, 75 to 225 s to load "
         "weights and 76 to 240 s for the KV cache and graphs, reusing its predecessor's tuned "
         "tactics.",
         "The log skips the KV cache estimation, since only the original ranks run it. Values "
         "agreed once, like the clock offset, are logged even there, so the replacement still "
         "gets its predecessor's offset.",
         "The replacement first checks the log's hash of the TensorRT-LLM version and model "
         "config. A mismatch or divergence exits with status 78 and is not restarted, since a "
         "retry could never match. Too little GPU "
         "memory is retried with a doubling backoff, and three failures in a row give the rank "
         "up."])

    d.figure(
        "Rejoin", "s_fig04_rejoin",
        ["Once its startup ends, the replacement tells the authority it's ready, and the "
         "authority runs failover's two barriers again, this time to add a rank.",
         "Nothing failed, so nothing is aborted or recomputed, and every rank stops after the "
         "same step, agreed in attention data parallelism's per-step batch-size exchange.",
         "After barrier 1 the survivors map the all-to-all buffers with the newcomer, and rank 0 "
         "gives it the waiting queue, which every rank keeps and a replacement lacks.",
         "After barrier 2 every rank serves at full width, and survivors free their spare slots, "
         "so the KV cache grows back as far as free memory allows.",
         "This pause, from proposal to barrier 2, had a median of about 0.6 seconds with offline "
         "EPLB on both models and 0.9 to 1.3 seconds with online EPLB, which also copies experts "
         "moved while degraded.",
         "But what if something fails while a failover or a rejoin is still running?",
         EXTRA,
         "On DeepSeek-R1, about half the runs keep about 15% less KV cache than at startup, a "
         "one-time loss we haven't traced yet. At our loads it cost no throughput.",
         "Every rank, the replacement included, checks its placement digest against rank 0's, "
         "here A93F, and a replacement that disagrees is just left out.",
         "Medians over every rejoin per model and mode on the final build, 79dc3673bb, jobs "
         "9551777, 9551778, 9551781, 9551782, 9554905, 9554906, 9555541, 9556124, 9556678, "
         "9556942, 9557542, 9557846, 9560035 and 9588753 to 9588756, in "
         "data/appendix_rejoin_final.csv.",
         "vLLM's scale-up commit paused 0.82 s going from 16 to 20 GB200 GPUs, close to ours; "
         "its preparation runs in the background like our startup."])

    d.figure(
        "Failures during recovery", "ov2_failure_during_failover",
        ["The authority runs one membership change at a time, each a numbered generation: "
         "propose, install, commit, and each step waits for every active rank's reply.",
         "Here rank 2 dies, and generation 7 proposes the membership without it. During the "
         "install, rank 5 dies too.",
         "The authority doesn't wait for rank 5 or hold a lock. It drops generation 7 and "
         "proposes generation 8 without ranks 2 and 5. The survivors drop the half-done install "
         "and start over, and generation 8 commits.",
         "The authority counts only replies to the current generation, so a late reply to "
         "generation 7 changes nothing.",
         "It still needs room. Generation 8 commits only if spare slots and host copies cover "
         "both ranks' experts. Otherwise the survivors reply failed and the deployment stops "
         "with the reason.",
         "A failure during a rejoin works the same way: the newer generation removes the dead "
         "rank and still adds the joining one. A joining rank that fails is just left out, and "
         "one that becomes ready during a failover waits for the next change.",
         "So nothing needs a lock. Next, how this compares with vLLM and SGLang.",
         EXTRA,
         "Authority._decide and _propose in membership/authority.py at 79dc3673bb. Unit tests "
         "test_second_failure_in_each_phase_commits and "
         "test_second_failure_during_failover_install.",
         "On GPUs, test_failure_during_failover_ends_deployment runs this on one node, where "
         "spare slots hold one lost rank's experts, and checks the deployment ends cleanly with "
         "the reason. No GPU run has yet shown a second failure inside a failover that then "
         "commits."])

    d.table(
        "Comparison with vLLM and SGLang",
        ["", "vLLM Elastic EP", "SGLang + Mooncake", "This work"],
        [["Lost experts from", "Redundant slots, disk", "Redundant slots, host RAM",
          "Host-RAM copy"],
         ["Healthy HBM cost", "Redundant slots", "Redundant slots", "No standby experts"],
         ["Detection", "Per-peer timeout", "Per-peer timeout", "Wait-for graph"],
         ["Rejoin", "Planned scale-up only", "After a manual relaunch", "Automatic per rank"],
         ["Resizes on request", "Up and down", "Up and down", "No"]],
        ["All three drop the failed rank and keep their CUDA graphs, and differ in who keeps "
         "requests in flight.",
         "In vLLM each engine owns its requests, so a dead engine's are lost, and new ones get "
         "HTTP 503 during recovery. An external orchestrator drives recovery, keeping the engine "
         "simple.",
         "SGLang drops the rank itself, and a rejoin needs an operator or controller to "
         "relaunch it.",
         "Here one frontend on rank 0 hands out every request, so it resubmits the failed "
         "rank's, and recovery needs no operator.",
         "The last row is our real gap. vLLM and SGLang add and remove GPUs on an orchestrator's "
         "command to follow load, while we only drop below our launch size and come back.",
         EXTRA,
         "Both run on all-to-alls that time out and mask dead ranks, NIXL EP or DeepEP's "
         "low-latency kernels in vLLM and Mooncake EP or NIXL EP in SGLang. NIXL EP comes from "
         "NVIDIA's Dynamo team.",
         "In vLLM's PR test, the dead worker's own engine saw the crash at once through a closed "
         "connection, and the other engines through the all-to-all timeout, about 30 s in that "
         "setup.",
         "SGLang merged scale-up in October 2026 and scale-down in November, PR 33111. It "
         "reserves capacity with a max EP size, which is what we would need to grow."],
        widths=[8.0, 9.0, 10.5, 8.5], size=52, pitch=2.6, accent_col=3)

    d.columns(
        "Trade-offs",
        [("This work", ["No standby expert memory", "No request fails", "Finds the one hung rank",
                        "Rejoins with no operator"]),
         ("vLLM and SGLang", ["Resize up and down", "Copies balance hot experts",
                              "No host-RAM backup (vLLM)", "Simpler engine"])],
        ["So where does each design win? Ours wins where a failure costs the most.",
         "Nothing is reserved while healthy, so every batch keeps its KV cache. While degraded "
         "no request fails, since one frontend resubmits the failed rank's requests.",
         "The wait-for graph evicts the one hung rank instead of timing out the peers waiting "
         "on it, and a failed rank comes back on its own, on the same CUDA graphs.",
         "They win on flexibility. They resize up and down on an orchestrator's command, and "
         "their redundant experts also balance hot experts, so a lost expert that has a copy "
         "needs only a reroute.",
         "vLLM reloads other lost experts from disk, which costs no host RAM, where we keep "
         "about 92 GiB per node on DeepSeek-R1. And their engines stay simpler, since an "
         "outside orchestrator drives recovery.",
         "Resizing is our Phase 3, and SGLang's max EP size shows how to reserve room to grow. "
         "Now the measurements.",
         EXTRA,
         "Redundant experts are a few extra slots, for example 32 beside 256 experts, filled "
         "with copies of the hottest. Covering one lost node's experts that way would cost "
         "about 6 to 9 GB of KV cache per GPU on DeepSeek-R1, by our estimate."],
        size=56, pitch=2.6)

    d.section("Results", ["Now the measurements. Time to serve, capacity while degraded, the "
                          "healthy cost, many faults, and accuracy."])

    d.figure(
        None, "figs.time_to_serve",
        ["How fast does serving come back? With EPLB off, the next streamed token comes a "
         "median 1.6 to 3.0 seconds after a rank crash or node-process loss.",
         "It's seconds because the survivors keep their weights, CUDA graphs and KV cache "
         "memory, so they redo no startup. They do re-prefill the requests the failure "
         "interrupted before those requests continue.",
         "With fault tolerance off, a full restart takes about 4 minutes on either model. A "
         "replacement takes about as long, a bit longer on DeepSeek-R1, costing capacity, not "
         "availability, since the survivors keep serving.",
         "None of these runs' plain requests failed, and all 19,275 streaming at the 38 faults "
         "finished at full length, those on the failed rank on a survivor.",
         "Streamed requests with guided decoding, a logits processor or multimodal input get a "
         "retryable error.",
         "A hang adds its 60 second detection wait.",
         EXTRA,
         "The seconds bars are medians of three faults on the final build with EPLB off, jobs "
         "9551779, 9551780, 9588753 and 9588754, 1.5 to 3.3 s over all faults. Restarts are "
         "medians of three with every cache on node-local disk, jobs 9588650 and 9588651, and "
         "replacements medians of three on a development build, jobs 9488337 and 9488340. In "
         "two separate probes with four MiniMax crashes on the final build, jobs 9561454 and "
         "9563183, streaming resumed 1.4 to 1.9 seconds after each kill, then paused once more "
         "for about half a "
         "second. No kernel compiled in that window, and we haven't found why.",
         "A replacement skips the restart's first warmup pass, which sizes the KV cache, because "
         "it replays the recorded KV cache size. "
         "In job 9562188, the default launches first warmed the page cache on the same four "
         "nodes. Even so, fault-tolerant startup loaded weights in 127 s, as in job 9551528, "
         "against 53 to 60 s for default. On rank 0, weight population took 80 s against 30 s "
         "for default, and checkpoint finalization took 27 s. The replacement also spent 81 s "
         "populating weights but 0 s finalizing the checkpoint; it reattached its host copies. "
         "Why weight population is slower is still open.",
         "Under the hero's load, the default restart failed 24% of its 40,204 requests. An "
         "earlier restart on other nodes took 4.4 minutes and failed 28%, job 9509779."])

    d.figure(
        "Capacity while degraded", "fig_degraded_final",
        ["How much capacity is left while degraded? At 128 requests per GPU every batch is "
         "full, so throughput follows the GPUs left.",
         "Losing one rank of 16 keeps 90 to 95% of healthy throughput, and losing a whole node, "
         "four ranks, keeps 75 to 79%.",
         "EPLB mode moves these medians by at most five points, less than two faults of the same "
         "kind can differ.",
         "At 32 requests per GPU no batch is full, so survivors take the lost ranks' requests "
         "into bigger batches. There, losing a node still kept 86% on DeepSeek-R1 and 82% on "
         "MiniMax.",
         "MiniMax dips below the GPU line at one lost rank at that load, likely because its "
         "batch grows from 32 to about 35 and pads up to the next CUDA graph size, 40.",
         "On DeepSeek-R1 a node-process loss shrinks a survivor's KV cache by up to a quarter, "
         "which costs no throughput, since what's left still holds about four full batches.",
         "So what does fault tolerance cost when nothing fails?",
         EXTRA,
         "Medians of two faults per point, four for DeepSeek-R1 with offline EPLB and one rank "
         "lost, on the final build at 2,048 requests in flight, jobs 9551777 to 9557846 and "
         "9588756, listed in data/appendix_degraded_final.csv.",
         "The 32 per GPU runs used offline EPLB, jobs 9551781 and 9551782, where one lost rank "
         "kept 96% on DeepSeek-R1 and 91% on MiniMax.",
         "In job 9500879 a node-process loss cut one survivor's cache from 52 to 40 GiB. A full "
         "batch of 128 requests at 2,304 tokens needs 295 thousand, about a quarter of what's "
         "left."])

    d.figure(
        None, "figs.healthy_cost",
        ["While healthy, fault tolerance costs 0 to 1.8% of output throughput at 32 and 128 requests "
         "per GPU, against default TensorRT-LLM on the same all-to-all path, for both models and "
         "every EPLB mode.",
         "At 32 requests per GPU, DeepSeek-R1 pays 0.6 to 1.8%. At 128, which saturates the GPUs, "
         "the cost is at most 0.6%, except DeepSeek-R1 with online EPLB at 1.3%.",
         "Each dot is the mean over pairs of default and fault tolerance on the same nodes, run "
         "forward and then in reverse to reduce run-order drift.",
         "The line through each dot spans every pair.",
         "Where fault tolerance ran faster, as MiniMax with online EPLB did at 32 per GPU, we "
         "count it as no cost, not a gain.",
         "The cost is paid every step, by the rank-mask reads, the abort check and, with EPLB "
         "off, the slot table.",
         "No request failed in any of these runs. Next, many faults in one run.",
         EXTRA,
         "Each cell has 6 to 8 pairs on the final build, from two to four node sets, and no "
         "request failed. The jobs are listed in figs/healthy_cost.py.",
         "In the three DeepSeek-R1 pairs with online EPLB that cost more than 4%, one step of the "
         "fault-tolerant run's first prefill burst took 1.6 to 2.1 s, against at most 1.2 s in the "
         "other runs. "
         "After that burst, the two arms' times differed by 0.02 to 0.21%, jobs 9600747 and "
         "9600748.",
         "Against default out of the box, MiniMax's default takes a faster all-to-all path for "
         "small decode steps, which can't apply the rank mask yet, so fault tolerance costs 3.8% "
         "at 4 requests per GPU and 1.0% at 128, jobs 9556681 and 9558919. DeepSeek-R1 has no "
         "such gap, since its low-precision combine keeps default on the same path."])

    d.figure(
        None, "fig13_openloop_timeline",
        ["Can it keep going through many faults? Here DeepSeek-R1 on a development build serves "
         "for 52 minutes through three crashes, a hang and a node-process loss, with no full "
         "restart.",
         "Each fault dips output during its failover. The hang's dip lasts longest, until the "
         "60 second detection, the shaded band, evicts the hung rank.",
         "Requests keep arriving at 42 per second, so they queue during each dip and the "
         "slower degraded minutes, and each spike is that queue draining.",
         "The node-process loss recovers like a crash, even with four ranks' requests rerun at "
         "once.",
         "A rerun on the final code with the same five faults finished every request. But what "
         "if a second fault hits before the first is repaired?",
         EXTRA,
         "That development build couldn't continue a failed rank's streamed requests, so 0.2% "
         "got a retryable error. The final build continues them on a survivor.",
         "Job 9426291, EPLB off, at 0.8 times the healthy rate, 129,182 requests sent. The "
         "rerun is job 9551528, 130,664 requests, none failed.",
         "On that build, rank 0's per-step host work grew with the requests in flight, which "
         "slowed degraded steps further."])

    d.figure(
        "Cascading failures", "figs.cascade",
        ["Here ranks 5, 9 and 13 crashed a minute apart, each while the earlier replacements "
         "were still starting, so for almost three minutes 13 of 16 GPUs served.",
         "Each failover took about as long as a single crash, 1.6 seconds to commit and 2.2 to "
         "the next token, since a replacement that is still starting isn't a member yet.",
         "Each replacement rejoined in its own admission about five minutes after its crash, "
         "pausing serving for about a third of a second.",
         "All 45,792 requests finished at full length with no error or retry, as in a second "
         "run on other nodes.",
         "With EPLB off or offline, node X holds the only copy of node X+1's experts, so losing "
         "all of node X, then a node X+1 rank before X's ranks return, stops the deployment.",
         "Last, does any of this change the answers?",
         EXTRA,
         "Job 9557937 ran DeepSeek-R1 on 16 GB200 with EPLB off on the final build, open loop "
         "at 31.8 requests per second. Its replicate on other nodes is job 9559437, which "
         "averaged 1.5 s to commit and 2.0 s to the next token, from logs/readout-9557937.csv "
         "and readout-9559437.csv.",
         "Rank 9's experts came from node 1's host copy and rank 13's from node 2's, which any "
         "live rank there can serve, so the earlier losses didn't block them. Recovery needs "
         "spare slots and host copies for every lost expert.",
         "Our GPU tests also crash a survivor during a replacement's admission and its install, "
         "and both recover."])

    d.figure(
        None, "fig17_accuracy_ni",
        ["Fewer ranks change the batches, and a failover recomputes requests, so the numerics "
         "can shift.",
         "We ran all 1,319 GSM8K questions many times, comparing healthy fault tolerance "
         "against default, then degraded and rejoined serving against healthy.",
         "Each dot is a difference with its confidence interval, and all six lower bounds stay "
         "above minus half a point.",
         "So this rules out a drop of half a point or more on GSM8K, though a smaller one "
         "wouldn't show at this sample size.",
         "These runs used a development build, and each phase ran whole passes, so this tests "
         "steady serving on fewer ranks more than the few requests a failover recomputes.",
         EXTRA,
         "16 passes per question on DeepSeek-R1 and 32 on MiniMax, job 9403606. Healthy "
         "accuracy is 94.6% and 86.5%, and the lowest bound, minus 0.48, is DeepSeek-R1 after "
         "the rejoin."])

    d.section("Conclusion", ["To close, a summary, then what's missing and what comes next."])

    d.columns(
        "Summary",
        [("What it does", ["Survives crashes, hangs, node-process loss",
                           "Same CUDA graphs, no restart",
                           "Failed ranks restart and rejoin", "Survives cascading failures",
                           "DeepSeek-R1 and MiniMax-M3.1-Flash"]),
         ("What it measured", ["Serving again in 1.6 to 3.0 s", "0 of 283,648 requests failed",
                               "1 of 16 ranks lost: 90-95%", "Rejoin transaction under 1.5 s",
                               "Healthy cost 0-1.8%"])],
        ["To sum up what we built: a Wide-EP deployment now survives a rank crash, a hang or "
         "the loss of a node's processes, on the same CUDA graphs and without a restart.",
         "The failed ranks restart on their own GPUs and rejoin, also when failures cascade, on "
         "DeepSeek-R1 with MTP and MiniMax-M3.1-Flash with DSpark.",
         "In numbers, serving resumes in a median 1.6 to 3.0 seconds instead of a 4 minute "
         "restart, and no request failed across 38 faults.",
         "Losing one rank of 16 keeps 90 to 95% of healthy output and a whole node 75 to 79%. "
         "A rejoin's transaction pauses the survivors for under a second and a half, and "
         "healthy serving costs 0 to 1.8%, and GSM8K accuracy moved by at most 0.2 points.",
         "So what's missing?",
         EXTRA,
         "Clients see a little more than the transaction. In job 9565577 on DeepSeek-R1 with "
         "online EPLB, transactions of 1.35 and 1.36 s showed as output gaps of 1.62 and 1.75 s.",
         "Time to serve is the median of three faults on the final build with EPLB off, over "
         "crashes and node-process losses on both models. The 283,648 requests and 38 faults span both models, every EPLB mode "
         "and all three fault kinds. The healthy cost is against default on the same all-to-all "
         "path, with EPLB off at 4 requests per GPU and in every EPLB mode at 32 and 128."],
        size=56, pitch=2.6)

    d.columns(
        "Next steps",
        [("Coverage", ["More MoE compute backends", "More communication backends",
                       "Attention TP", "Any speculative decoding", "Linear attention and Mamba",
                       "Disaggregated serving"]),
         ("Recovery", ["Faster failover", "Hangs found in seconds", "Faster rejoin",
                       "Lower healthy cost", "Back-to-back node losses",
                       "No single point of failure"])],
        ["We set a deliberately narrow scope, so coverage comes first: today this runs on one "
         "MoE path, and each item on the left is a deployment it can't protect yet.",
         "DeepEP, NVSHMEM and NCCL all-to-alls need the rank mask, the abort flag and no late "
         "writes, and must drop a dead rank from their communicator or shared memory.",
         "Spare slots work in the Cutlass and CuteDSL MoE backends, while TRTLLM-Gen falls back "
         "to Cutlass and DeepGEMM is rejected until they tune only active slots.",
         "The rest each need one piece to survive an abort, such as attention TP's all-reduce or "
         "Mamba's state.",
         "On the right, recovery itself. Failover gets faster by overlapping backing with the "
         "copies, and by rolling back only the aborted step instead of re-prefilling "
         "interrupted requests.",
         "Hangs could be found in seconds once slow host steps, like a grammar compile, are "
         "bounded or report progress.",
         "Rejoin can plan the placement before its pause, and MiniMax's faster all-to-all path "
         "needs the rank mask.",
         "Back-to-back node losses stop the deployment, because spare slots hold one node's "
         "experts. With EPLB off or offline, even one rank on node X+1 is fatal after node X, "
         "which held its only backup. Survivors should rebuild that backup while degraded.",
         "A restartable frontend and authority would end rank 0 as a single point of failure. "
         "Next, the PRs.",
         EXTRA,
         "After a DeepSeek-R1 node-process loss, the slowest survivor spent 0.7 to 0.9 s "
         "backing spare slots and 0.7 to 1.0 s copying weights.",
         "On a development build, the sentinel path saved 5.65 microseconds per all-to-all call with "
         "a BF16 combine. Our DeepSeek-R1 runs use a low-precision combine, which takes the fence "
         "path anyway.",
         "Attention TP fails and rejoins as a group, since a lost GPU takes its group's "
         "attention shards with it."],
        size=60, pitch=2.4)

    d.columns(
        "PRs to feat/wide-ep-ft-mvp",
        [("Kernels and memory", ["#22600 All-to-all", "#22674 Spare slots",
                                 "#22676 MNNVL memory"]),
         ("Coordination", ["#22675 Membership", "#22729 Rank startup"]),
         ("Executor and serving", ["#22730 Failover, rejoin", "#22731 Serving, docs",
                                   "#23193 MiniMax-M3"])],
        ["The code is eight PRs into feat/wide-ep-ft-mvp, each with its own tests.",
         "The GPU side adds the flag, the fault-tolerant all-to-all, spare expert slots, and "
         "NVLink memory that stays valid as membership changes.",
         "The host side adds the membership record, the authority and the rendezvous store, and "
         "runs each rank as its own process.",
         "The executor PR adds failover and rejoin, and the serving PR keeps requests going and "
         "adds the multi-node launch, docs and tests.",
         "The last PR adds MiniMax-M3 and DSpark, continues a lost rank's streams on a survivor, "
         "and speeds up the restore. One flag turns it on. That's the talk.",
         EXTRA,
         "The first five are approved and the last three are drafts stacked on them. Review "
         "order is 22600, 22674, 22675, 22676, 22729, 22730, 22731, 23193. As of "
         "December 3 the first five are approved, 22729 as a draft."],
        size=60, pitch=3.0)

    d.section("Thank you", ["Thank you. Before questions, a short reflection on what went well, "
                            "what didn't, and what I learned.",
                            "Then I'll take questions, on this talk or the deeper one "
                            "that follows."])

    d.section("Appendix", ["Backup slides for questions."], start_appendix=True)

    d.figure(
        "Late NVLink writes", "figs.late_writes",
        ["Fixed addresses have a catch. The all-to-all writes tokens straight into each "
         "receiver's buffer over NVLink, and a hung rank that wakes up still holds those "
         "mappings.",
         "Each step packs every sender's tokens at the front, sender s at s times the step's "
         "largest batch. Every rank knows the counts, so senders write without a handshake, a "
         "healthy-path strength.",
         "But offsets move every step. Here rank 2 wakes and writes at last step's offset, onto "
         "rank 1's live tokens, silently corrupting them.",
         "Stopping the process isn't enough. A removed rank exits, or its node supervisor kills "
         "it, but a late write can land first.",
         "So at every removal, since a dead rank may be hung, each survivor backs its buffer "
         "with fresh pages at the same addresses.",
         "The old pages live until the former member exits, so its late writes land where no "
         "survivor reads. The remap is free while healthy and borrows 3.8 GB of KV cache on "
         "DeepSeek-R1.",
         "Mapping new memory behind a fixed address is also how we make room for lost experts.",
         EXTRA,
         "Fixed rows per sender would still overlap on DeepSeek-R1, whose NVFP4 layers and BF16 "
         "MTP layer share one buffer with different row widths. A buffer per width would cost 7.5 "
         "GB more per GPU.",
         "Fixed rows would also add healthy receive work, system fences and a copy packing rows "
         "for the experts, about 0.16 to 0.22 ms per step by our estimate.",
         "Recapture would cost time and memory at every change, and an RDMA all-to-all would "
         "revoke memory keys instead. Host-collective memory gets fresh pages the same way."])

    d.figure(
        "Where lost experts go", "figs.placement",
        ["Every survivor runs the same planner on the same inputs, so all give each lost expert "
         "the same slot. Otherwise some would send E4's tokens to the wrong expert.",
         "Survivors keep every expert they hold. Only experts with no live copy are restored, "
         "into spare slots.",
         "The planner prefers a GPU whose node has no host copy of that expert, so one later "
         "loss can't take both.",
         "With rank 5 lost, its four experts go to the emptiest GPUs, ranks 4, 6, 7 and 8, "
         "skipping node 0, which holds their copies.",
         "With node 1 lost, nodes 2 and 3 have just enough spare slots, two per GPU, so node 0 "
         "only sends.",
         "That completes failover. Next, getting back to full size.",
         EXTRA,
         "Among GPUs without the copy, the fewest filled spare slots win, then rank order rotated "
         "by layer, then a slot that held an expert before, since its memory may still be backed, "
         "then the lowest slot.",
         "The toy has 16 GPUs with 4 active and 2 spare slots each, two because a node loss "
         "spreads 16 experts over 12 survivors, and every cell comes from the planner's real "
         "code.",
         "With online EPLB, second copies on node 0 already cover four of node 1's twelve "
         "experts, so eight are restored. A lost expert may take a second copy's slot, but only "
         "once spare slots run out. A digest or row-size mismatch with rank 0 ends the deployment."])

    d.figure(
        "Failure during a rejoin", "ov3_failure_during_rejoin",
        ["A rejoin is the same change, adding a rank. Here generation 9 adds rank 2's "
         "replacement, and survivor rank 5 dies during the install.",
         "The authority proposes generation 10, which removes rank 5 and still adds rank 2, so "
         "the repair isn't lost.",
         "Generation 10 removes a rank, so it runs as a failover, and the survivors restore "
         "rank 5's experts while rank 2 joins.",
         EXTRA,
         "GPU tests test_failure_during_admission and test_failure_during_install crash a "
         "survivor while a replacement is admitted and while the ranks install that admission, "
         "and both recover. Unit test test_survivor_failure_during_admission_commits."])

    d.figure(
        "Replacement fails while joining", "ov4_joiner_fails",
        ["If the joining rank itself dies or hangs during its admission, the authority leaves "
         "it out. Generation 10 commits without it, and the deployment keeps serving degraded.",
         "Its node supervisor starts a new replacement after a backoff. After three failed "
         "replacements in a row the rank is given up, and the deployment serves on the rest.",
         "A failed joiner never takes the deployment down. Only a survivor's failed reply does.",
         EXTRA,
         "Authority._decide drops a joiner that disconnects or hangs, and _advance_change one "
         "that replies failed. A joiner that waits on no peer is called hung after the "
         "admission timeout, sooner than the 60 second hang window.",
         "GPU test test_refused_joins_and_admission_kill kills a replacement during its "
         "admission. Unit tests test_failed_replacement_left_out_of_change and "
         "test_stalled_joiner_left_out_early."])

    d.figure(
        "Join during a failover", "ov5_join_waits",
        ["Here rank 2's replacement finishes starting while rank 5's failover runs. One change "
         "at a time, so the join waits.",
         "Once generation 8 commits, the next change, generation 9, adds rank 2.",
         "If a failure and a ready replacement are both pending when a change starts, one "
         "change removes and adds at once, and the replacements for one lost node join "
         "together.",
         "So no two changes ever compete, and nothing needs a lock. Next, how this compares "
         "with vLLM and SGLang.",
         EXTRA,
         "Authority._start_change runs only between changes. Unit tests "
         "test_replacements_added_in_one_transaction and test_lost_node_rejoins_in_one_change. "
         "No test yet covers one change that both removes and adds a rank; that path is in "
         "_start_change only."])

    d.figure(
        "Where failover time goes", "fig11_failover_phases",
        ["Each bar splits the median failure on its slowest restoring survivor, since every "
         "survivor waits for that one at the barrier.",
         "Survivors first shrink their KV cache and remap the all-to-all buffers, a collective "
         "step that waits for the slowest.",
         "Backing the spare slots maps memory tensor by tensor, up to about a second, so on "
         "DeepSeek-R1 a node-process loss backs about four times a crash's experts in the same "
         "time.",
         "The copies do follow the bytes. A DeepSeek-R1 survivor copies about 2 GB in under a "
         "quarter second after a crash, and 9 GB in up to 0.6 s after a node-process loss with "
         "EPLB off or offline. With online EPLB that copy took 2.3 s, and we haven't found why.",
         "With EPLB off or offline, all come from the one node with the host copy, page-locked "
         "for the restore, and run far below NVLink speed. We haven't split where that time "
         "goes.",
         "Agreement and the recompute after the commit take the rest. The recompute re-prefills "
         "the interrupted requests, so it grows with load rather than being a fixed protocol cost.",
         "The next step is to overlap backing with the copies.",
         EXTRA,
         "With EPLB off or offline, the node holding the host copy doesn't restore, so 11 of 15 "
         "crash survivors do. Online EPLB uses all 15, each with fewer experts.",
         "Job 9591514 crashed DeepSeek-R1 three times each at 8, 16 and 32 GPUs, and no request "
         "failed. Kill to commit averaged 2.16, 1.61 and 1.33 s, since a lost rank holds fewer "
         "experts.",
         "The chart's phases come from each rank's restore log line on the final build, jobs "
         "9551779 to 9551782, 9555541, 9560035 and 9588753 to 9588755. Agreement and recompute "
         "together take 0.5 to 1.5 s at 32 requests per GPU."])

    d.figure(
        None, "figs.lifecycle",
        ["These are final-build runs at 32 requests per GPU, followed through the rejoin.",
         "After the replacement rejoins, output returns to full healthy throughput, so with "
         "offline EPLB the failure left no lasting cost, and no operator stepped in.",
         "Read anything above 100 as noise between measurement windows, not a gain. The client "
         "keeps 512 requests in flight, so there's no backlog to drain.",
         "Healthy here means fault tolerance on. In separate final-build measurements, healthy "
         "fault-tolerant throughput was 0 to 1.8% below default on the same all-to-all path.",
         EXTRA,
         "Means of three failures per kind, jobs 9551781, 9551782, 9588753 and 9588755. The "
         "post-rejoin window starts 15 seconds after the rejoin, and we didn't measure the cause "
         "of its small differences from healthy.",
         "While degraded, a crash kept 90 to 95% of healthy, against 94% of GPUs left, and a "
         "node-process loss 80 to 86%, against 75%."])

    d.figure(
        "Rejoin pause", "fig_rejoin_pause_final",
        ["On the final build, the median rejoin pause was 0.37 to 0.72 seconds with offline "
         "EPLB on both models. With online EPLB it was 0.94 to 1.43 seconds on DeepSeek-R1 and "
         "0.64 to 1.03 on MiniMax.",
         "The longest single rejoin took 1.47 seconds, and no request failed.",
         "It grows with the ranks added and with online EPLB. Where does that time go?",
         EXTRA,
         "Medians per cell on the final build, from data/appendix_rejoin_final.csv."])

    d.figure(
        "Where the rejoin pause goes", "fig_rejoin_phases",
        ["Phase logs on the final build show where that time goes. The pause starts at a step "
         "boundary, so nothing is aborted or recomputed.",
         "The KV cache step is under a tenth of a second, since the replacement brings its own "
         "memory.",
         "Coordination is the largest part, 0.3 to 1.0 seconds, while every rank maps the "
         "replacement's host memory, gathers requests and runs to the agreed resume step.",
         "With EPLB off or offline, the replacement loaded its experts at startup, so copies "
         "take milliseconds. Online EPLB moved experts while degraded, so it copies the "
         "difference.",
         "Planning the placement, a per-expert Python search over every MoE layer, takes up to "
         "half a second on DeepSeek-R1. It could run before the pause, since membership is "
         "known minutes ahead.",
         "The pause ends at the commit, and the first step after it took 0.2 to 0.9 seconds, not "
         "tens of milliseconds, for reasons we haven't found.",
         EXTRA,
         "Medians of three rejoins per bar, along the critical path: at each collective, the "
         "rank that arrived last.",
         "Request gather took 53 to 387 ms and online copies 0.2 to 0.4 s, from "
         "data/rejoin_phases_final_cells.csv. Mapping host memory took 44 to 258 ms on an "
         "instrumented development build, jobs 9505857 to 9511418."])

    d.table(
        "Two optimizations",
        ["", "", "Before", "After"],
        [["Node-local caches", "MiniMax restart", "583 s", "384 s"],
         ["", "Rerun, other nodes", "581 s", "271 s"],
         ["Vectorized planner", "One lost rank", "116 ms", "26 ms"],
         ["", "Four lost ranks", "225 ms", "59 ms"]],
        ["A full MiniMax restart spends minutes on a kernel cache's file lock over NFS. With "
         "every cache on each node's local disk, a restart took 384 seconds instead of 583.",
         "A second job on other nodes agrees, with means of three restarts each, 271 seconds "
         "with node-local caches against 581 on NFS.",
         "There the first node-local restart took 378 seconds and the next two 222 and 214. We "
         "haven't measured why the later ones were faster.",
         "The spare-slot planner places each lost expert in a survivor's slot, layer by layer. "
         "Vectorizing its Python search cut that from 116 to 26 milliseconds per failover for "
         "one lost rank, and from 225 to 59 for four.",
         "The planner numbers are exploratory, with one old-planner fault and two new-planner "
         "faults per point on the same nodes.",
         "So what does fault tolerance cost when nothing fails?",
         EXTRA,
         "Restart is kill to first answer, from logs/opt2-restart-cache-9557728/m31/steps.jsonl "
         "with one restart per arm and logs/opt2-restart-cache-9561449/m31/steps.jsonl with "
         "three per arm.",
         "Planner times are the plan phase of each failover on DeepSeek-R1 with online EPLB, job "
         "9558539 on four fixed nodes, from logs/planner-pair-9558539/readout.txt. The new "
         "planner's 26 and 59 ms are means of two runs.",
         "Rejoin planning fell from 170 to 66 ms and from 484 to 165 ms. Kill to commit for one "
         "lost rank was 1.67 s with either planner."],
        widths=[10.0, 9.0, 5.0, 5.0], size=52, pitch=2.6, accent_col=3, quiet_col=2)

    d.figure(
        None, "fig02_hero",
        ["This is the opening chart again on the final build, paired on the same nodes, with "
         "a second crash. DeepSeek-R1 serves on 16 GPUs at about 41 requests per second, and "
         "at time zero we kill one rank's process.",
         "Gray is TensorRT-LLM today. One dead rank stops every GPU, so the deployment restarts "
         "and serves nothing for 3.8 minutes while it relaunches, reloads weights, sizes the KV "
         "cache and captures graphs.",
         "That restart failed 24% of the run's 40,204 requests, those in flight at the kill and "
         "nearly all sent before the new server came up.",
         "Green is fault tolerance. Serving resumes about 3 seconds after the kill, as the "
         "survivors take over the lost experts.",
         "A minute later a second rank dies, and serving resumes in under 3 seconds on 14 of 16 "
         "GPUs.",
         "At this load 14 GPUs keep up, so throughput holds at about 42,000 tokens per second. "
         "Each GPU now carries more requests and experts per step, so requests take about 50% "
         "longer to finish.",
         "Each failed rank restarts off the serving path and rejoins 3.4 to 4.9 minutes after "
         "its crash, pausing output about 0.6 seconds. None of either run's plain requests "
         "failed.",
         "The second crash came while the first replacement was still starting. What about "
         "three?",
         EXTRA,
         "Jobs 9551528 and 9558544 each ran the final build, then main with the same MLA decode "
         "fix an hour later, on the same four nodes and seeded requests, and the chart shows the "
         "first. The second, on other nodes, gave the same picture, a 228 s restart failing 24% "
         "against none, back in 2.7 and 2.3 s, but its replacements took 4.8 and 4.9 minutes "
         "to rejoin.",
         "Gray was relaunched by a script the moment the GPUs were free, its best case. Its "
         "229 s are 54 s to relaunch, including 7.6 s until the GPUs were free, 61 s of "
         "weights, and 114 s of KV sizing and two CUDA graph captures.",
         "The green run's two crashes are the first of five faults in a 52-minute run, and "
         "none of its 130,664 requests failed. The spikes after each dip are requests that "
         "waited through the pause catching up."])

    d.code(
        "How to use it",
        "# config.yaml\n"
        "enable_wide_ep_fault_tolerance: true\n"
        "enable_attention_dp: true\n"
        "enable_chunked_prefill: true\n"
        "kv_cache_config:\n"
        "  use_kv_cache_manager_v2: true\n"
        "\n"
        "# on node 0: one supervisor per node\n"
        "export TLLM_FAULT_TOLERANCE_SHARED_SECRET=$(openssl rand -hex 32)\n"
        "export TLLM_FAULT_TOLERANCE_RENDEZVOUS=node0:29600\n"
        "mpirun --enable-recovery --map-by ppr:1:node \\\n"
        "  -x TLLM_FAULT_TOLERANCE_SHARED_SECRET -x TLLM_FAULT_TOLERANCE_RENDEZVOUS \\\n"
        "  trtllm-llmapi-launch trtllm-serve <model> --config config.yaml",
        ["To turn it on, add one flag, enable_wide_ep_fault_tolerance, with the features on the "
         "slide plus the overlap scheduler and CUDA graphs sized for bigger degraded batches. "
         "EPLB and the parallel sizes are set as usual.",
         "On one node, plain trtllm-serve is enough, since the server starts a node supervisor "
         "that launches the other ranks and replaces a failed one.",
         "On several nodes, mpirun's --enable-recovery starts one supervisor per node, and "
         "startup refuses a launch without it, since the first exiting rank would end the job.",
         "It needs GB200 NVL72 with every rank in one multi-node NVLink domain, and admits "
         "DeepSeek-V3 and R1, Qwen3-235B and MiniMax-M3.",
         "Then watch /fault_tolerance_status or the Prometheus metrics. Degraded with pending "
         "replacements retries automatically, a given-up replacement needs an operator and "
         "--rejoin-node, and failed means submit the job again.",
         "Losing rank 0, node 0 or the authority still ends the deployment, as does a node 0 "
         "stall over about 30 seconds. That's the talk.",
         EXTRA,
         "Give /dev/shm room for the host copies, about 92 GiB per node on four DeepSeek-R1 "
         "nodes, or 366 GiB with online EPLB. Spare slots need no setting. It also needs Open "
         "MPI 5, GDRCopy for online EPLB, and "
         "on Slurm --no-requeue, so a requeue can't start a second deployment.",
         "The LLM API takes the same flag, and a max_seq_len of at most max_num_tokens can "
         "replace chunked prefill. The docs page is wide-ep-fault-tolerance.md under features.",
         "We measured the final code on 16 GPUs, and 32 GPUs only on an older build. CI runs "
         "rank loss and rejoin for Qwen3-235B and MiniMax-M3.1-Flash with DSpark on 4 GPUs."],
        size=54)
