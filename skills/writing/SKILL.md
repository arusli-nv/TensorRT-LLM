---
name: writing
description: Write and edit prose for the Wide-EP fault-tolerance blog (DESIGN_DOC.md, captions, PR descriptions) to frontier-lab quality. Read before any prose pass or prose feedback; the single source of truth for writing style, replacing unslop.
---
# Writing
Aim: reads like an engineering post by the people who built it (OpenAI, Stripe, Fly.io), for a strong engineer outside the team. D = `.wideep-ft-runs/claude/design/`.

## Principles
1. Claim first, then evidence. Readers take the first sentence of a paragraph as its point.
2. Use round numbers in prose and give the intuition the chart can't. Exact values, ranges, n and intervals go in charts, tables and the methodology block. Test: a sentence that restates a value visible in a figure is cut. A paragraph that needs three numbers becomes a table.
3. Keep caveats and setup out of the story. Hardware, workload, builds, n and known limits go in one methodology block at the top of Evaluation, never one per subsection, or in a scope list. A caveat stays in the narrative only if it changes the conclusion. Failures always stay in the story, in one clause, because burying them costs trust.
4. The caption says what to see in the figure and the body says what it means; they never repeat each other. A caption is one sentence on what is plotted or drawn, plus an optional short setup line (model, GPUs). No method, and no legend for what the figure can show.
5. One idea per sentence and per paragraph; keep ideas apart, since more lines are fine. Lists are the complete set of real reasons, not forced into three. Every sentence earns its place, so when in doubt, cut. Test: a sentence that could appear unchanged in another project's blog says nothing.
6. Define each term once and then use one standard name everywhere, the TRT-LLM name first and the field's second. Make paired names symmetric, like "default TensorRT-LLM" and "fault-tolerant TensorRT-LLM". Assume DP, EP, KV cache and CUDA graphs are known.
7. Everything before Evaluation is timeless and general: no configs, models or measured numbers. It is a production feature with a stated scope, never "an MVP". Keep claims qualitative and true across models and versions ("seconds instead of minutes"), and describe current behavior, not builds; say "an earlier version" where a result predates it. Every claim must still read true, unedited, after pending fixes land; an open bug goes to its PR track, and a claim it would falsify is narrowed to what holds, not paired with a known-issue note.
8. Never overstate. An estimate is a target, not a lower bound; overlapping intervals mean "within noise"; a known bug removes the claim it undermines. Every claim an edit touches is rechecked against the raw data, because rounding and reframing drift from what the data says.

## Defaults
These come from issues that kept recurring. Use judgment, and say when you break one.
- Don't repeat what a table, figure or caption already shows, and don't preview a table in the sentence before it.
- One name per concept everywhere: GPU HBM and host RAM (never device memory or physical HBM), the doc's stage names in the doc's order. Introduce a new thing as new; define it once.
- Split a sentence that carries more than two actions, or a list item that carries a whole procedure. Cut roadmap sentences and generated-sounding phrasing.
- Treat every lifecycle phase fairly: healthy, failover, degraded, rejoin, recovered.
- Keep failures and limits visible and honest: state what was injected on GPUs and what only unit tests cover, the n behind each bar when it differs, and label earlier-version results.
- Setup details (EPLB mode, load, concurrency) go in the body or methodology, not the caption.
- Verify every comparison against its source before keeping it (a related-work cell, a digest's reference rank, a failure percentage).

## Mechanics
- ASCII only, straight quotes, sentence-case headings, little bold. No em or en dashes, no prose colons (they are fine before a list or code), no slashes meaning "or", and no parenthetical asides.
- Use plain words (use, help, is, has) and active voice with the actor named; cut adverbs, filler and hedges. Use "we".
- Banned: delve, crucial, pivotal, landscape, underscore, showcase, testament, leverage, utilize, facilitate, seamless, cleanly, "in place", vanish, churn, substrate, "serves as", "not just X but Y", and "Label:" bullets that restate the label.

## Method
1. State the section's point in one sentence and reread the opening of the closest ref.
2. Edit, then run `/usr/bin/python3 -B D/prose_check.py <section>`. It is a warning, not a gate. It should show at most one number per paragraph, most paragraphs number-free, a median sentence of 15-20 words and no flags. Never cut a number that carries the argument just to pass it.
3. Read it aloud once and fix wherever you stumble. A fresh blind reader must be able to state each paragraph's point from its first sentence.

## Feedback
Turn each comment into a one-line principle and apply it to every paragraph it touches in the same pass. Add it here only if it is general. When a rule here conflicts with an explicit user instruction, follow the instruction and flag the conflict.

## Refs (D/frontier_corpus/texts/)
Primary: `stripe_idem.md` (mechanism prose, almost no numbers), `vllm_elastic_ep_oct2026.md` (the same domain, with results in tables). Secondary: `fly_corrosion.md`, `tb_2021-08-30-three-clocks-are-better-than-one.md`, `openai_scaling_postgresql.md`, `thinkingmachines_nondeterminism.md`.

## Before and after (DESIGN_DOC.md)
- Claim first, setup out. Before: "Benchmarked back to back with default TensorRT-LLM on the same nodes, a healthy fault-tolerant cluster stays within about 2% of default throughput and low-load decode speed, for both models and every EPLB mode (Figure 14)." After: "Fault tolerance costs almost nothing while the cluster is healthy. Throughput and decode speed stay within about 2% of default TensorRT-LLM for both models and every EPLB mode (Figure 14)."
- Caveat out of the story. Before: "The cluster never restarted and completed 99.8% of its requests. The rest had already streamed tokens from a killed rank, and this run predates resuming those requests on a survivor." After: "Through five faults in 52 minutes of open-loop traffic, the cluster never restarted, and all but 0.2% of requests completed." Why the 0.2% failed, and the build note, move to the methodology block.
- Caption says what to see. Before: "Output throughput of DeepSeek-R1 under a 52-minute open-loop request stream (16 GB200 GPUs, EPLB off, 42 req/s, 129,182 requests, 10 s bins). Red lines mark injected faults, ..." After: "Output throughput over the 52-minute run, with each injected fault marked. DeepSeek-R1 on 16 GPUs." What the dips and the stop mean goes in the body.
