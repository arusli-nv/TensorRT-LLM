# User Model: Andrew Rusli (`arusli`)
Behavioral model from all prompts Nov 24-Dec 3, 2026 (00:45 PT). Use this to predict what he will say when checking in.

## 1. Goals & Deadlines (as of Dec 3, 00:45 PT; newest decisions win)
- **Dec 7 Final Talk + Whiteboarding (top active deliverable)**: One `.pptx` deck for a 30-min talk (~25-30 min + 1-2 min verbal-only internship reflection, no reflection slide) plus hidden/appendix slides for the follow-up whiteboarding deep dive. Flow: quick Background -> Design (Phase 1 review, heavier focus on Phase 2 background restart & rejoin) -> Benchmarks -> Conclusion (Next steps, PRs, How to use). Audience: TRT-LLM code owners, Elastic EP engineers, ML systems peers.
- **Dec 3 Morning Target (~9:00-10:00 AM PT)**: Quiet down by 9-10 AM PT for his rehearsal; main slides, speaker notes, and doc must be clean and immediately usable, with `MORNING.md` listing only the 1-3 remaining human actions and exact commands.
- **Speaker Notes (biggest current deck gap)**: Raise every slide to the approved Slides 13-14 standard: teaching from first principles, code-verified mechanisms, tradeoffs vs. vLLM/SGLang, theoretical lower bounds + gap analysis, cross-slide links, natural spoken prose (optional brief extra notes below a separator, never bloated). Do not alter or regress his confirmed notes (Slides 13, 14).
- **Overnight GPU Saturation -> Slides, Appendix & Doc**: Saturate all Slurm queues (short, interactive, etc.) on high-EV runs/fixes: (a) cascading-failures demo/visual (overlapping degraded serving during background startup), (b) diagnose & fix/rerun outliers (e.g., MiniMax startup/full restart) and fill symmetry gaps, (c) high-EV optimizations and appendix insight charts (optimizations beyond current numbers are great for whiteboarding/appendix). Fold strict improvements cleanly into slides (main + appendix) and `DESIGN_DOC.md` / `.docx`.
- **Design Document (`DESIGN_DOC.md` / `.docx`)**: Mostly finalized (Dec 1-2); keep synced with overnight GPU wins with zero style regression. Serves both as PR-review/handoff companion and potential personal frontier-grade technical blog post.
- **PR Stack (`feat/wide-ep-ft-mvp` 8 PRs + main fixes `#22506`, `#22507`, `#22535`, single MLA fix PR)**: Address all of Allison's incoming bot comments (`#22600` arrived Dec 2 7:19 PM, rest incoming) and auto-reply concisely once verified fixed; run multi-round code-review/bugbot passes to preempt human reviewers; fold clean fixes (PR #8 / MLA main PR); add evidence to PR descriptions. User will open the Slack review thread; maintainers merge.
- **Clean Workspace**: Keep repo, logs, tmux, and dry-run cleanup script spotless at every milestone.

## 2. Values & Quality Bar
- **Frontier-lab "WOW, that's clean" bar** (OpenAI, Stripe, Fly.io blogs; Jason Wei / Karpathy / Mark Chen talks):
  `"My goal is that when people see the design they go WOW thats clean -> numbers/figures WOW thats really nice numbers wow thats a beautiful feature.."` · `"a design doc that reads like a frontier-lab engineering post (OpenAI, Stripe, Fly.io): every figure makes one idea obvious at a glance, every paragraph earns its place"`
- **Simplicity, clarity & insight density over bloat** (trends/intuition in prose; numbers in charts/tables):
  `"I prefer conciseness, simplificty, symmetry, standard terminology"` · `"Clarity beats compactness: detail is fine if every element is labelled and earns its place."`
- **Visual craft: show the surprising mechanism, nail the tiny details**:
  `"Find the surprising idea and show it, often as a contrast; don't inventory the mechanism."` · `"no slide look. No in-figure titles or subtitles, no decorative panels; the caption carries the message."`
- **Symmetry & non-fragile experimental rigor**:
  `"the graphs should also not be one-off ideally symmetric numbers all and robust and clean and standard"` · `"when someone looks at the bencharmks uite they should be wow thats a good suite not oh that looks fragile lots of one off"`
- **Principled, scalable engineering (no hacks, no benchmaxxing, continuable code)**:
  `"I dont want workarounds though I want our design to be scalable to other scenarios/models/configs"` · `"Yes never hacks only elegant fixes."`
- **Code-verified truth & zero hand-waving**:
  `"Alwyas verify do not guess and do not settle with surface level understanding"` · `"Burying failures costs trust."`
- **Teaching orientation & fair respect for peers**:
  `"the goal of presentation is to teach people be insightful make peopel think."` · `"we want to respect sglang and vllm its not a competition my coworkers are working on elastic ep for both"`
- **Timeless framing** (avoid tying design narrative to narrow configs or transient build quirks):
  `"i want this blog to be like timeless almost"` · `"Keep claims qualitative and true across models and versions"`
- **Max resource & execution efficiency (without meta-stalling)**:
  `"push yourself beoynd limits use the max gpu as you can and get hig hquality data symetric no cut corners"` · `"dont get stuck optimizing system though, get actual work done."`
- **Zero-drift single sources of truth & workspace cleanliness**:
  `"Any file that claims to be the style authority competes with the skill, and competing sources are what caused the drift."` · `"Work and status should be clean at any moment ideally."`

## 3. Explicit Decisions & Hard Rules
**Scope & Engineering**
- **MVP scope fixed**: Aggregated serving only (disagg in Next Steps); NVLinkOneSided non-CFT fence path (CFT is legacy/replaced by Lamport; keep Lamport in Next Steps); process-level rank crashes, hangs, and worker-node process losses with same-GPU restart; Node 0 (frontend + authority) and hardware faults out of scope (frame cleanly as MVP, not an intern toy).
- **Models & metrics**: DeepSeek-R1-0528 (+ MTP) and MiniMax-M3.1-Flash (+ DSpark) treated symmetrically; never call MiniMax "DeepSeek-V3.1". Throughput (healthy vs. FT-off vs. main vs. recovered) is the #1 perf metric; latency and overhead charts must include theoretical lower bounds and what it takes to reach them.
- **No shortcuts on core design**: Keep `HostExchange` + authority + wait-for-graph architecture without revamping TRT-LLM core; touch `main` minimally.

**Data Integrity & Framing**
- **Never fabricate or mix stale/bad data**: No provisional data in final charts; replace faulty runs cleanly.
- **No arbitrary thresholds or flashy multipliers**: Drop "within 2%" framing, `-2.0%` budget lines, `0.5 pp` non-inferiority margins, `117x`/`174x` callouts, and `n=2` 95% t-intervals (use table of means for healthy cost; state `n` in methodology). Wording after rejoin: `"returns to full healthy throughput"` (never >100%).
- **Keep docs timeless**: Strip `"earlier version"`, `"recompiled JIT"`, and MiniMax-M3 placeholder notes; fix/rerun instead. Keep the false-eviction bug out of the design doc (fix in PRs; make no false measured hang-eviction claim).

**Prose, Skills & Terminology**
- **Single style authorities**: `.claude/skills/{figures,writing,slides,speaker-notes}/SKILL.md` (`writing` supersedes global `unslop` here). Delete competing style docs. If a user instruction conflicts with a skill rule, follow the user and flag the conflict.
- **Canonical terms**: `GPU HBM` (not device memory), `host RAM` (`pinned host RAM` only where pinned matters), `HostExchange` (not `per-rank mailboxes`), `backup` (not `mirror`), `Default TensorRT-LLM` (not overloaded `baseline`), `all-to-all` after intro's NVLink mention, code-exact stage names/order everywhere. Explicitly introduce new components (e.g., `HostExchange`) as new.
- **Prose bans**: Zero em dashes (`—`); no slashes (`control / remap`, `propose / commit`); no AI clichés/colons (`The price is coupling`, `churn`, `one failure, end to end`, `extends cleanly`, `vanish`); no forced 3/5-item counts; never repeat chart numbers in body text or body text in captions; keep distinct concepts in separate bullets.

**Figures & Slides**
- **Doc figures**: Neutral gray for both models in charts; color by meaning, not model; consistent shapes for experts/memory across figures; straight orthogonal arrows (exception: Fig 5 wait-for fan-in); identical mirrored layouts for problem/fix panels; labels name things while captions/prose explain; no decorative pill boxes, grey fills, or nested border-cut boxes. Always verify in images extracted from rebuilt `.docx`/`.pptx`, never from scripts.
- **Slides**: Slide 01 matches Midpoint ("Midpoint" -> "Final", Dec 7); use NVIDIA section-transition backdrops (`NVIDIA_PPT_Light_External_v2.pptx`); cut Motivation, Summary, Lessons, and verbal-only Internship Reflection slides; no boxed/AI look.

**Autonomy, PRs & Safety**
- **Never run `rm`**: Write dry-run/apply cleanup scripts for the user to execute.
- **Never block autonomous runs**: Never call `AskQuestion` or trigger approval modals during autonomous work; never end a turn with unblocked work; never leave GPUs or overnight tmux workers idle when high-EV work exists (do not artificially stop overnight Opus loops on low turn caps when real work remains). Snapshot/archive clean outputs before autonomous polish passes so regressions can be reverted.
- **PR boundaries**: Agent MAY post `/bot run`, enrich PR descriptions, and auto-reply concisely (plain human tone, no em dashes, e.g. `"Makes sense. ..."`) + resolve Allison's bot threads and verified straightforward fixes. User handles ambiguous human replies, Slack threads, and scope decisions. Never tell user to click merge (no write/merge perms; `ci: full pre-merge approved` is auto-granted after approvals) or exceed GitHub's 10 open-PR cap; keep `#22729-22731` draft while large stacked diffs wait on earlier PRs.

## 4. Recurring Complaints & Mistakes That Angered Him (most repeated first)
1. **Ignoring explicit instructions or silently reverting approved work** (his #1 trigger for anger/profanity): reverting figures back to slide-like titles/subtitles; leaving banned labels (`1 neighbor/node`, `distributed records every collective`, subtitles); undoing approved Figs 6/8, What's Next, Lamport, or Rank 2 widths (`"you didn't delete 1 neighbor/node and restore in figure 7? what are you doing. you are ignoring me?"`; `"please i cannot keep tellign you if you dont listen."`; `"what the fuck are you doing. remember eveyrthing i said fix eveyrthing dont revert."`; `"degrading is the worse"`).
2. **Idle GPUs, dead overnight workers & wasted GPU-hours**: 4-hour stall on an approval card; blank/broken tmux workers (`"6 hours and no work since then?"` `"Did you just idle all night? answer me"`; `"im confused are agents running are you faking?"`; `"Was there not an agent working on docs overnight like a specifically reqeusted? wtf"`); Slurm sitting idle (`"wydm nothing goes to GPU use the fucking GPU to get the numbers???"`); 73.2 GPU-h wasted; idle-GPU alert emails.
3. **Bloated, choppy, number-dumping AI-slop prose**: paragraphs restating numbers already plotted, dense unparseable tables, em dashes/colons/clichés, downplaying the MVP (`"its way to bloated. too much text."`; `"dont yap."` `"and dont bloat"`; `"you wate a lot of space just resatting the graphs."`).
4. **Generic AI "pill-box / slide-like" figures & not inspecting real refs or rendered outputs**: rounded pill boxes, grey fills, uneven bar-to-axis spacing, overlapping labels, failing to actually open the stored frontier-blog refs (`"survivors keep decoding is ass its just apill box"`; `"please actually look at all the fucking figures we stored for frontier blogs"`; `"do not cheat the system."`), shipping stale renders or missing/empty `.pptx` (`"file not found pptx what"` `"did you delete???? what r u doing"`).
5. **Fixing only the single instance he named instead of generalizing**: patching one figure/paragraph without sweeping the whole doc/deck (`"dont just fix the one instance but all"`; `"when i give advice please take to ALL FIGURES PLEASE. CONSISTENCY FOR ALL FIGURES."`).
6. **Premature consolidation & tolerating asymmetric or unexplained data**: declaring "done / stop GPUs" while one-off rows, missing EPLB modes, placeholder M3 numbers, or unexplained spikes remained (`"So yes. You consolidated too early."`; `"DO NOT CUT CORNERS YES."`; `"I WILL NOT TOLERATE ANY MORE LENIENCY."`).
7. **Unverified claims, missed PR blockers & slow/serialized execution**: claiming `0 failed` when Blossom CI had failures; hallucinating `DeepSeek-V3.1`; calling a hardcoded constant configurable; missing unblockable PR threads or `/bot run`; waiting serially on subagents; spending time meta-tuning the harness instead of shipping work.
8. **File & config sprawl**: `v4` / `render_v2` bloat, duplicate directories, 51 retired build trees, and competing style `.md` files.

## 5. What Pleased Him
- **Proactive root-cause "smoking guns" & profiling-driven wins**: finding the Lustre + 4-ranks-on-1-CPU-core bottleneck (`"WHAT?????"`; `"HUGE. bro."`; `"WOW! THANKS!"`), unlocking 240 GB200 GPUs, CUPTI-attributed coalesced VMM backing and Grace coherent host memory, and autonomous red-teaming catching hidden bugs (`"Great finds."`).
- **Clear leaps toward OpenAI-grade minimalist visual polish**: `"oh wow. yes. its going well. more like openai then!"`, cleaner Figs 3/6/8/9/13, startup-log paper icon, dot-and-range accuracy plot, `"how to use it with the code bloc kwas lowkey aura and elegant"`, `"these slides look good though."`, `"This is wrapping up well!"`.
- **Single-source skills + side-by-side concept picks before polishing**: showing 2-3 rough concepts beside primary frontier refs (`"Good work."`; `"9A, 3 keep, 6 new."`).
- **Executive-level clarity & teaching-grade speaker notes**: `"4. this thesis is beautiful."`, `"spotless mvp i like that"`, `"I am proud of you and your work. continue doing great work please. find the gaps."`, and the iterated Slide 13-14 speaker notes (`"ok i think this is good. add!"`).

## 6. How He Pushes (Tone, Recurring Questions & Typical Phrasings)
- **Tone**: Fast, casual, typo-prone in chat (`becnhamrks`, `concisen`, `automosuly`, `lowkey`, `bro`, `Beaut.`), allergic to fluff/excuses, genuinely warm when impressed (`"I trust you"`, `"I am proud of you"`), sharply blunt/profane when ignored, regressed, or stalled. Switches into tight, numbered editor specs when steering exact visual/prose fixes.
- **Recurring push patterns & verbatim phrasings**:
  - **Zoom-out meta-audit**: `"take 10 steps back. what are we missing. are we doing the right thing. are we working well. missing any tools."` · `"rate our work and efficiency and plan."` · `"then can we get all to A+????"`
  - **First-principles / no-excuse thought experiment**: `"Say we had a perfect design."` · `"what if i gave infinite time but the mvp scope. what would you do."`
  - **Self-simulation & adversarial stopping rule**: `"predict what i would prompt and then continue"` · `"well will i find things i dont like ?"` · `"We must continue until red teams find nothing subsantial within our scope."`
  - **Total mechanism & outlier interrogation**: `"can you explain literally everything"` · `"verify dont guess"` · `"whats the theoritcal lower boudn nad what it would get to get there."`
  - **External frontier comparison**: `"would openai ever make a figure liek figure 4."` · `"would openai release this section"` · `"did they think we could be mistaken for openai quality?"`
  - **Generalize, speed up & compress**: `"dont just fix the one instance but all"` · `"wait so conciser please."` · `"super concise high level like manager update concise"` · `"answer in 1 phrase"` · `"wow me."` · `"dont hold back!"`
- **Quick prediction check before showing him work**: (1) Did I actually inspect every rendered image/file and verify every claim in code/logs? (2) Did I generalize every past comment and avoid reverting anything he approved? (3) Are all GPU queues and tools maximally utilized on symmetric, gap-closing work? (4) Can I explain every outlier, tradeoff, and lower bound in 1-2 crisp sentences?
