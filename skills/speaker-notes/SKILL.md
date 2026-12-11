---
name: speaker-notes
description: Write the speaker notes of the Wide-EP fault-tolerance talk (design/slides/talk.py) so they teach, are verified against the code, and read as natural speech. Read before writing or editing any speaker note.
---
# Speaker notes

The talk teaches. Each slide leaves the audience understanding why the mechanism has to exist, how it works,
and what it costs, in words the speaker can say out loud. The user's own values, from their corrections:

- Insight over inventory. Explain conditions, causes and mechanism, not a list of facts on the slide.
- Natural speech. Sentences the speaker would say ("Crashes are the simple case."). No "Label:" bullets,
  no arrows, no mid-sentence colons, no parentheses, no em dashes. Plain words (unslop).
- Concise. 5 to 8 bullets, one idea each, in speaking order. Cut anything the speaker would not say.
- Fair to others. vLLM and SGLang are described accurately and charitably: say what they do and why it works
  for them. Never imply they are wrong or buggy unless a source shows it.
- Honest about limits. Frame the current choice as what works today (it is an MVP), state its cost plainly,
  and turn the gap into a concrete next step. Never overstate; a tried-and-failed value is said as such.
- Define a term in place when the audience may not know it (per-peer timeout, sink of a graph).
- Core ideas only. Keep every insight that explains the design (why, how, the condition, the trade-off);
  move implementation details that would distract (packet formats, tests that prove a detail, exact
  thresholds) to the design doc. Test: would the audience lose the idea without it?
- Length follows density: about 1 minute for a simple slide, up to 2 for a dense design slide.
- Every effect gets its mechanism in a clause ("every wait ends at once" says how: the authority sets a flag
  the wait loop checks). The mechanism is what gives the audience the mental model.
- Say a problem's cost in what the design values: added latency to detect, latency to rebuild, failed
  requests, manual steps, healthy-path cost.
- No phrase that can be read two ways ("a failure can't take it back"); say what happens to what, and why
  that is good.
- Every comparison names its baseline ("slower than MPI, the default"), its scope (which sizes were
  measured), and its cause.
- For each alternative, one bullet each: can we do it, what would it cost us, and does it give up anything
  we value (no failed requests, automatic rejoin, healthy cost, porting effort). Keep vLLM and SGLang in
  separate bullets.
- For "X could work if it supported Y", say how big the gap is and which part is the hard one.
- For a hardware requirement, say why it is needed and whether the feature already requires it.
- Two parts per slide: the script (what the speaker says), then, after the `EXTRA` marker in talk.py
  (rendered as a blank line and "Extra notes:"), backup bullets for Q&A: exact numbers with job ids, sources,
  edge cases, the alternatives' details. At most three short bullets: only the answers to the questions the
  audience is most likely to ask; the rest stays in the design doc.
- Alternatives get the main idea, not their measurements: one or two sentences each, numbers only when the number
  is the point.
- Depth: this is the first of two talks; the second goes much deeper. Still keep as much technical substance
  (mechanisms, numbers, trade-offs) as fits the time; cut wording, not technicals.
- Limits in the talk are the design's real trade-offs (the 60 s hang wait, rank 0 unsurvivable). A fixable
  implementation cost (the request-burst push layout) goes to the PR follow-ups, not the notes.
- Name the actor: "in our design, the authority ..." rather than "so the authority ...".
- Every bullet stands alone: name the concrete case it is about ("rank 0 handing out new requests"), not an
  abstract word ("a round"), so a listener who missed the previous bullet still follows.
- Make the valence explicit: when a property is a strength (ours or theirs), say so and what it buys ("this is
  where keeping the data pays off: ..."); when it is a weakness, say what it costs. Never leave the listener to
  infer whether a fact is good or bad ("nobody undoes" alone is unclear).
- When contrasting with another system, say why it works for them and why the same move fails for us, in one
  bullet ("safe for them because each engine owns its requests; for us ...").
- Compact wording, all ideas kept: put a problem and its fix in one bullet, give each alternative one or two
  sentences, drop restatements and filler clauses. Cut words before ideas. Target: at most two short sentences
  per bullet, about 30 words; the user asked "conciser" on every draft over that.
- Self-check before showing a draft: read each bullet as a newcomer and ask "about what?", "how?", "why not
  theirs?". Fix every gap first, so the user's review finds nothing.

## Step back first
Before drafting, take three steps back: what problem does this slide solve, from first principles (what must be
true for correctness, what a failure breaks)? Read the code path the slide describes (the current branch, not
memory or old notes), then the record. Draft only after the mechanism is understood end to end; iterate
privately (draft, self-check against every rule, red-team, redraft) so the user sees a near-final version.

## Questions to answer before writing a slide (do the analysis, then write)
1. What problem forces this mechanism? What breaks without it, with a concrete example?
2. How does it work, mechanically? How does each actor know what it needs to know?
3. Why this way and not the obvious alternative? What did we try, and why did it lose (DESIGN.md section 15,
   evidence table)?
4. What do vLLM and SGLang do here, and why does that work in their architecture? Verify in their source.
5. What is TensorRT-LLM-specific about the condition (rank 0's request broadcast, lockstep SPMD, MNNVL)?
6. Is our choice right, honestly? Its cost, its limit, and the next step that removes the limit.
7. Which one or two numbers carry the point? Drop the rest.

## Verify
- Every claim against code (`git show wide-ep-ft/H-follow-ups:<path>` for the measured stack, origin/main for
  main), DESIGN.md, DESIGN_DOC.md, or the other project's PR or blog. No number without its source.
- Note where the record is silent (for example, what held the GIL); do not fill the gap with a guess.
- Old notes and the design doc carry stale or wrong numbers (Dec 2 pass: 9.5 vs 9.3 GB, "one word per rank",
  a replacement "shorter" than a restart it equals). Recompute each number from the chart's own data file, and
  say an inferred value as inferred (a marker placed by a rule, not a logged time).
- The same fact must read the same on every slide (rejoin pause, who restores, what needs an operator); after
  editing one slide, grep the others for the same number or claim.

## Shape
- Open with the problem or question, in one sentence.
- Then the mechanism, then the condition that makes it necessary here, then the comparison, then cost and
  next step. Skip a part the slide does not need.
- No "Takeaway:" line; the bullets carry the point.

## Process
Draft one slide, show it to the user, fold each comment back into this file as a rule, then apply the rules
to every other slide. Edit notes in `talk.py` with StrReplace and rebuild the deck.
