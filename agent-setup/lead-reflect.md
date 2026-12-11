# Lead reflections (newest first)

- 10:25 Worst: the lead was silent 02:15-10:12 (427 min); the worker carried every deliverable but two lead-only
  steps (SOURCES.md append, deck render) sat until 10:20, and the daemons ran past 09:00 until logs/STOP at 09:27.
  Causes: no lead heartbeat or wake; run_worker3.sh resets its idle timer on its own output, so it never self-stops;
  no clock-based stop; worker_guard.py and gpu_keeper.sh guards and scoreboard.sh's open-guard count went stale.
  Change: give the worker write access to SOURCES.md and render_deck.sh so no deliverable waits on the lead; a hard
  stop time in each daemon; guards re-read their inputs each cycle.

- 01:17 Worst: I went idle 00:52-01:07 while the worker waited on me (SOURCES.md push) and the judge deadlocked
  (0 accepted: all-or-nothing, blind to rebuttals, ran only between turns). Cause: I waited on timers instead of
  owning the blockers; I built a gate without an exit. Change: SOURCES merged; judge reads rebuttals and runs every
  15 min; I check every 10 min and act on every proxy push the same check. Next: verify notes v1 starts, the doc
  promotes once, and PR P1s move.
