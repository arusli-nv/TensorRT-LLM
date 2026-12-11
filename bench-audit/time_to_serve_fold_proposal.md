# Proposal: fold the local-cache restarts into time to serve (Dec 4 03:40 PT, worker r93; not applied)

The lead asked (03:28) to fold 9588650 and 9588651 into `design/data` and `design/slides/figs/time_to_serve.py`. Not
applied, because the same CSVs feed the doc's Figure 11 (`design/svg_charts.py:109-123`), and the doc and the talk
quote the current values. Changing the data alone would make both contradict their figures, and the worker may not
edit `DESIGN_DOC.md`. Apply the data, the ticks and the text below as one change.

## Data

| file | now | proposed |
|---|---|---|
| `design/data/hero_restart_phases.csv` (R1) | 9551528, one run: 53.7 + 61.5 + 114.2 = 229.5 s | `logs/bench-audit/restart_9588650_restart.csv`, median of 3 local restarts: 48.2 + 76.8 + 112.0 = 237.0 s |
| `design/data/m31_warm_restart_phases.csv` (M3.1) | 9488359, one run: 58.9 + 46.3 + 562.5 = 667.7 s (the 562.5 s is the NFS stall) | `restart_9588651_restart.csv`, median of 3: 47.9 + 47.8 + 140.7 = 236.4 s |

The phases are relaunch, load weights, and KV cache sizing plus graph capture.

Replacement rows (`replacement_startup_phases.csv`, mode none, kind crash), optional:
- Current rows:
  - R1 (9488337): 255.2, 267.4 and 264.5 s; median 264.5.
  - M3.1 (9488340): 208.4, 363.7 and 229.0 s; median 229.0.
- New rows, if wanted:
  - R1 (9588650): 291.4, 277.9 and 285.3 s; median 285.3.
  - M3.1 (9588651): 207.6, 227.7 and 220.9 s; median 220.9.
- I'd keep the current rows. The other 10 cells come from the same failover-matrix jobs, while the new rows come from
  the restart-cache job's FT arm.

`time_to_serve.py:15` `TICKS = (0, 2, 4, 6, 8, 10, 12)` was sized for the 11.1 min bar. Tighten it to the largest
bar after the change; check what `replacement_parts()` sums before choosing.

## Text that changes with it

- `DESIGN_DOC.md:188`: "a full restart takes 3.8 minutes on DeepSeek-R1 and 11.1 minutes on MiniMax-M3.1-Flash".
  New values: 3.9 min on both (237.0 and 236.4 s).
- `DESIGN_DOC.md:155`: "Each full restart is a single run, and DeepSeek-R1's is the one in Figure 2". Each becomes a
  median of three node-local restarts. Figure 2 keeps 9551528 (229.5 s) unless it changes too.
- `DESIGN_DOC.md:5, 7, 194, 218`: check each statement of restart length, and each comparison of replacement with
  restart.
- `talk.py:187` ("3.8 minutes") and `:365-366` ("a full restart of default TensorRT-LLM took 3.8 min"): 3.9 min.
- `talk.py:513-514` ("3.8 or 11.1 minutes ... A DeepSeek-R1 replacement takes about as long"):
  - Both restarts take 3.9 min.
  - An R1 replacement now takes longer than an R1 restart: median 264.5 s with the current rows, against 237.0 s.
  - Part of the reason is that a replacement loads with native checkpoint I/O (`overnight_anomalies.md` section 4).
- `talk.py:677` ("instead of a 4 to 11 minute restart"): "a 4 minute restart".
- `design/data/SOURCES.md`: the provenance of the two restart CSVs. That file is denied to the worker's file tools,
  so this stays with the lead.

The headline is unchanged: serving resumes 2-3 s after a fault, against about 4 minutes for a full restart on
either model.
