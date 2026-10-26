# SPEC-FRONTIER-REPAIR — make every frontier minimum hold on the full test set

Same rules as `icons/SPEC-FRONTIER.md` (read it and `icons/sweep/RESULTS-FRONTIER.md`, `frontier_experiments.py`).
Work only in `.` on `icons/merged`. CPU only (`CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES=
ROCR_VISIBLE_DEVICES=`), at most 8 workers total, download nothing, never touch `.`, read-only on
`<icons-archive>`. Do NOT modify or delete existing results in `icons/sweep/results*/` (including
`results-frontier/`) or existing CSV/RESULTS files except as stated below. Commit when done.

## Why

The subset search used 100 samples, so its 1 pp tolerance is one sample. 9 of 24 final joint formats failed the
full-test tolerance (8 non-collapsed): LIF N128 s15/s17, SiLIF N512 s9/s15, SiLIF N128 s9/s17, adLIF N512 s17,
adLIF N128 s9 (plus collapsed adLIF N512 s9). A frontier whose "minimum" fails the stated tolerance cannot be reported.

## R1 — full-test repair

For each failing row (including the collapsed one, flagged as before): starting from its final joint format, on the
FULL test set (`sample_ids_full.json`), raise ONE field by one step of {6, 8, 10, 12, 14, 16, 20, 24, 32} at a time,
choosing the field whose single-field subset margin was smallest (same rule as the joint repair in B4; break ties by
the field with the most bits removed from headline), re-run, and repeat until full-test accuracy ≥ headline full-test
accuracy − 1 pp. Never exceed the headline width of a field. Record every step (fields, neuron_bits, accuracy) in
JSON under `icons/sweep/results-frontier-repair/`. Reuse existing full-test JSONs where a config was already run.
Measure wall time first and state the estimate; if > 12 h, do N512 first.

## R2 — C-SiLIF reduced-width reference mismatch

RESULTS-FRONTIER.md says the independent Python fixed reference does not reproduce the compiled C-SiLIF plugin spike
train at reduced mixed widths (it does for LIF/adLIF/SiLIF). Find out which side is wrong. Compare the two
step by step on one sample for the C-SiLIF N512 s9 final format until the first divergent value; cite file+line of the
cause. If it is a plugin bug, fix it, add a ctest that fails before the fix, and re-run every C-SiLIF frontier run
whose results depend on it (subset + full) into `results-frontier-repair/csilif-rerun/`. If it is a reference bug,
fix the reference and show agreement. Either way report the first divergence and the fix.

## R3 — report

Write `icons/sweep/RESULTS-FRONTIER-REPAIR.md` and `frontier-repaired.csv` (same columns as `frontier.csv` plus
`repair_steps`, `repaired`), with: per-type × N final formats that all pass on full test, neuron_bits, neurons per
core (split-49, unified 140/700), headline vs minimum full accuracy mean ± sd over non-collapsed seeds, whether the
capacity ranking (LIF > CSiLIF > SiLIF > adLIF in split-49) still holds, exact commands, wall time, tests
(`pytest icons/sweep/test_sweep.py`, `ctest`) and anything unverified. Leave `frontier.csv`/RESULTS-FRONTIER.md as
the historical record; add one line at the top of RESULTS-FRONTIER.md pointing to the repair report.

## Amendment (coordinator, 2026-10-26 13:10) — resume, cap the ordered walk, finish N128

The first worker exited at N512 step 6 with no processes left (completed step JSONs are on disk; steps 7–10 have
arch YAMLs but no results). Resume from disk, never recompute a completed JSON. Run long drivers under
`nohup`/`setsid` with logs in `results-frontier-repair/logs/` so they survive your own session ending.

1. **Cap.** If a row has not passed after 6 ordered steps, stop the ordered walk and run ONE "state-at-headline"
   config: the row's current fields with every state field (adLIF/SiLIF u,w; LIF u; C-SiLIF u_real,u_imag) at its
   headline width. If it passes, that is the row's repaired format (record `repair_rule: state_at_headline`). If it
   fails, the row's minimum is the full headline format (`repair_rule: headline_fallback`, use the existing headline
   full-test accuracy, no new run). Apply now to adLIF-N512-s17.
2. **Collapsed rows are not repaired** (adLIF-N512-s9 pre-collapse): stop, record `repair_rule: collapsed_not_repaired`,
   keep its last measured step; it stays excluded from means as before.
3. Then run R1 for every failing N128 row (LIF s15/s17, SiLIF s9/s17, adLIF s9) with the same rule and cap.
4. Then R3 (report + `frontier-repaired.csv`), including how many rows used each `repair_rule`, and commit everything
   (the uncommitted reference/run_sweep/test changes from R2 included, after `pytest` + `ctest` pass).
