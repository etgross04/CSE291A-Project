#!/usr/bin/env bash
# Phase 2 data collection, in order (resumable: rerun to continue; finished run dirs are skipped):
#   1. PT1, PT2  tune ttl_beta and headroom on DEV seed 1000
#   2. tune_select  fixed rule -> writes the chosen knobs into PE1/PE2 (results/summaries/phase2_tuning.json)
#   3. PE1, PE2  evaluation on EVAL seeds 2000, 2001
#   4. metrics for every Phase 2 sweep
# Log: <results_dir>/sweeps/phase2_overnight.log
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/c/llm/venv-cse291a/Scripts/python}
LOG=${LOG:-/c/llm/results/sweeps/phase2_overnight.log}
step() { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
step "start commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
for e in PT1_ttl PT2_headroom; do
  step "$e"; $PY -u -m experiments.run_sweep "configs/experiments/$e.yaml" >> "$LOG" 2>&1; step "$e exit $?"
done
step "tune_select"; $PY -u -m experiments.tune_select >> "$LOG" 2>&1 || { step "tune_select FAILED: stopping"; exit 1; }
for e in PE1_bestk PE2_usage; do
  step "$e"; $PY -u -m experiments.run_sweep "configs/experiments/$e.yaml" >> "$LOG" 2>&1; step "$e exit $?"
done
for e in PT1 PT2 PE1 PE2; do $PY -m analysis.metrics "$e" >> "$LOG" 2>&1; done
step "all done"
