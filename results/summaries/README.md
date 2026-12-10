# Phase 1 result tables

Derived from the raw run logs by `analysis/metrics.py`. The raw run directories (`requests.jsonl`, `tasks.jsonl`, `system.jsonl`, `manifest.json` per run) are not in the repo because of their size (~265 MB) and are available on request.

| File | Contents |
|---|---|
| `E<n>/runs.csv` | One row per run: config, validity, and every metric (task latency p50/p95/p99, queue/model/tool time, throughput incl. steady window, TTFT, decode and prefill rates, cache hits, recomputed tokens, peak VRAM, KV reserved vs used, failures by type, policy overhead). |
| `E<n>/summary.csv` | One row per config: median, min and max of each metric over valid reps. |
| `E<n>/exclusions.csv` | Runs left out of the summary and why (empty: all 171 runs were valid). |
| `E2/best_k.json` | Best fixed K per workload, the tuned baseline for Phase 2. |
| `E7/rows.jsonl`, `E7/summary.json` | E7 microbenchmark: one row per measurement, and the median per point. |

`run_dir` columns are paths on the measurement machine (`C:\llm\results\runs\...`).

Regenerate: `python -m analysis.metrics E<n>` writes `results/E<n>/`; copy the files here.

# Phase 2 result tables

| File | Contents |
|---|---|
| `phase2_tuning.json` | Dev-seed tuning (PT1: P2's `ttl_beta`; PT2: P1's `headroom`), the fixed selection rule, and the chosen values (β = 8, H = 32768). |
| `phase2/runs.csv` | One row per eval run (PE1 + PE2, seeds 2000/2001, 80 runs): config, validity, every metric above plus fairness (large/small task ratio) and policy stats (TTL releases, evictions, growth-blocked requests). |
| `phase2/compare.csv` | One row per workload x config: mean over eval seeds, and the per-seed ratio to FIFO at the best fixed K (mean, min, max). |
| `phase2/exclusions.csv` | Excluded or missing runs (empty: all 80 runs were valid). |

Regenerate: `python -m analysis.phase2` (writes these files directly, plus the report table and figures).
