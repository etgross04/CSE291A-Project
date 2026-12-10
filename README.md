# CSE 291A Project: Memory-Aware Agent Edge Serving

For my final project, I picked Option 1: Memory-Aware Agent Edge Serving. In this repo, I studied admission and scheduling of concurrent multi-step agent tasks on one 16 GB consumer GPU, an RTX 5070 Ti, running llama.cpp. All slots shared a single KV-cache pool of 65,536 tokens, which serves as the memory budget.

- **Final report:** [`report/final_report.pdf`](report/final_report.pdf). **Phase 1 report:** [`report/phase1_report.pdf`](report/phase1_report.pdf).
- **Baseline:** FIFO admission with a fixed number of slots K. Each task reserves its peak context at admission, and a finished task's slot is erased.
- **Phase 2 policies** ([`runner/policies.py`](runner/policies.py)):
  - **P2, idle-KV release.** A task's slot and KV are freed once its tool call outlasts a time-to-live (TTL). The TTL is β times the time needed to recompute that context.
  - **P1, usage-based reservation.** Tasks reserve what their current request needs, plus admission headroom. If reservations deadlock, P1 evicts a task. The pool can never overflow.
  - **P1+P2:** both together.
- **Headline:** 80 eval runs, all valid, with no failed task. Against FIFO at the best fixed K per workload, the policies gain 17–20% throughput on the long-tool-call trace mix, and P1 gains 13% on blend. They are within ±7% on four workloads and lose 4–15% on short-tool-call agentic mixes. Report Sec. 5 explains why.

## Pinned stack

| | |
|---|---|
| Runtime | llama.cpp `llama-server` b11721 (commit `ff5a23376`), Windows CUDA 13.4 prebuilt |
| Model | Qwen3-8B GGUF Q4_K_M (rev `7c41481`), fp16 KV, flash attention, all layers on GPU |
| Hardware | RTX 5070 Ti 16 GB, Ryzen 9 7900X, 32 GB DDR5 RAM, Windows 11, driver 616.56 |
| Server flags | [`configs/server_baseline.yaml`](configs/server_baseline.yaml): shared KV pool (`-kvu`), `-c 65536`, host prompt cache off |
| Python | 3.12, versions pinned in [`requirements.txt`](requirements.txt) |

Hashes, download commands and the driver setting are in [`docs/environment.md`](docs/environment.md). The required driver setting is "CUDA Sysmem Fallback: Prefer No Sysmem Fallback".

## Repository layout

```
runner/        server launcher, workload generator, corpus slicer, HTTP client, scheduler (FIFO +
               policy interface), agent loop, samplers, single-run entry point (run.py), policies.py
experiments/   run_sweep.py (resumable sweeps), e7_idle_kv.py, tune_select.py, phase2_overnight.sh
analysis/      checks.py (validity), metrics.py, plots.py (Phase 1 figures), phase2.py (Phase 2 comparison)
configs/       server flags, workloads/ (13 mixes), experiments/ (E1-E6, PT1/PT2, PE1/PE2), manifests
scripts/       environment check, runtime probes, VRAM vs context, corpus and trace fetchers, smoke test
tests/         pytest suite (generator determinism, client, scheduler, policies, metrics, checks, sweeps)
results/summaries/  per-run and per-config tables for every experiment (small; see below)
report/        LaTeX and PDF of both reports, figures/, tables/
docs/          environment.md (pinned stack), notebook.md (dated decisions and observations),
               workload_sources.md (trace calibration)
```

## Setup (Windows desktop)

1. Install Python 3.12 and create a venv outside OneDrive. The Makefile assumes this path.
   ```
   py -3.12 -m venv C:\llm\venv-cse291a
   C:\llm\venv-cse291a\Scripts\python -m pip install -r requirements.txt
   ```
2. Download the pinned llama.cpp build and the model into `C:\llm\` (commands in `docs/environment.md`).
3. Copy `configs/local.example.yaml` to `configs/local.yaml` and edit the paths if needed.
4. Set the NVIDIA driver option above for `llama-server.exe`.
5. Check the environment and runtime, then prepare the data:
   ```
   make env probe vram        # environment snapshot, runtime feature probe, VRAM vs -c
   make corpus traces         # fetch + verify the Gutenberg corpus and public traces, tokenize
   make workloads             # generate every workload's tasks.jsonl (deterministic per seed)
   make test                  # 129 tests, no GPU needed
   ```
   On Windows, `make` comes from `winget install ezwinports.make`. You can also run the commands in the `Makefile` directly.

Raw run directories go to `results_dir` (default `C:\llm\results`). Each run directory holds `requests.jsonl`, `tasks.jsonl`, `system.jsonl`, `manifest.json` and server logs.

## Reproducing the results

Every sweep is resumable: rerunning it skips finished run directories, keeps incomplete ones as `*.incomplete-<timestamp>`, and never deletes a failed run. Each run is checked by `analysis/checks.py` and marked VALID or INVALID:
- completed + failed tasks = planned tasks;
- generated tokens = requested tokens;
- sent prompt lengths = intended lengths;
- the server's cache hits = the runner's expectation.

**Phase 1: baseline measurement (171 runs + E7)**
```
make pilots                # 2-3 point pilot of each experiment
make e1 e2 e3 e4 e5 e6     # full sweeps (about 14 h in total)
make e7                    # idle-KV vs batch decode microbenchmark (about 15 min)
make metrics figures       # results/<E>/ tables and results/figures/
```
`results/summaries/E2/best_k.json` holds the best fixed K per workload on dev seeds. It is the tuned baseline for Phase 2.

**Phase 2: policies (92 runs, about 11.5 h unattended)**
```
bash experiments/phase2_overnight.sh
python -m analysis.phase2
```
The overnight script runs four steps in order:
1. **Tuning on dev seed 1000:**
   - **PT1** tunes β for P2 over {2, 8, 32}.
   - **PT2** tunes the headroom H for P1 over {1024, 16384, 32768}.
2. **Selection:** `experiments/tune_select.py` applies a selection rule fixed before any eval run and writes the chosen β and H into the eval configs. It records the choice in `results/summaries/phase2_tuning.json`; the result was β = 8 and H = 32768.
3. **Evaluation on eval seeds 2000 and 2001:**
   - **PE1** runs FIFO pinned at best K, FIFO any, and P2.
   - **PE2** runs P1 and P1+P2.
   - Both cover 8 workloads, including Poisson arrivals at 0.1 and 0.25 tasks/s.
4. **Metrics:** computes metrics for all four sweeps.

`analysis.phase2` then writes:
- `results/summaries/phase2/` (`runs.csv`, `compare.csv`, `exclusions.csv`);
- the report table `report/tables/phase2_main.tex`;
- the figures `report/figures/phase1_findings.pdf` and `report/figures/phase2_relative.pdf`.

A single run can be started directly, for example:
```
python -m runner.run --workload agentic_s2000 --policy p2 --k 8 --pool 65536 --ttl-beta 8
```
`python -m runner.run --help` lists all options.

**Report:** `cd report && latexmk -pdf final_report.tex`

## Results and logs

- **In the repo:** [`results/summaries/`](results/summaries/) has one row per run (every metric, validity, config) and one row per config for E1–E7 and Phase 2. [`results/summaries/README.md`](results/summaries/README.md) describes the files.
- **Raw measurements:** `cse291a_raw_logs.zip` (23 MB; 541 MB unpacked) on the [Releases page](https://github.com/etgross04/CSE291A-Project/releases). It holds every run directory (`requests.jsonl`, `tasks.jsonl`, `system.jsonl`, `manifest.json`, server logs, validity status) for all 263 runs, and the sweep logs. Unzip it, then point `results_dir` in `configs/local.yaml` at the folder: every summary table and figure can be regenerated from it with the commands above.
- **Run paths:** `run_dir` columns are paths on the measurement machine.
- **Lab notebook:** [`docs/notebook.md`](docs/notebook.md) records every decision, surprise, pilot result and exclusion, with dates.
