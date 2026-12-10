"""Pick the Phase 2 knobs from the DEV-seed tuning sweeps (PT1, PT2) and write them into the EVAL sweeps
(PE1, PE2) before those run. The rule is fixed in advance (decision 2026-12-09) so the choice is not
made after looking at eval results:

    ttl_beta (P2/P12): among configs whose runs are all valid with no failed task, maximize the geometric
                       mean of tasks/min over the PT1 workloads; within 2% of the best, the lower
                       geometric-mean p95 wins.
    headroom (P1/P12): same rule over PT2; within 2%, the LARGER headroom wins (safer against overflow).

Writes results/summaries/phase2_tuning.json (the per-config numbers and the choice) and sets `ttl_beta` /
`headroom` in the `base:` line of configs/experiments/PE1_bestk.yaml and PE2_usage.yaml.

Usage: python -m experiments.tune_select [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from analysis.metrics import REPO, collect, experiment_run_dirs, resolve_experiment

TIE = 0.02


def _gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs and all(x and x > 0 for x in xs) else None


def score(exp: str, knob: str, results_dir: Path) -> dict:
    rows, excl = collect(experiment_run_dirs(resolve_experiment(exp), results_dir))
    by = {}
    for r in rows:
        by.setdefault(r[knob], []).append(r)
    table = {}
    for v, rs in by.items():
        ok = all(r["valid"] and not r["tasks_failed"] for r in rs)
        table[v] = {"ok": ok, "runs": len(rs), "tpm_gmean": _gmean([r["tasks_per_min"] for r in rs]),
                    "p95_gmean": _gmean([r["task_p95_s"] for r in rs]),
                    "by_workload": {r["workload"]: {"tpm": r["tasks_per_min"], "p95": r["task_p95_s"],
                                                    "failed": r["tasks_failed"]} for r in rs}}
    return {"table": table, "excluded": excl}


def pick(table: dict, prefer_larger: bool):
    cands = {v: t for v, t in table.items() if t["ok"] and t["tpm_gmean"]}
    if not cands:
        return None
    top = max(t["tpm_gmean"] for t in cands.values())
    near = {v: t for v, t in cands.items() if t["tpm_gmean"] >= (1 - TIE) * top}
    if prefer_larger:
        return max(near)
    return min(near, key=lambda v: (near[v]["p95_gmean"] or float("inf"), v))


def set_base(yaml_path: Path, key: str, value) -> None:
    text = yaml_path.read_text(encoding="utf-8")
    m = re.search(r"^base: \{(.*)\}$", text, flags=re.M)
    items = [x.strip() for x in m.group(1).split(",") if x.strip() and not x.strip().startswith(f"{key}:")]
    items.append(f"{key}: {value}")
    yaml_path.write_text(text[:m.start()] + "base: {" + ", ".join(items) + "}" + text[m.end():], encoding="utf-8")


def main() -> None:
    from runner.server import load_local

    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    results_dir = Path(load_local()["results_dir"])
    ttl = score("PT1", "ttl_beta", results_dir)
    hr = score("PT2", "headroom", results_dir)
    beta, head = pick(ttl["table"], prefer_larger=False), pick(hr["table"], prefer_larger=True)
    out = {"rule": __doc__.split("Writes")[0].strip(), "ttl_beta": {"chosen": beta, **ttl},
           "headroom": {"chosen": head, **hr}}
    print(json.dumps({"ttl_beta": beta, "headroom": head,
                      "ttl_table": {k: (v["ok"], v["tpm_gmean"], v["p95_gmean"]) for k, v in ttl["table"].items()},
                      "headroom_table": {k: (v["ok"], v["tpm_gmean"], v["p95_gmean"]) for k, v in hr["table"].items()}},
                     indent=1, default=str))
    if a.dry_run:
        return
    if beta is None or head is None:
        raise SystemExit("no valid tuning config; not changing the eval sweeps")
    (REPO / "results" / "summaries").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "summaries" / "phase2_tuning.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    for f in ("PE1_bestk.yaml", "PE2_usage.yaml"):
        p = REPO / "configs" / "experiments" / f
        set_base(p, "ttl_beta", beta)
        set_base(p, "headroom", head)
    print(f"set ttl_beta={beta}, headroom={head} in PE1/PE2")


if __name__ == "__main__":
    main()
