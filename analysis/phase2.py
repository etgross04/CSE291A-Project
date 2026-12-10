"""Phase 2 comparison: every eval run (PE1 + PE2) against FIFO at the tuned best fixed K, same tasks.

Outputs (rebuilt from raw logs via analysis.metrics):
    results/summaries/phase2/runs.csv          one row per run (all metrics)
    results/summaries/phase2/compare.csv       one row per workload x config: mean over eval seeds of each
                                               metric, and of the ratio to FIFO-best-K on the same seed
    report/tables/phase2_main.tex              LaTeX rows for the report's main table
    report/figures/phase2_relative.pdf/.png    throughput and p95 relative to FIFO-best-K
    report/figures/phase1_findings.pdf/.png    Fig. 1: E7 idle-KV slowdown, E4 pinned vs any, reserved vs held KV

Usage: python -m analysis.phase2
"""
from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from analysis.metrics import REPO, collect, experiment_run_dirs, resolve_experiment, write_csv

CONFIGS = [("fifo", "pinned", "FIFO best-$K$"), ("fifo", "any", "FIFO any"), ("p2", None, "P2"),
           ("p1", None, "P1"), ("p12", None, "P1+P2")]
PLAIN = {"FIFO best-$K$": "FIFO best-K", "FIFO any": "FIFO any", "P2": "P2", "P1": "P1", "P1+P2": "P1+P2"}
WL_ORDER = ["chat", "long_context", "agentic", "blend", "trace_agentic", "trace_agentic_heavy",
            "agentic_poisson_lo", "agentic_poisson_hi"]
WL_LABEL = {"chat": "chat", "long_context": "long ctx", "agentic": "agentic", "blend": "blend",
            "trace_agentic": "trace", "trace_agentic_heavy": "trace heavy",
            "agentic_poisson_lo": "agentic Poisson 0.1/s", "agentic_poisson_hi": "agentic Poisson 0.25/s"}
# table rows: workload with the FIFO best fixed K (from Phase 1 E2, dev seeds)
TABLE_LABEL = {"chat": "chat ($K{=}16$)", "long_context": "long ctx ($K{=}1$)", "agentic": "agentic ($K{=}8$)",
               "blend": "blend ($K{=}4$)", "trace_agentic": "trace ($K{=}2$)",
               "trace_agentic_heavy": "trace heavy ($K{=}2$)", "agentic_poisson_lo": "Poisson 0.1/s ($K{=}8$)",
               "agentic_poisson_hi": "Poisson 0.25/s ($K{=}8$)"}
METRICS = ["tasks_planned", "tasks_ok", "tasks_failed", "tasks_per_min", "task_p50_s", "task_p95_s",
           "kv_reserved_max", "kv_tracked_max", "vram_peak_over_prelaunch_mib", "cache_hit_steps_gt0",
           "prompt_tokens_computed", "large_small_ratio", "policy_overhead_s", "ttl_releases", "evictions",
           "growth_blocked_requests", "duration_s", "k"]


def label(r: dict) -> str | None:
    for pol, mode, name in CONFIGS:
        if r["policy"] == pol and (mode is None or r["slot_mode"] == mode):
            return name
    return None


def split_wl(stem: str) -> tuple[str, int]:
    m = re.match(r"(.+)_s(\d+)$", stem)
    return m.group(1), int(m.group(2))


def load(results_dir: Path) -> tuple[list[dict], list[dict]]:
    rows, excl = [], []
    for e in ("PE1", "PE2"):
        exp = resolve_experiment(e)
        if exp is None:
            continue
        r, x = collect(experiment_run_dirs(exp, results_dir))
        rows += r
        excl += x
    for r in rows:
        r["config"] = label(r)
        r["wl"], r["seed"] = split_wl(r["workload"])
    return rows, excl


def compare(rows: list[dict]) -> list[dict]:
    base = {(r["wl"], r["seed"]): r for r in rows if r["config"] == "FIFO best-$K$" and r["valid"]}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["wl"], r["config"])].append(r)
    out = []
    for (wl, cfg), rs in groups.items():
        row = {"workload": wl, "config": PLAIN[cfg], "config_tex": cfg, "runs": len(rs),
               "runs_valid": sum(r["valid"] for r in rs), "seeds": ",".join(str(r["seed"]) for r in rs)}
        for m in METRICS:
            vals = [r[m] for r in rs if r["valid"] and r.get(m) is not None]
            row[m] = statistics.mean(vals) if vals else None
        for m in ("tasks_per_min", "task_p95_s", "task_p50_s", "kv_tracked_max"):
            ratios = [r[m] / base[(wl, r["seed"])][m] for r in rs
                      if r["valid"] and (wl, r["seed"]) in base and r.get(m) and base[(wl, r["seed"])].get(m)]
            row[f"{m}_rel"] = statistics.mean(ratios) if ratios else None
            row[f"{m}_rel_min"] = min(ratios) if ratios else None
            row[f"{m}_rel_max"] = max(ratios) if ratios else None
        out.append(row)
    key = {c[2]: i for i, c in enumerate(CONFIGS)}
    out.sort(key=lambda r: (WL_ORDER.index(r["workload"]) if r["workload"] in WL_ORDER else 99,
                            key[r["config_tex"]]))
    return out


def latex_table(cmp: list[dict], path: Path, done_col: bool = True) -> None:
    """Writes `path` (all workloads) and `<stem>_a`/`<stem>_b` (first/second half of the workloads, without
    the Done column), which the report sets side by side in one full-width table."""
    f = lambda v, d=1: "--" if v is None else f"{v:.{d}f}"  # noqa: E731
    wls = list(dict.fromkeys(r["workload"] for r in cmp))
    half = (len(wls) + 1) // 2
    if path.stem.endswith(("_a", "_b")) is False and len(wls) > 1:
        latex_table([r for r in cmp if r["workload"] in wls[:half]], path.with_name(path.stem + "_a.tex"), False)
        latex_table([r for r in cmp if r["workload"] in wls[half:]], path.with_name(path.stem + "_b.tex"), False)
        a, b = (path.with_name(path.stem + s).read_text(encoding="utf-8").splitlines() for s in ("_a.tex", "_b.tex"))
        if len(a) == len(b):  # same number of configs per workload: pair the halves row by row
            ab = [x if x == r"\midrule" and y == x else x.removesuffix(r" \\") + " && " + y for x, y in zip(a, b)]
            path.with_name(path.stem + "_ab.tex").write_text("\n".join(ab) + "\n", encoding="utf-8")
    lines = []
    last = None
    for r in cmp:
        wl = TABLE_LABEL.get(r["workload"], r["workload"].replace("_", r"\_"))
        if last is not None and r["workload"] != last:
            lines.append(r"\midrule")
        first = r["workload"] != last
        last = r["workload"]
        done = f"{f(r['tasks_ok'], 0)}/{f(r['tasks_planned'], 0)}"
        rel = "" if r["config_tex"] == "FIFO best-$K$" else f" ({f(r['tasks_per_min_rel'], 2)}$\\times$)"
        lines.append(f"{wl if first else ''} & {r['config_tex']} & " + (f"{done} & " if done_col else "") + f"{f(r['tasks_per_min'])}{rel} & "
                     f"{f(r['task_p50_s'], 0)} & {f(r['task_p95_s'], 0)} & "
                     f"{f((r['kv_tracked_max'] or 0) / 1000)}/{f((r['kv_reserved_max'] or 0) / 1000)} \\\\")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def figures(cmp: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plots import INK2, SLOTS, SURFACE, save, style

    style()
    wls = [w for w in WL_ORDER if any(r["workload"] == w for r in cmp)]
    cfgs = [c[2] for c in CONFIGS]
    width = 0.8 / len(cfgs)
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
    for ax, m, title in ((axes[0], "tasks_per_min_rel", "Throughput relative to FIFO best-K (higher is better)"),
                         (axes[1], "task_p95_s_rel", "p95 completion time relative to FIFO best-K (lower is better)")):
        for i, c in enumerate(cfgs):
            xs, ys, lo, hi = [], [], [], []
            for j, w in enumerate(wls):
                r = next((r for r in cmp if r["workload"] == w and r["config_tex"] == c), None)
                if r and r.get(m) is not None:
                    xs.append(j + (i - (len(cfgs) - 1) / 2) * width)
                    ys.append(r[m])
                    lo.append(r[m] - r[m + "_min"])
                    hi.append(r[m + "_max"] - r[m])
            ax.bar(xs, ys, width=width * 0.92, color=SLOTS[i], edgecolor=SURFACE, linewidth=0.6,
                   label=PLAIN[c], yerr=[lo, hi], error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 0})
        ax.axhline(1, color=INK2, lw=0.8, ls=":")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(range(len(wls)))
    axes[1].set_xticklabels([WL_LABEL[w] for w in wls], rotation=20, ha="right", fontsize=7.5)
    axes[0].legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.12), fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "phase2_relative")


def fig_phase1(results_dir: Path, out: Path) -> None:
    """Report Fig. 1: the three Phase 1 measurements that motivate P1/P2, from raw Phase 1 logs.
    (a) E7 decode cost vs idle KV, shared pool vs static split; (b) E4 pinned vs any across tool delays;
    (c) trace_agentic K=16 FIFO timeline, KV reserved at admission vs held in slots."""
    import re as _re
    import statistics as st

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.checks import read_jsonl
    from analysis.plots import INK2, SLOTS, SURFACE, errline, experiment, save, style

    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    # (a) E7
    rows = []
    for d in sorted((results_dir / "runs" / "E7_idle_kv").glob("rep*")):
        if (d / "DONE").exists():
            rows += [r for r in read_jsonl(d / "rows.jsonl") if r["part"] == "A" and r["status"] == "ok"]
    for i, (kvu, lab) in enumerate([(False, "static split"), (True, "shared pool")]):
        rs = [r for r in rows if r["kv_unified"] == kvu]
        lv = sorted({r["idle_tokens"] for r in rs})
        ax = axes[0]
        ax.plot([v / 1000 for v in lv],
                [st.median(r["decode_ms_per_tok"] for r in rs if r["idle_tokens"] == v) for v in lv],
                color=SLOTS[i], marker="o", ms=3.5, lw=1.4, label=lab, markeredgecolor=SURFACE)
    axes[0].set(title="(a) Idle KV slows active decode", xlabel="idle KV in other slots (k tokens)",
                ylabel="decode ms/token")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="lower right", fontsize=6.5)
    # (b) E4
    _, summary = experiment("E4", results_dir)
    for i, mode in enumerate(["pinned", "any"]):
        ss = sorted(((float(m.group(1)), s) for s in summary
                     if (m := _re.match(r"agentic_d(\d+(?:\.\d+)?)_s\d+$", s["workload"])) and s["slot_mode"] == mode),
                    key=lambda p: p[0])
        if ss:
            errline(axes[1], [p[0] for p in ss], [p[1] for p in ss], "tasks_per_min", SLOTS[i], label=mode)
    for ln in axes[1].get_lines():
        ln.set_markersize(3.5)
        ln.set_linewidth(1.4)
    axes[1].set(title="(b) Keep KV or recompute?", xlabel="tool delay per step (s)", ylabel="tasks/min (K=4)")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(fontsize=6.5)
    # (c) timeline
    run = results_dir / "runs" / "trace_agentic_s1000" / "fifo-pinned_K16_c65536_kvu" / "rep0"
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    t0, t1 = man.get("t0_monotonic", float("-inf")), man.get("t1_monotonic", float("inf"))
    sc = [s for s in read_jsonl(run / "system.jsonl") if t0 <= s["t"] <= t1 and s.get("sched")]
    t = [s["t"] - sc[0]["t"] for s in sc]
    ax = axes[2]
    ax.fill_between(t, [s["sched"]["kv_used_tracked"] / 1000 for s in sc], color=SLOTS[0], alpha=0.25, lw=0)
    ax.plot(t, [s["sched"]["kv_reserved"] / 1000 for s in sc], color=SLOTS[1], lw=1.0, label="reserved (peak)")
    ax.plot(t, [s["sched"]["kv_used_tracked"] / 1000 for s in sc], color=SLOTS[0], lw=1.0, label="held in slots")
    ax.axhline(65.536, color=INK2, lw=0.8, ls="--")
    ax.set(title="(c) Peak reservation vs KV held", xlabel="seconds (trace mix, FIFO, K=16)",
           ylabel="KV tokens (k)", ylim=(0, 75))
    ax.legend(loc="lower right", ncol=2, fontsize=6.5)
    for a in axes:
        a.title.set_fontsize(8)
        a.xaxis.label.set_fontsize(7)
        a.yaxis.label.set_fontsize(7)
        a.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "phase1_findings")


def fig_mechanism(rows: list[dict], out: Path) -> dict:
    """Report Fig. 3: why the policies win or lose. (a) mean KV held vs reserved, FIFO best-K vs P1;
    (b) per-run decode cost vs busy slots, with a least-squares fit decode ~ slots + KV held (returned);
    (c, d) dev-seed tuning of beta (P2) and H (P1) from results/summaries/phase2_tuning.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from analysis.plots import INK2, SLOTS, SURFACE, save, style

    def wl_of(r):
        return re.sub(r"_s\d+$", "", r["workload"])

    style()
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.3, 1.2, 0.9, 0.9]})
    # (a) reservation gap
    ax = axes[0]
    wls = ["agentic", "blend", "trace_agentic", "trace_agentic_heavy"]
    cfgs = [("FIFO best-$K$", SLOTS[0], "FIFO best-K"), ("P1", SLOTS[3], "P1")]
    for i, (c, col, lab) in enumerate(cfgs):
        held, res = [], []
        for w in wls:
            rs = [r for r in rows if wl_of(r) == w and r["config"] == c and r["valid"]]
            held.append(statistics.mean(r["kv_tracked_mean"] for r in rs) / 1000)
            res.append(statistics.mean(r["kv_reserved_mean"] for r in rs) / 1000)
        x = [j + (i - 0.5) * 0.38 for j in range(len(wls))]
        ax.bar(x, res, width=0.36, color=SURFACE, edgecolor=col, lw=1.0, hatch="////", label=f"{lab} reserved")
        ax.bar(x, held, width=0.36, color=col, edgecolor=SURFACE, lw=0.4, label=f"{lab} held")
    ax.set_xticks(range(len(wls)))
    ax.set_xticklabels([WL_LABEL[w].replace(" ", "\n") for w in wls])
    ax.set(title="(a) KV reserved vs held (mean)", ylabel="k tokens")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=5.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.12), handlelength=1.6, columnspacing=0.8)
    ax.set_ylim(0, 60)
    # (b) decode cost vs concurrency
    ax = axes[1]
    pts = [r for r in rows if r["valid"] and wl_of(r) != "chat" and r.get("decode_ms_per_tok_p50")]
    X = np.array([[1.0, r["busy_slots_mean"], r["kv_tracked_mean"] / 1000] for r in pts])
    y = np.array([r["decode_ms_per_tok_p50"] for r in pts])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    for i, (c, plain) in enumerate(PLAIN.items()):
        rs = [r for r in pts if r["config"] == c]
        ax.scatter([r["busy_slots_mean"] for r in rs], [r["decode_ms_per_tok_p50"] for r in rs], s=9,
                   color=SLOTS[i], label=plain, edgecolor=SURFACE, lw=0.3)
    ax.set(title="(b) Decode cost vs concurrency", xlabel="mean busy slots", ylabel="decode ms/token (p50)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=5.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.12), handletextpad=0.1, columnspacing=0.6)
    # (c, d) tuning
    tune = json.loads((REPO / "results" / "summaries" / "phase2_tuning.json").read_text(encoding="utf-8"))
    wl_col = {"agentic": SLOTS[5], "trace_agentic": SLOTS[6], "trace_agentic_heavy": SLOTS[7]}
    for ax, key, title, xl in ((axes[2], "ttl_beta", r"(c) Tuning $\beta$ (P2, dev)", r"$\beta$"),
                               (axes[3], "headroom", "(d) Tuning H (P1, dev)", "H (k tokens)")):
        t = tune[key]["table"]
        xs = sorted(t, key=float)
        wl_names = list(t[xs[0]]["by_workload"])
        for j, w in enumerate(wl_names):
            xv = [float(v) / (1000 if key == "headroom" else 1) for v in xs]
            ax.plot(xv, [t[v]["by_workload"][w]["tpm"] for v in xs], marker="o", ms=3, lw=1.2, color=wl_col[re.sub(r"_s\d+$", "", w)],
                    label=WL_LABEL.get(re.sub(r"_s\d+$", "", w), w), markeredgecolor=SURFACE)
        ch = float(tune[key]["chosen"]) / (1000 if key == "headroom" else 1)
        ax.axvline(ch, color=INK2, lw=0.8, ls=":")
        if key == "ttl_beta":
            ax.set_xscale("log", base=2)
            ax.set_xticks([2, 8, 32])
            ax.set_xticklabels(["2", "8", "32"])
            ax.minorticks_off()
        ax.set(title=title, xlabel=xl, ylabel="tasks/min")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=5.5, loc="center right")
    for a in axes:
        a.title.set_fontsize(7.5)
        a.xaxis.label.set_fontsize(6.5)
        a.yaxis.label.set_fontsize(6.5)
        a.tick_params(labelsize=6)
    fig.tight_layout(w_pad=0.6)
    fig.subplots_adjust(top=0.70)
    save(fig, out, "phase2_mechanism")
    fit = {"intercept_ms": coef[0], "ms_per_busy_slot": coef[1], "ms_per_1k_kv": coef[2], "r2": r2, "runs": len(pts)}
    print("decode fit:", {k: round(float(v), 3) for k, v in fit.items()})
    return fit


def main() -> None:
    from runner.server import load_local

    results_dir = Path(load_local()["results_dir"])
    fig_phase1(results_dir, REPO / "report" / "figures")
    rows, excl = load(results_dir)
    if not rows:
        raise SystemExit("no finished PE1/PE2 runs yet")
    cmp = compare(rows)
    sdir = REPO / "results" / "summaries" / "phase2"
    write_csv(rows, sdir / "runs.csv")
    write_csv(cmp, sdir / "compare.csv")
    write_csv(excl, sdir / "exclusions.csv")
    latex_table(cmp, REPO / "report" / "tables" / "phase2_main.tex")
    figures(cmp, REPO / "report" / "figures")
    fit = fig_mechanism(rows, REPO / "report" / "figures")
    (sdir / "decode_fit.json").write_text(json.dumps({k: float(v) for k, v in fit.items()}, indent=1), encoding="utf-8")
    n_valid = sum(r["valid"] for r in rows)
    print(f"{len(rows)} finished runs ({n_valid} valid), {len(excl)} excluded/missing -> {sdir}")
    for r in cmp:
        print(f"  {r['workload']:22s} {r['config']:12s} ok {r['tasks_ok']}/{r['tasks_planned']} "
              f"tpm {r['tasks_per_min']} rel {r['tasks_per_min_rel']} p95rel {r['task_p95_s_rel']}")


if __name__ == "__main__":
    main()
