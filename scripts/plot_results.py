# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Charts from the committed run results (results/<experiment>/<run_id>/).

Reads summary.json, config.yaml, tasks.jsonl and timeseries.csv of every finished run and writes
PNG figures plus one CSV table (one row per run) to the output folder.

Usage (laptop):
  uv run --group plots python scripts/plot_results.py                # B0 + E3x + E3 -> figures/
  uv run --group plots python scripts/plot_results.py --out figs/ --exp B0,E3x,B1

Figures:
  00_repeats_mean_sd       configurations with >= 2 repeats: mean, +-1 SD and every repeat,
                           per metric, each on its own scale (so small SDs are visible)
  00b_repeats_over_time    S(t) of those configurations: mean, +-1 SD band and every repeat
  01_score_vs_N            S (correct in 1 h) and S(1800) vs concurrency N, per model
  02_correct_over_time     cumulative correct answers over the hour, one line per N
                           (mean over repeats, shaded +-1 SD band where there are repeats)
  03_throughput_vs_N       output tokens/s vs N
  04_latency_vs_N          per-task latency (median, p95) vs N
  05_kv_usage_over_time    KV-cache usage over the hour, one line per N
  06_status_breakdown      outcomes of the tasks each run started (correct, incorrect, ...)
  07_accuracy_by_level     accuracy on finished tasks by difficulty level, per model at its best N
  08_energy_per_correct    GPU energy per correct answer vs N
  09_output_len_by_level   median generated tokens by level (all runs), per model
Runs: by default B0 (N = 1) and the concurrency sweep (N >= 2), all counted as 5,000-task runs
(docs/EXPERIMENT_PLAN.md §13). The first 500 tasks of the 5,000-task queue are the 500-task queue,
with the same seeds, so a run on the 500-task queue that still had unstarted tasks at the end of
the hour is identical to a 5,000-task run. Such runs are used (B0, E3 at N without an E3x run);
runs that used up the 500-task queue before the hour ended are left out.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS = "B0,E3,E3x"  # all counted as 5,000-task runs (plan §13)

# Colours: the team's model colours (identity = model) and one validated ordinal blue ramp
# (magnitude = N). Fixed order, never cycled: a model keeps its colour in every figure.
MODEL_COLORS = {"qwen3-8b": "#2E86AB", "qwen3-14b": "#F24236", "qwen3.5-9b": "#564138"}
EXTRA_COLORS = ["#6a4ce2", "#008a17", "#ec4647"]
N_RAMP = ["#84b9f3", "#5aa2ee", "#338ced", "#2370cd", "#1b5cb4", "#0f4a96", "#0a3168", "#051a38"]


def n_color(n: int) -> str:
    """Same colour for the same N in every figure: N = 1, 2, 4, ..., 128 -> light to dark."""
    return N_RAMP[min(max(n, 1).bit_length() - 1, len(N_RAMP) - 1)]


STATUS = [  # (status, label, colour); reserved status colours, plus neutral grey for not started
    ("correct", "correct", "#0aac23"),
    ("incorrect", "incorrect", "#dc3c3d"),
    ("truncated", "truncated (max tokens)", "#f18a59"),
    ("timeout", "unfinished at 1 h", "#fbb315"),
    ("error", "error / unparsable", "#6a4ce2"),
    ("not_started", "not started", "#c8c8c8"),
]
STATUS_STARTED = [x for x in STATUS if x[0] != "not_started"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2,
        "lines.markersize": 7,
    }
)


# ------------------------------------------------------------------------------------- loading
def load_runs(results: Path, experiments: set[str] | None) -> list[dict]:
    runs = []
    for sp in sorted(results.glob("*/*/summary.json")):
        d = sp.parent
        cfg = yaml.safe_load((d / "config.yaml").read_text("utf-8"))
        if experiments and cfg["experiment"] not in experiments:
            continue
        s = json.loads(sp.read_text("utf-8"))
        short = "5000" not in str(cfg["run"]["order_file"])
        if short and s["status_counts"].get("not_started", 0) == 0:
            continue  # used up the 500-task queue: S is capped by the queue, not comparable
        runs.append(
            {
                "dir": d,
                "exp": cfg["experiment"],
                "model": cfg["model"]["served_name"],
                "N": int(cfg["run"]["concurrency"]),
                "repeat": int(cfg["run"].get("repeat", 0)),
                "s": s,
                "short_queue": short,
            }
        )
    return runs


def tasks(run: dict) -> list[dict]:
    p = run["dir"] / "tasks.jsonl"
    return [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]


def timeseries(run: dict) -> tuple[list[float], dict[str, list[float]]]:
    t, cols = [], defaultdict(list)
    with (run["dir"] / "timeseries.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["t"]:
                continue
            t.append(float(row["t"]))
            for k, v in row.items():
                cols[k].append(float(v) if v not in ("", None) else float("nan"))
    return t, cols


def model_color(model: str, order: list[str]) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    return EXTRA_COLORS[[m for m in order if m not in MODEL_COLORS].index(model) % 3]


def sweep(runs: list[dict], model: str, key):
    """Per N: mean and SD of `key(summary)` over repeats, and the repeat count."""
    by_n: dict[int, list[dict]] = defaultdict(list)
    for r in runs:
        if r["model"] == model:
            by_n[r["N"]].append(r)
    ns, ys, sds, cnt = [], [], [], []
    for n in sorted(by_n):
        group = by_n[n]
        group = [r for r in group if not r["short_queue"]] or group  # prefer 5,000-task runs
        vals = [key(r["s"]) for r in group if key(r["s"]) is not None]
        if not vals:
            continue
        ns.append(n)
        ys.append(st.mean(vals))
        sds.append(st.stdev(vals) if len(vals) > 1 else 0.0)
        cnt.append(len(vals))
    return ns, ys, sds, cnt


def plot_sweep(ax, runs, models, key, label=None, ls="-", sd_labels=False):
    for m in models:
        ns, ys, sds, cnt = sweep(runs, m, key)
        if not ns:
            continue
        c = model_color(m, models)
        ax.plot(ns, ys, ls, color=c, marker="o", label=label or m, zorder=3)
        # error bars: +-1 SD over repeats, only where there are at least 2 repeats
        rep_n = [(n, y, sd) for n, y, sd, k in zip(ns, ys, sds, cnt, strict=True) if k > 1]
        if rep_n:
            ax.errorbar([x[0] for x in rep_n], [x[1] for x in rep_n], yerr=[x[2] for x in rep_n],
                        fmt="none", ecolor=c, elinewidth=1.5, capsize=4, capthick=1.5,
                        zorder=2)  # fmt: skip
            if sd_labels:  # small SDs hide under the marker, so also print them
                for n, y, sd in rep_n:
                    ax.annotate(f"\u00b1{sd:.1f}", (n, y), xytext=(9, -3),
                                textcoords="offset points", fontsize=8, color=INK2,
                                va="top")  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrency N (parallel requests)")


def finish(fig, out: Path, name: str, written: list[str]) -> None:
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    written.append(name)


# --------------------------------------------------------------------------------------- figures
def fig_score(runs, models, out, written):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in (
        (axes[0], "S", "S: correct answers in 1 h"),
        (axes[1], "S(1800)", "S(1800): correct answers in the first 30 min"),
    ):
        plot_sweep(ax, runs, models, lambda s, k=key: s.get(k))
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("correct answers")
    sd_txt = []  # SDs are often smaller than the marker, so also list them in the note
    for m in models:
        ns, _, sds, cnt = sweep(runs, m, lambda s: s.get("S"))
        sd_txt += [f"{m} N={n}: {sd:.1f} ({k} rep.)" for n, sd, k in zip(ns, sds, cnt, strict=True)
                   if k > 1]  # fmt: skip
    reps = sorted({len({r["repeat"] for r in runs if r["model"] == m and r["N"] == n})
                   for m in models for n in {r["N"] for r in runs}} - {0})  # fmt: skip
    axes[0].legend(loc="upper left")
    fig.text(
        0.01,
        -0.12,
        "Points: mean over repeats; error bars: \u00b11 SD over repeats (drawn only where a point"
        f" has \u2265 2 repeats; repeats per point: {', '.join(map(str, reps))})."
        "\nSD of S: " + ("; ".join(sd_txt) or "none yet") + "."
        "\nN = 1: baseline B0; N \u2265 2: concurrency sweep (E3x; E3 where the 500-task queue"
        " was not used up within the hour, which is identical to a 5,000-task run).",
        color=INK2,
        fontsize=8.5,
    )
    finish(fig, out, "01_score_vs_N", written)


REPEAT_METRICS = [
    ("S", "S: correct in 1 h", lambda s: s["S"]),
    ("S(1800)", "S(1800): correct in 30 min", lambda s: s.get("S(1800)")),
    ("finished", "tasks finished in 1 h", lambda s: s["tasks_finished"]),
    ("acc", "accuracy on finished, %", lambda s: 100 * s["accuracy_finished"]),
    ("tps", "throughput, tok/s", lambda s: s["throughput_tok_s"]),
    ("lat", "median latency, s", lambda s: (s.get("latency_s") or {}).get("median")),
    ("len", "mean output length, tokens", lambda s: (s.get("output_len") or {}).get("mean")),
    ("wh", "Wh per correct answer", lambda s: s.get("energy_wh_per_correct")),
]


def fig_repeats(runs, models, out, written):
    """Every configuration with >= 2 repeats: mean, +-1 SD and each repeat, on its own scale."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["exp"], r["model"], r["N"])].append(r)
    groups = {k: v for k, v in groups.items() if len({r["repeat"] for r in v}) > 1}
    if not groups:
        return
    keys = sorted(groups, key=lambda k: (k[0], models.index(k[1]), k[2]))
    ncol = 4
    nrow = -(-len(REPEAT_METRICS) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.0 * nrow), squeeze=False)
    labels = [f"{k[1]}\n{k[0]} N={k[2]}" for k in keys]
    for ax, (_, title, fn) in zip(axes.flat, REPEAT_METRICS, strict=False):
        for i, k in enumerate(keys):
            vals = [v for v in (fn(r["s"]) for r in groups[k]) if v is not None]
            c = model_color(k[1], models)
            mu = st.mean(vals)
            sd = st.stdev(vals) if len(vals) > 1 else 0.0
            ax.bar(i, mu, width=0.6, color=c, alpha=0.35, edgecolor=c, lw=1.5)
            ax.errorbar(i, mu, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.5, capsize=6,
                        capthick=1.5, zorder=4)  # fmt: skip
            ax.plot([i] * len(vals), vals, "o", color=c, mec="white", mew=1, ms=6, zorder=5)
            txt = f"{mu:,.0f} \u00b1 {sd:,.0f}" if mu >= 1000 else f"{mu:.3g} \u00b1 {sd:.2g}"
            ax.annotate(txt, (i, mu + sd), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)  # fmt: skip
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(range(len(keys)), labels, fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.18)
    for ax in list(axes.flat)[len(REPEAT_METRICS) :]:
        ax.set_axis_off()
    n_rep = sorted({len(v) for v in groups.values()})
    fig.suptitle("Configurations with repeats: bar = mean, error bar = \u00b11 SD, dots = single"
                 f" repeats ({'/'.join(map(str, n_rep))} repeats)", x=0.01, ha="left",
                 color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout()
    finish(fig, out, "00_repeats_mean_sd", written)


def correct_curve(rs: list[dict], grid: list[float]):
    """S(t) of each repeat on a minute grid -> (grid up to the shortest run, per-repeat curves)."""
    curves = []
    for r in rs:
        ends = sorted(t["t_end"] / 60 for t in tasks(r) if t["status"] == "correct")
        stop = r["s"]["elapsed_s"] / 60
        curves.append([sum(e <= g for e in ends) for g in grid if g <= stop + 1e-9])
    n = min(len(c) for c in curves)
    return grid[:n], [c[:n] for c in curves]


def fig_repeat_curves(runs, models, out, written):
    """S(t) for each configuration with >= 2 repeats, on its own scale: mean, +-1 SD, repeats."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["exp"], r["model"], r["N"])].append(r)
    keys = [k for k in groups if len({r["repeat"] for r in groups[k]}) > 1]
    keys.sort(key=lambda k: (k[0], models.index(k[1]), k[2]))
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.8), squeeze=False)
    grid = [i / 6 for i in range(0, 361)]
    for ax, k in zip(axes[0], keys, strict=True):
        xs, curves = correct_curve(groups[k], grid)
        c = model_color(k[1], models)
        for cv in curves:
            ax.plot(xs, cv, color=c, lw=0.8, alpha=0.6)
        mean = [st.mean(v) for v in zip(*curves, strict=True)]
        sd = [st.stdev(v) for v in zip(*curves, strict=True)]
        ax.fill_between(xs, [m - d for m, d in zip(mean, sd, strict=True)],
                        [m + d for m, d in zip(mean, sd, strict=True)], color=c, alpha=0.25,
                        lw=0)  # fmt: skip
        ax.plot(xs, mean, color=c, lw=2.2)
        ax.set_title(f"{k[1]}, {k[0]} N={k[2]} ({len(curves)} repeats)", loc="left", fontsize=10)
        ax.set_xlabel("minutes since start")
        ax.set_xlim(0, 60)
        ax.annotate(f"S = {mean[-1]:.1f} \u00b1 {sd[-1]:.1f}", (xs[-1], mean[-1]),
                    xytext=(-4, 8), textcoords="offset points", ha="right", fontsize=9,
                    color=INK)  # fmt: skip
    axes[0][0].set_ylabel("cumulative correct answers")
    fig.text(0.01, -0.04, "Thick line: mean over repeats; band: \u00b11 SD; thin lines: single"
             " repeats.", color=INK2, fontsize=8.5)  # fmt: skip
    fig.tight_layout()
    finish(fig, out, "00b_repeats_over_time", written)


def fig_over_time(runs, models, out, written):
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.2), sharey=True)
    axes = [axes] if len(models) == 1 else list(axes)
    for ax, m in zip(axes, models, strict=True):
        groups: dict[int, list[dict]] = defaultdict(list)
        for r in runs:
            if r["model"] == m:
                groups[r["N"]].append(r)
        ends_at = []
        for n, rs in sorted(groups.items()):
            grid = [i / 6 for i in range(0, 361)]  # every 10 s, in minutes
            curves = []
            for r in rs:
                ends = sorted(t["t_end"] / 60 for t in tasks(r) if t["status"] == "correct")
                stop = r["s"]["elapsed_s"] / 60
                curves.append([sum(e <= g for e in ends) if g <= stop + 1e-9 else None
                               for g in grid])  # fmt: skip
            xs, mean, lo, hi = [], [], [], []
            for i, g in enumerate(grid):
                vals = [c[i] for c in curves if c[i] is not None]
                if len(vals) < len(curves):  # stop where the first repeat ended
                    break
                mu = st.mean(vals)
                sd = st.stdev(vals) if len(vals) > 1 else 0.0
                xs.append(g)
                mean.append(mu)
                lo.append(mu - sd)
                hi.append(mu + sd)
            c = n_color(n)
            k = len(rs)
            lab = f"N={n}" + (f" ({k} rep.)" if k > 1 else "")
            ax.plot(xs, mean, color=c, lw=1.6, label=lab)
            if k > 1:
                ax.fill_between(xs, lo, hi, color=c, alpha=0.25, lw=0)
            ends_at.append([mean[-1], xs[-1], lab])
        # label each line at its end; lines ending close together are pushed apart vertically
        gap = 0.045 * max([e[0] for e in ends_at] + [1])
        clusters: list[list] = []
        for e in sorted(ends_at, key=lambda e: e[1]):  # lines ending < 5 min apart share a column
            if clusters and e[1] - clusters[-1][0][1] < 5:
                clusters[-1].append(e)
            else:
                clusters.append([e])
        for cl in clusters:
            x_lab = max(e[1] for e in cl)
            cl.sort()
            for i, e in enumerate(cl):
                e[1] = x_lab
                if i:
                    e[0] = max(e[0], cl[i - 1][0] + gap)
        for y, x, lab in ends_at:
            ax.annotate(lab, (x + 0.8, y), fontsize=8, color=INK2, va="center",
                        annotation_clip=False)  # fmt: skip
        ax.set_title(m, loc="left")
        ax.set_xlabel("minutes since start")
        ax.set_xlim(0, 68)
    axes[0].set_ylabel("cumulative correct answers")
    fig.text(0.01, -0.03, "Lines: mean over repeats; shaded band: \u00b11 SD over repeats"
             " (only where a configuration has \u2265 2 repeats).", color=INK2,
             fontsize=8.5)  # fmt: skip
    finish(fig, out, "02_correct_over_time", written)


def fig_throughput(runs, models, out, written):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    plot_sweep(ax, runs, models, lambda s: s.get("throughput_tok_s"))
    ax.set_title("Output throughput", loc="left")
    ax.set_ylabel("generated tokens / s")
    ax.legend(loc="upper left")
    finish(fig, out, "03_throughput_vs_N", written)


def fig_latency(runs, models, out, written):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, q in zip(axes, ("median", "p95"), strict=True):
        plot_sweep(ax, runs, models, lambda s, q=q: (s.get("latency_s") or {}).get(q))
        ax.set_title(f"Per-task latency, {q}", loc="left")
    axes[0].set_ylabel("seconds (request sent -> answer done)")
    axes[0].legend(loc="upper left")
    finish(fig, out, "04_latency_vs_N", written)


def fig_kv(runs, models, out, written):
    """Small multiples: one row per model, one column per N; KV usage and waiting requests."""
    ns = sorted({r["N"] for r in runs})
    fig, axes = plt.subplots(len(models), len(ns), figsize=(2.1 * len(ns), 2.2 * len(models)),
                             sharex=True, sharey=True, squeeze=False)  # fmt: skip
    for i, m in enumerate(models):
        for j, n in enumerate(ns):
            ax = axes[i][j]
            rs = [r for r in runs if r["model"] == m and r["N"] == n and r["repeat"] == 0]
            if not rs:
                ax.set_axis_off()
                continue
            t, cols = timeseries(rs[0])
            k, w = cols["kv_usage"], 30  # 30-sample moving average
            sm = [st.fmean(k[max(0, x - w + 1) : x + 1]) * 100 for x in range(len(k))]
            ax.plot([x / 60 for x in t], sm, color=n_color(n), lw=1.4)
            ax.set_ylim(0, 105)
            ax.set_xlim(0, 60)
            ax.set_xticks([0, 30, 60])
            if i == 0:
                ax.set_title(f"N={n}", loc="left", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{m}\nKV usage, %", fontsize=9)
            if i == len(models) - 1:
                ax.set_xlabel("min", fontsize=9)
    fig.suptitle("KV-cache usage over the hour (30 s moving average)", x=0.01, ha="left",
                 color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout()
    finish(fig, out, "05_kv_usage_over_time", written)


def fig_status(runs, models, out, written):
    """Outcomes of the started tasks: one panel per model, baseline rows apart from the sweep."""
    panels = []
    for m in models:
        rs = sorted((r for r in runs if r["model"] == m), key=lambda r: (r["N"], r["repeat"]))
        base = [r for r in rs if r["N"] == 1]
        sweep_rs = [r for r in rs if r["N"] > 1]
        if rs:
            panels.append((m, base, sweep_rs))
    if not panels:
        return
    gap = 0.9  # vertical space between the baseline block and the sweep block
    height = max(len(b) + len(sw) + (gap if b and sw else 0) for _, b, sw in panels)
    xmax = max(r["s"]["tasks_finished"] + r["s"]["status_counts"].get("timeout", 0) for r in runs)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 0.42 * height + 2.0),
                             sharex=True, squeeze=False)  # fmt: skip
    for ax, (m, base, sweep_rs) in zip(axes[0], panels, strict=True):
        c = model_color(m, models)
        ys, labels, y = [], [], 0.0
        blocks = []
        for name, rs in (("Baseline B0 (N = 1)", base), ("Concurrency sweep", sweep_rs)):
            if not rs:
                continue
            if blocks:
                y += gap
            top = y
            for r in rs:
                sc = dict(r["s"]["status_counts"])
                sc["error"] = sc.get("error", 0) + sc.get("parse_error", 0)
                left = 0
                for key, _, color in STATUS_STARTED:
                    v = sc.get(key, 0)
                    if v:
                        ax.barh(y, v, left=left, color=color, height=0.74, edgecolor="white",
                                lw=1)  # fmt: skip
                    left += v
                ax.annotate(f"S = {sc.get('correct', 0)}", (left, y), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=8,
                            color=INK)  # fmt: skip
                ys.append(y)
                labels.append(f"repeat {r['repeat']}" if r["N"] == 1 else f"N = {r['N']}")
                y += 1
            blocks.append((name, top, y - 1))
        for name, top, _bottom in blocks:
            ax.annotate(name, (0, top - 0.62), xycoords=("axes fraction", "data"), xytext=(8, 0),
                        textcoords="offset points", fontsize=9, color=INK2, fontweight="bold",
                        va="bottom", annotation_clip=False)  # fmt: skip
        if len(blocks) == 2:
            ax.axhline(blocks[0][2] + 0.5 + gap / 2, color=GRID, lw=1.2)
        ax.set_yticks(ys, labels, fontsize=8.5)
        ax.set_ylim(height - 0.4, -1.1)
        ax.set_xlim(0, xmax * 1.13)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("tasks started in 1 h")
        ax.spines["left"].set_color(c)
        ax.spines["left"].set_linewidth(3)
        ax.set_title(m, loc="left", color=INK, fontweight="bold", pad=14)
    fig.suptitle("Outcomes of the started tasks, per run (S = correct answers in 1 h)", x=0.01,
                 ha="left", color=INK, fontsize=11)  # fmt: skip
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in STATUS_STARTED]
    fig.legend(handles, [lab for _, lab, _ in STATUS_STARTED], loc="lower center",
               bbox_to_anchor=(0.5, -0.02), ncol=len(STATUS_STARTED), fontsize=8.5)  # fmt: skip
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    finish(fig, out, "06_status_breakdown", written)


def fig_level(runs, models, out, written):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.8 / max(1, len(models))
    for j, m in enumerate(models):
        rs = [r for r in runs if r["model"] == m]
        if not rs:
            continue
        best = max(rs, key=lambda r: r["s"]["S"])
        by = best["s"]["by"]["level"]
        lv = sorted(by, key=int)
        acc = []
        for k in lv:
            c = by[k]
            done = sum(c.get(x, 0) for x in ("correct", "incorrect", "parse_error", "truncated"))
            acc.append(100 * c.get("correct", 0) / done if done else float("nan"))
        xs = [int(k) + (j - (len(models) - 1) / 2) * width for k in lv]
        ax.bar(xs, acc, width=width * 0.92, color=model_color(m, models),
               label=f"{m} (N={best['N']}, S={best['s']['S']})")  # fmt: skip
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("MATH difficulty level")
    ax.set_ylabel("accuracy on finished tasks, %")
    ax.set_ylim(0, 100)
    ax.set_title("Accuracy by difficulty (each model at its best N)", loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(models), fontsize=8.5)
    finish(fig, out, "07_accuracy_by_level", written)


def fig_energy(runs, models, out, written):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    plot_sweep(ax, runs, models, lambda s: s.get("energy_wh_per_correct"))
    ax.set_title("GPU energy per correct answer", loc="left")
    ax.set_ylabel("Wh per correct answer")
    ax.set_yscale("log")
    ax.legend(loc="upper right")
    finish(fig, out, "08_energy_per_correct", written)


def fig_len(runs, models, out, written):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for m in models:
        per = defaultdict(list)
        for r in runs:
            if r["model"] == m:
                for t in tasks(r):
                    if t["status"] in ("correct", "incorrect", "truncated") and t.get(
                        "completion_tokens"
                    ):
                        per[int(t["level"])].append(t["completion_tokens"])
        if per:
            lv = sorted(per)
            ax.plot(lv, [st.median(per[k]) for k in lv], "-o", color=model_color(m, models),
                    label=m)  # fmt: skip
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("MATH difficulty level")
    ax.set_ylabel("median generated tokens per task")
    ax.set_title("Reasoning length by difficulty (finished tasks)", loc="left")
    ax.legend(loc="upper left")
    finish(fig, out, "09_output_len_by_level", written)


def write_table(runs, out: Path) -> None:
    cols = ["experiment", "model", "N", "repeat", "S", "S(900)", "S(1800)",
            "tasks_finished", "accuracy_finished", "throughput_tok_s",
            "latency_median_s", "latency_p95_s", "ttft_median_s", "kv_usage_mean", "preemptions",
            "energy_wh", "energy_wh_per_correct", "run_id"]  # fmt: skip
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(runs, key=lambda r: (r["model"], r["exp"], r["N"], r["repeat"])):
            s = r["s"]
            w.writerow([r["exp"], r["model"], r["N"], r["repeat"], s["S"],
                        s.get("S(900)"), s.get("S(1800)"), s["tasks_finished"],
                        s.get("accuracy_finished"), s.get("throughput_tok_s"),
                        (s.get("latency_s") or {}).get("median"),
                        (s.get("latency_s") or {}).get("p95"),
                        (s.get("ttft_s") or {}).get("median"),
                        (s.get("kv_usage") or {}).get("mean"), s.get("preemptions"),
                        s.get("energy_wh"), s.get("energy_wh_per_correct"),
                        r["dir"].name])  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--exp", default=DEFAULT_EXPERIMENTS,
                    help=f"comma-separated experiments (default {DEFAULT_EXPERIMENTS};"
                    " 'all' = every experiment found)")  # fmt: skip
    a = ap.parse_args(argv)
    exps = None if a.exp == "all" else set(a.exp.split(","))
    runs = load_runs(Path(a.results), exps)
    if not runs:
        print(f"no finished runs (summary.json) under {a.results}", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODEL_COLORS if any(r["model"] == m for r in runs)]
    models += sorted({r["model"] for r in runs} - set(models))
    written: list[str] = []
    for f in (fig_repeats, fig_repeat_curves, fig_score, fig_over_time, fig_throughput,
              fig_latency, fig_kv, fig_status, fig_level, fig_energy, fig_len):  # fmt: skip
        f(runs, models, out, written)
    write_table(runs, out)
    print(f"{len(runs)} runs, models: {', '.join(models)}")
    print(f"wrote {len(written)} figures + runs.csv to {out}:")
    for n in written:
        print(f"  {n}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
