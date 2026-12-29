# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Table and charts of E7, memory sensitivity: the same configurations at two budgets (§7.6).

E7a compares 86 GB with 48 GB, E7b 24 GB with 48 GB. The 48 GB runs come from the experiments
that made them: BF16 = B0 and E3x, AWQ weights = E1, offloading = E5, joint configurations = E6.
A run's cell comes from its config, not from the experiment name. All runs of a cell must share
one configuration apart from the experiment name and the repeat; the script stops if not.

Usage (laptop):
  uv run --group plots python scripts/plot_e7.py

Output (default figures/e7/), charts in the style of scripts/plot_e6.py:
  runs.csv          one row per run
  table.md          S at both budgets for every N and for the best N; other metrics per cell
  score_86gb.png    E7a: S and mean KV-cache use against N, mean +- SD over repeats
  score_24gb.png    E7b: the same at 24 GB
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import yaml
from plot_e6 import FULL_W, SCORER_VERSION, canonical, fmt, paper_style, save, value

ROOT = Path(__file__).resolve().parents[1]
BUDGET_GB = {0.25: 24, 0.5: 48, 0.9: 86}  # gpu_memory_utilization of the 96 GB card -> GB

# (budget compared with 48 GB, model, configuration)
COMPARISONS = [
    (86, "Qwen3-8B", "AWQ weights + FP8 KV cache"),
    (86, "Qwen3-8B", "FP8 weights + FP8 KV cache"),
    (86, "Qwen3-8B", "BF16"),
    (86, "Qwen3-14B", "AWQ weights + FP8 KV cache"),
    (86, "Qwen3-14B", "BF16"),
    (24, "Qwen3-14B", "AWQ weights"),
    (24, "Qwen3-14B", "BF16 + CPU offloading"),
    (24, "Qwen3-14B", "BF16"),
]
NS = {86: (64, 128, 256), 24: (1, 8, 16, 32, 64, 128)}
COLORS = {
    "AWQ weights": "#1f77b4",
    "AWQ weights + FP8 KV cache": "#1f77b4",
    "FP8 weights + FP8 KV cache": "#ff7f0e",
    "BF16 + CPU offloading": "#d62728",
    "BF16": "0.45",
}
# CSV field -> (summary.json path, multiplier, title in table.md, digits in table.md)
METRICS = {
    "S": ("S", 1, "S", 0),
    "kv_cache_tokens": ("server_log.kv_cache_tokens", 1, "KV-cache tokens", 0),
    "kv_usage_mean_pct": ("kv_usage.mean", 100, "mean KV use (%)", 0),
    "preemptions": ("preemptions", 1, "preemptions", 0),
    "throughput_tok_s": ("throughput_tok_s", 1, "throughput (tok/s)", 0),
    "tpot_median_ms": ("tpot_s.median", 1000, "time per token (ms)", 0),
    "accuracy_pct": ("accuracy_finished", 100, "accuracy (%)", 1),
    "energy_wh_per_correct": ("energy_wh_per_correct", 1, "Wh per correct", 2),
}


def cell_of(cfg: dict) -> tuple | None:
    """(model, configuration, budget in GB, N) of a run, or None for another model or a drafter."""
    server = cfg["server"]
    checkpoint = re.fullmatch(r"Qwen/(Qwen3-8B|Qwen3-14B)(?:-(FP8|AWQ))?", cfg["model"]["id"])
    if checkpoint is None or server.get("speculative"):
        return None
    model, weights = checkpoint.groups()
    configuration = f"{weights} weights" if weights else "BF16"
    if server["kv_cache_dtype"] == "fp8":
        configuration += " + FP8 KV cache"
    if server.get("cpu_offload_gb"):
        configuration += " + CPU offloading"
    budget = BUDGET_GB[server["gpu_memory_utilization"]]
    return model, configuration, budget, cfg["run"]["concurrency"]


def collect(results: Path) -> list[dict]:
    """One row per one-hour run of the configurations in COMPARISONS."""
    compared = {(model, configuration) for _, model, configuration in COMPARISONS}
    rows, configs = [], defaultdict(set)
    for path in sorted(results.glob("*/*/summary.json")):
        cfg = yaml.safe_load((path.parent / "config.yaml").read_text(encoding="utf-8"))
        cell = cell_of(cfg)
        if cell is None or cell[:2] not in compared:
            continue
        run, summary = cfg["run"], json.loads(path.read_text(encoding="utf-8"))
        full_run = run["budget_s"] == 3600 and run.get("limit_tasks") is None
        if not full_run or summary.get("scorer_version") != SCORER_VERSION:
            continue
        configs[cell].add(canonical(cfg))
        model, configuration, budget, n = cell
        row = {
            "model": model,
            "configuration": configuration,
            "budget_gb": budget,
            "N": n,
            "experiment": cfg["experiment"],
            "repeat": run["repeat"],
            "run_id": path.parent.name,
        }
        for field, (key, scale, _, _) in METRICS.items():
            row[field] = value(summary, key, scale)
        rows.append(row)
    mixed = [cell for cell, found in configs.items() if len(found) > 1]
    if mixed:
        raise SystemExit(f"cells with more than one configuration: {mixed}")
    return rows


def summarise(rows: list[dict]) -> dict[tuple, dict]:
    """Per cell: N, number of runs, mean and SD (None for a single run) of every metric."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["configuration"], r["budget_gb"], r["N"]].append(r)
    cells = {}
    for cell, group in groups.items():
        cells[cell] = {"N": cell[3], "runs": len(group)}
        for field in METRICS:
            values = [r[field] for r in group]
            cells[cell][field] = mean(values)
            cells[cell][field + "_sd"] = stdev(values) if len(values) > 1 else None
    return cells


def best(cells: dict, model: str, configuration: str, budget: int) -> dict | None:
    """The cell with the highest S, over every N that was run."""
    measured = [c for cell, c in cells.items() if cell[:3] == (model, configuration, budget)]
    return max(measured, key=lambda c: c["S"], default=None)


def markdown(head: list, rows: list[list]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def comparison_table(cells: dict) -> str:
    """S at 48 GB and at the other budget: a row per N, then a row for the best N at each budget."""
    rows = []
    for budget, model, configuration in COMPARISONS:
        for n in (*NS[budget], "best"):
            if n == "best":
                pair = [best(cells, model, configuration, gb) for gb in (48, budget)]
                scores = [f"{fmt(c)} (N = {c['N']})" if c else "–" for c in pair]
            else:
                pair = [cells.get((model, configuration, gb, n)) for gb in (48, budget)]
                scores = [fmt(c) for c in pair]
            ratio = f"{pair[1]['S'] / pair[0]['S']:.2f}" if all(pair) else "–"
            rows.append([f"{budget} GB", model, configuration, n, *scores, ratio])
    head = ["Budget", "Model", "Configuration", "N", "S at 48 GB", "S at this budget", "ratio"]
    return markdown(head, rows)


def metrics_table(cells: dict) -> str:
    """Mean of every metric, one row per cell."""
    rows = []
    for (model, configuration, budget, n), c in sorted(cells.items()):
        means = [f"{c[field]:,.{digits}f}" for field, (_, _, _, digits) in METRICS.items()]
        rows.append([model, configuration, f"{budget} GB", n, c["runs"], *means])
    titles = [title for _, _, title, _ in METRICS.values()]
    return markdown(["Model", "Configuration", "Budget", "N", "runs", *titles], rows)


def write_table(cells: dict, path: Path) -> None:
    parts = [
        "# E7: memory sensitivity",
        "S = correct answers in 1 h, mean ± SD over repeats; no ± = one run, – = not run. "
        "The best N is taken over every N that was run. The BF16 weights of Qwen3-14B do not fit "
        "into 24 GB; CPU offloading keeps 14 GB of them in host RAM there and 22 GB at 48 GB.",
        "Generated by `scripts/plot_e7.py`; do not edit by hand.",
        comparison_table(cells),
        "## Other metrics",
        metrics_table(cells),
    ]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def plot(cells: dict, budget: int, out: Path) -> None:
    """S and mean KV-cache use against N, one row per model; 48 GB is dashed with open markers."""
    ns = NS[budget]
    compared = [(model, configuration) for gb, model, configuration in COMPARISONS if gb == budget]
    models = list(dict.fromkeys(model for model, _ in compared))
    rows = len(models)
    fig, axes = plt.subplots(
        rows, 2, figsize=(FULL_W, 1.9 * rows), sharex=True, sharey="col", squeeze=False
    )
    for model, configuration in compared:
        color = COLORS[configuration]
        s_axis, kv_axis = axes[models.index(model)]
        for gb in (48, budget):
            points = [cells.get((model, configuration, gb, n), {}) for n in ns]
            if not any(points):
                continue
            for ax, field in ((s_axis, "S"), (kv_axis, "kv_usage_mean_pct")):
                ax.errorbar(
                    ns,
                    [p.get(field, math.nan) for p in points],  # no line across an N without runs
                    yerr=[p.get(field + "_sd") or 0 for p in points],
                    label=f"{gb} GB: {configuration}", color=color,
                    linestyle="--" if gb == 48 else "-", linewidth=1.1, elinewidth=0.7,
                    marker="o", markerfacecolor="white" if gb == 48 else color, markersize=3.6,
                    capsize=1.8,
                )  # fmt: skip
    for r, model in enumerate(models):
        for c, label in enumerate(("Correct answers in 1 h", "Mean KV-cache use (%)")):
            ax = axes[r][c]
            ax.set_title(f"({'abcd'[2 * r + c]}) {model}", loc="left")
            ax.set_ylabel(label)
            ax.set_ylim(bottom=0)
            ax.set_xscale("log", base=2)
            ax.set_xticks(ns, [str(n) for n in ns])
            ax.grid(axis="y")
            ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("Concurrency N")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, out, f"score_{budget}gb")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "e7")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = collect(args.results)
    with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cells = summarise(rows)
    write_table(cells, args.out / "table.md")
    paper_style()
    for budget in NS:
        plot(cells, budget, args.out)
    print(f"{len(rows)} runs in {len(cells)} cells, written to {args.out}")


if __name__ == "__main__":
    main()
