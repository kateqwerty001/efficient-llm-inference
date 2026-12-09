# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Charts of E1 (weight quantisation) and E2 (FP8 KV cache) against BF16 runs at the same N.

Reads config.yaml and summary.json of the committed run folders (results/<experiment>/<run_id>/)
of Qwen3-8B and Qwen3-14B. A run's method comes from its checkpoint id and KV-cache dtype, not
from its served name: BF16 = B0 and the concurrency sweep (E3x) with the original checkpoint;
FP8 / AWQ / GPTQ weights = E1 with that checkpoint; FP8 KV = E2 with the original checkpoint.
Only runs of the fixed protocol count (1-hour budget, 48 GB memory budget, no task limit, scorer
version 2). A run on the 500-task queue counts only if it still had unstarted tasks when the hour
ended, as in scripts/plot_results.py (docs/EXPERIMENT_PLAN.md §13).

Usage (laptop):
  uv run --group plots python scripts/plot_quantisation.py
  uv run --group plots python scripts/plot_quantisation.py --out figs/

Output (default figures/quantisation/):
  runs.csv               one row per run: model, method, N, repeat, experiment, checkpoint id
                         and revision, KV-cache dtype, run id and the metrics below
  <model>_<metric>.png   one chart per model and metric against N (log scale), one line per
                         method; metrics: score (S), throughput, accuracy, latency, kv_capacity,
                         kv_usage, preemptions, weight_memory, reasoning_length, energy.
                         Points are means over repeats, with +-1 SD error bars where a point has
                         at least 2 repeats (the BF16 runs; E1 and E2 have one run per setting).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Qwen3-8B", "Qwen3-14B")
METHODS = ("BF16", "FP8 weights", "AWQ weights", "GPTQ weights", "FP8 KV")
BASELINE_EXPS = {"B0", "B1", "E3", "E3x"}
PRIORITY = {"B0": 0, "E3": 1, "E3x": 2, "B1": 3, "E1": 4, "E2": 4}

# CSV field -> (summary.json path, y-axis label, multiplier)
METRICS = {
    "score": ("S", "Correct answers in 1 h", 1),
    "throughput": ("throughput_tok_s", "Throughput (tokens/s)", 1),
    "accuracy": ("accuracy_finished", "Accuracy on finished tasks (%)", 100),
    "latency": ("latency_s.median", "Median latency (s)", 1),
    "kv_capacity": ("server_log.kv_cache_tokens", "KV-cache capacity (tokens)", 1),
    "kv_usage": ("kv_usage.mean", "Mean KV-cache utilisation (%)", 100),
    "preemptions": ("preemptions", "Preemptions per run", 1),
    "weight_memory": ("server_log.weights_gib", "Weight memory (GiB)", 1),
    "reasoning_length": ("output_len.mean", "Mean output length (tokens)", 1),
    "energy": ("energy_wh_per_correct", "GPU energy per correct answer (Wh)", 1),
}


def metric(summary: dict, path: str, scale: int) -> float | None:
    value = summary
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return float(value) * scale if isinstance(value, (int, float)) else None


def identify(cfg: dict) -> tuple[str, str] | None:
    """Use the checkpoint ID and KV dtype, not served_name, to identify methods."""
    model_id = cfg["model"]["id"]
    match = re.search(r"qwen3-(8b|14b)(?:-|$)", model_id, re.I)
    if match is None:
        return None
    model = f"Qwen3-{match.group(1).upper()}"
    kv = str(cfg["server"]["kv_cache_dtype"]).lower()
    exp = cfg["experiment"]
    original = model_id.lower() == f"qwen/{model.lower()}"
    bf16_kv = kv in {"auto", "bf16", "bfloat16"}
    if exp in BASELINE_EXPS and original and bf16_kv:
        return model, "BF16"
    if exp == "E2" and original and kv in {"fp8", "fp8_e4m3"}:
        return model, "FP8 KV"
    if exp == "E1" and bf16_kv:
        for keyword, label in (
            ("fp8", "FP8 weights"),
            ("awq", "AWQ weights"),
            ("gptq", "GPTQ weights"),
        ):
            if keyword in model_id.lower():
                return model, label
    return None


def load_runs(results: Path) -> list[dict]:
    selected = {}
    quant_signatures = {}
    for path in sorted(results.glob("*/*/summary.json")):
        cfg = yaml.safe_load((path.parent / "config.yaml").read_text(encoding="utf-8"))
        exp = cfg["experiment"]
        if exp not in PRIORITY:
            continue
        run, server = cfg["run"], cfg["server"]
        if (
            run["budget_s"] != 3600
            or run.get("limit_tasks") is not None
            or server["gpu_memory_utilization"] != 0.5
            or server["dtype"] not in {"bfloat16", "bf16"}
        ):
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("scorer_version") != 2:
            print(f"Skip scorer != 2: {path.parent.name}")
            continue
        queue = Path(run["order_file"]).name
        if queue == "math500_order.json":
            if exp not in BASELINE_EXPS or not summary["status_counts"].get("not_started", 0):
                continue
        elif queue != "math5000_order.json":
            continue
        ident = identify(cfg)
        if ident is None:
            # Baselines of other models (Qwen3.5-9B) have no E1/E2 counterpart and are skipped
            # quietly; an E1/E2 run that matches no known method is reported.
            if exp in ("E1", "E2"):
                print(f"Skip unrecognised variant: {path.parent.name}")
            continue
        model, method = ident
        n, repeat = int(run["concurrency"]), int(run.get("repeat", 0))
        # Never average different checkpoint revisions, FP8 scale options, etc.
        # across repeats of a quantised configuration.
        if exp in {"E1", "E2"}:
            signature = dict(cfg)
            signature["run"] = {k: v for k, v in run.items() if k != "repeat"}
            sig = json.dumps(signature, sort_keys=True)
            group = (model, method, n)
            previous = quant_signatures.setdefault(group, sig)
            if sig != previous:
                raise ValueError(
                    f"Different quantisation configs for {group}; split variants first"
                )
        row = {
            "model": model,
            "method": method,
            "N": n,
            "repeat": repeat,
            "experiment": exp,
            "model_id": cfg["model"]["id"],
            "revision": cfg["model"]["revision"],
            "kv_dtype": server["kv_cache_dtype"],
            "run_id": path.parent.name,
        }
        row.update({k: metric(summary, p, scale) for k, (p, _, scale) in METRICS.items()})
        key = (model, method, n, repeat)
        old = selected.get(key)
        if old is not None and PRIORITY[exp] == PRIORITY[old["experiment"]]:
            raise ValueError(f"Duplicate run for {key}: {old['run_id']} and {row['run_id']}")
        if old is None or PRIORITY[exp] > PRIORITY[old["experiment"]]:
            selected[key] = row
    return sorted(selected.values(), key=lambda r: (r["model"], r["method"], r["N"], r["repeat"]))


def plot_metric(rows: list[dict], field: str, out: Path) -> None:
    label = METRICS[field][1]
    for model in MODELS:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        plotted = False
        for method in METHODS:
            groups = defaultdict(list)
            for row in rows:
                if row["model"] == model and row["method"] == method and row[field] is not None:
                    groups[row["N"]].append(row[field])
            if not groups:
                continue
            ns = sorted(groups)
            means = [mean(groups[n]) for n in ns]
            # No artificial SD of zero for groups with one repeat.
            (line,) = ax.plot(ns, means, marker="o", label=method)
            for n, avg in zip(ns, means, strict=True):
                values = groups[n]
                if len(values) > 1:
                    ax.errorbar(
                        n, avg, yerr=stdev(values), fmt="none", color=line.get_color(), capsize=3
                    )
            plotted = True
        if plotted:
            ax.set_xscale("log", base=2)
            ns = sorted({r["N"] for r in rows if r["model"] == model})
            ax.set_xticks(ns, labels=[str(n) for n in ns])
            ax.set_xlabel("Concurrency (N)")
            ax.set_ylabel(label)
            ax.set_title(f"{model} — {label}")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / f"{model.lower()}_{field}.png", dpi=200)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "quantisation")
    args = parser.parse_args()
    rows = load_runs(args.results)
    if not rows:
        print("No eligible runs found.")
        return 1
    if not any(r["experiment"] in {"E1", "E2"} for r in rows):
        print("No E1/E2 results yet: plotting existing BF16 baselines only.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for field in METRICS:
        plot_metric(rows, field, args.out)
    print(f"Processed {len(rows)} runs; wrote figures and CSV to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
