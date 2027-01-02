# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Tables and charts of E6, the factorial grid weights x KV cache x draft model (§8.2, §13).

Each cell is one combination of weights {BF16, FP8, AWQ}, KV cache {BF16, FP8} and draft model
{off, Qwen3-0.6B}, for Qwen3-8B and Qwen3-14B at N = 8 and 64. Cells measured before E6 are
read from their own experiments: BF16 = E3x, FP8/AWQ weights = E1, FP8 KV = E2, 8B BF16 + draft
= E4 (k = 3). A run's cell comes from its config (checkpoint id, KV-cache dtype, speculative
block), not from the experiment name. Runs count only if they follow the fixed protocol (1-hour
budget, 48 GB memory budget, no task limit, scorer version 2) and use the E6 backends (FP8
weights: CUTLASS with DeepGEMM off; FP8 KV cache: Triton attention; draft: Qwen3-0.6B, k = 3),
so every cell differs from its neighbours only in its own factors. Within a cell all runs must
share one configuration apart from the experiment name and the repeat; the script stops if not.

Usage (laptop):
  uv run --group plots python scripts/plot_e6.py
  uv run --group plots python scripts/plot_e6.py --results <dir with E1 E2 E3x E4 E6> --out figs/

Output (default figures/e6/):
  runs.csv                one row per run: cell, run id, experiment, repeat and metrics
  cells.csv               one row per cell: number of runs, mean and SD of every metric
  table.md                score table per model (mean +- SD) with the effect of each factor
  Charts are .png at 300 dpi, sized for an ACL page
  (full width 6.75 in, one column 3.25 in), without titles so the paper's caption describes them:
  score                   S per cell, no draft vs. draft; panels = model x N; dots are repeats
  draft_effect            S with draft / S without draft per weights x KV cell (full width)
  draft_vs_kv             the same ratio against the KV-cache capacity of the draft run (column)
  draft_vs_speed          the same ratio against the throughput per request without draft (column)
"""

from __future__ import annotations

import argparse
import copy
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
EXPERIMENTS = ("E1", "E2", "E3x", "E4", "E6")
MODELS = ("Qwen3-8B", "Qwen3-14B")
WEIGHTS = ("BF16", "FP8", "AWQ")
KVS = ("BF16", "FP8")
NS = (8, 64)
DRAFT_MODEL = "Qwen/Qwen3-0.6B"
DRAFT_K = 3
SCORER_VERSION = 2

# CSV field -> (summary.json path, multiplier)
METRICS = {
    "S": ("S", 1),
    "tasks_finished": ("tasks_finished", 1),
    "accuracy_pct": ("accuracy_finished", 100),
    "throughput_tok_s": ("throughput_tok_s", 1),
    "latency_median_s": ("latency_s.median", 1),
    "output_len_mean": ("output_len.mean", 1),
    "kv_cache_tokens": ("server_log.kv_cache_tokens", 1),
    "kv_usage_mean_pct": ("kv_usage.mean", 100),
    "preemptions": ("preemptions", 1),
    "weights_gib": ("server_log.weights_gib", 1),
    "acceptance_length": ("speculative.mean_acceptance_length", 1),
    "energy_wh_per_correct": ("energy_wh_per_correct", 1),
}


def value(summary: dict, path: str, scale: float) -> float | None:
    v = summary
    for key in path.split("."):
        if not isinstance(v, dict):
            return None
        v = v.get(key)
    return float(v) * scale if isinstance(v, (int, float)) else None


def cell_of(cfg: dict) -> tuple | None:
    """(model, weights, kv, draft, N) of a run, or None if it is not part of the E6 grid."""
    mid = cfg["model"]["id"]
    m = re.fullmatch(r"Qwen/Qwen3-(8B|14B)(?:-(FP8|AWQ))?", mid)
    if m is None:
        return None
    model, weights = f"Qwen3-{m.group(1)}", m.group(2) or "BF16"
    server, run = cfg["server"], cfg["run"]
    kv = "FP8" if str(server.get("kv_cache_dtype")).lower() == "fp8" else "BF16"
    if str(server.get("kv_cache_dtype")).lower() not in ("auto", "fp8"):
        return None
    spec = server.get("speculative")
    if spec is not None and (
        spec.get("method") != "draft_model"
        or spec.get("model") != DRAFT_MODEL
        or spec.get("num_speculative_tokens") != DRAFT_K
    ):
        return None
    if server.get("cpu_offload_gb"):
        return None
    if (
        server.get("gpu_memory_utilization") != 0.5
        or run.get("budget_s") != 3600
        or run.get("limit_tasks") is not None
        or not run.get("extra_data_file")
        or run.get("concurrency") not in NS
    ):
        return None
    args = [str(a) for a in server.get("extra_args") or []]
    env = server.get("env") or {}
    fp8_backend = (
        "--linear-backend" in args and "cutlass" in args and env.get("VLLM_USE_DEEP_GEMM") == 0
    )
    kv_backend = "--attention-backend" in args and "TRITON_ATTN" in args
    if (weights == "FP8") != fp8_backend or (kv == "FP8") != kv_backend:
        return None
    return model, weights, kv, spec is not None, run["concurrency"]


def canonical(cfg: dict) -> str:
    c = copy.deepcopy(cfg)
    c.pop("experiment", None)
    c.get("run", {}).pop("repeat", None)
    return json.dumps(c, sort_keys=True)


def collect(results: Path) -> list[dict]:
    rows, seen = [], defaultdict(set)
    for exp in EXPERIMENTS:
        for summ in sorted((results / exp).glob("*/summary.json")):
            summary = json.loads(summ.read_text())
            if summary.get("scorer_version") != SCORER_VERSION:
                continue
            cfg = yaml.safe_load((summ.parent / "config.yaml").read_text())
            cell = cell_of(cfg)
            if cell is None:
                continue
            seen[cell].add(canonical(cfg))
            row = {
                "model": cell[0], "weights": cell[1], "kv": cell[2],
                "draft": "yes" if cell[3] else "no", "N": cell[4],
                "experiment": exp, "repeat": cfg["run"]["repeat"], "run_id": summ.parent.name,
            }  # fmt: skip
            for field, (path, scale) in METRICS.items():
                row[field] = value(summary, path, scale)
            rows.append(row)
    mixed = [c for c, cfgs in seen.items() if len(cfgs) > 1]
    if mixed:
        raise SystemExit(f"cells with more than one configuration: {mixed}")
    return rows


def key(r: dict) -> tuple:
    return r["model"], r["weights"], r["kv"], r["draft"] == "yes", r["N"]


def summarise(rows: list[dict]) -> dict[tuple, dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    cells = {}
    for k, rs in groups.items():
        c = {"n": len(rs)}
        for field in METRICS:
            vals = [r[field] for r in rs if r[field] is not None]
            c[field] = mean(vals) if vals else None
            c[field + "_sd"] = stdev(vals) if len(vals) > 1 else None
        c["S_values"] = [r["S"] for r in sorted(rs, key=lambda r: r["repeat"])]
        cells[k] = c
    return cells


def fmt(c: dict | None, field: str = "S") -> str:
    if c is None or c.get(field) is None:
        return "–"
    sd = c.get(field + "_sd")
    return f"{c[field]:.0f} ± {sd:.0f}" if sd is not None else f"{c[field]:.0f}"


def ratio(cells: dict, model: str, w: str, kv: str, n: int) -> float | None:
    a, b = cells.get((model, w, kv, False, n)), cells.get((model, w, kv, True, n))
    return b["S"] / a["S"] if a and b and a["S"] else None


def write_table(cells: dict, path: Path) -> None:
    lines = [
        "# E6: weights × KV cache × draft model",
        "",
        "S = correct answers in 1 h, mean ± SD over repeats (n = 3 per cell unless noted).",
        "Generated by `scripts/plot_e6.py`; do not edit by hand.",
    ]
    for model in MODELS:
        lines += ["", f"## {model}", "",
                  "| Weights | KV | N = 8, no draft | N = 8, draft | draft / no draft "
                  "| N = 64, no draft | N = 64, draft | draft / no draft |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for w in WEIGHTS:
            for kv in KVS:
                cols = [w, kv]
                for n in NS:
                    a, b = cells.get((model, w, kv, False, n)), cells.get((model, w, kv, True, n))
                    r = ratio(cells, model, w, kv, n)
                    cols += [fmt(a), fmt(b), f"{r:.2f}" if r else "–"]
                lines.append("| " + " | ".join(cols) + " |")
        base = {n: cells.get((model, "BF16", "BF16", False, n)) for n in NS}
        best = {n: max((c for k, c in cells.items() if k[0] == model and k[4] == n),
                       key=lambda c: c["S"], default=None) for n in NS}  # fmt: skip
        for n in NS:
            bk = next(k for k, c in cells.items() if c is best[n])
            if base[n]:
                lines.append(
                    f"\nN = {n}: best cell {bk[1]} weights + {bk[2]} KV"
                    f"{' + draft' if bk[3] else ''}, S = {fmt(best[n])}, "
                    f"{best[n]['S'] / base[n]['S']:.2f}× BF16 ({fmt(base[n])})."
                )
    lines += ["", "## Other metrics per cell", "",
              "| Model | Weights | KV | Draft | N | n | KV-cache tokens | mean KV use (%) "
              "| preemptions | throughput (tok/s) | accuracy (%) | acceptance length "
              "| Wh per correct |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in sorted(cells, key=lambda k: (MODELS.index(k[0]), k[4], WEIGHTS.index(k[1]),
                                          KVS.index(k[2]), k[3])):  # fmt: skip
        c = cells[k]

        def f(field: str, digits: int = 0, c: dict = c) -> str:
            return "–" if c[field] is None else f"{c[field]:,.{digits}f}"

        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]} | {'yes' if k[3] else 'no'} | {k[4]} | {c['n']} "
            f"| {f('kv_cache_tokens')} | {f('kv_usage_mean_pct')} | {f('preemptions')} "
            f"| {f('throughput_tok_s')} | {f('accuracy_pct', 1)} | {f('acceptance_length', 2)} "
            f"| {f('energy_wh_per_correct', 2)} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Paper style: sizes in inches for ACL two-column pages (column 3.25 in, full width 6.75 in),
# fonts close to the body text, PNG at 300 dpi.
COLUMN_W, FULL_W = 3.25, 6.75
COLORS = {"no draft": "#1f77b4", "draft": "#ff7f0e", "Qwen3-8B": "#1f77b4", "Qwen3-14B": "#ff7f0e"}
SERIF = ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"]
CELLS = [(w, kv) for w in WEIGHTS for kv in KVS]
CELL_LABELS = [f"{w}\n{kv}" for w, kv in CELLS]
CELL_AXIS = "weights (top) / KV cache (bottom)"


def paper_style() -> None:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [f for f in SERIF if f in have] or ["DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "grid.linewidth": 0.4, "grid.alpha": 0.5, "grid.color": "0.8",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })  # fmt: skip


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_scores(cells: dict, out: Path) -> None:
    """S per cell: rows = models, columns = N; bars = mean, dots = repeats."""
    fig, axes = plt.subplots(len(MODELS), len(NS), figsize=(FULL_W, 3.9), sharex=True)
    width = 0.38
    for r, model in enumerate(MODELS):
        for c, n in enumerate(NS):
            ax = axes[r][c]
            for j, draft in enumerate((False, True)):
                name = "draft" if draft else "no draft"
                xs, ys = [], []
                for i, (w, kv) in enumerate(CELLS):
                    cell = cells.get((model, w, kv, draft, n))
                    if cell is None:
                        continue
                    x = i + (j - 0.5) * width
                    xs.append(x)
                    ys.append(cell["S"])
                    ax.scatter([x] * len(cell["S_values"]), cell["S_values"], s=3,
                               color="0.1", linewidths=0, zorder=3)  # fmt: skip
                label = "draft model (Qwen3-0.6B, k = 3)" if draft else "no draft"
                ax.bar(xs, ys, width=width * 0.92, color=COLORS[name], label=label)
            letter = "abcd"[r * len(NS) + c]
            ax.set_title(f"({letter}) {model}, N = {n}", loc="left")
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.set_xticks(range(len(CELLS)), CELL_LABELS)
            ax.tick_params(axis="x", length=0)
            if c == 0:
                ax.set_ylabel("Correct answers in 1 h")
    for ax in axes[-1]:
        ax.set_xlabel(CELL_AXIS)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               frameon=False)  # fmt: skip
    fig.tight_layout(h_pad=0.8)
    save(fig, out, "score")


def plot_draft_effect(cells: dict, out: Path) -> None:
    """S with draft / S without draft per cell; bars start at 1 (no effect)."""
    fig, axes = plt.subplots(1, len(NS), figsize=(FULL_W, 2.2), sharey=True)
    width = 0.38
    for c, (ax, n) in enumerate(zip(axes, NS, strict=True)):
        for j, model in enumerate(MODELS):
            for i, (w, kv) in enumerate(CELLS):
                r = ratio(cells, model, w, kv, n)
                if r is None:
                    continue
                x = i + (j - 0.5) * width
                ax.bar(x, r - 1, bottom=1, width=width * 0.92, color=COLORS[model],
                       label=model if i == 0 else None)  # fmt: skip
                ax.annotate(f"{r:.2f}", (x, r), xytext=(0, 1.5 if r >= 1 else -1.5),
                            textcoords="offset points", ha="center",
                            va="bottom" if r >= 1 else "top", fontsize=5.5)  # fmt: skip
        ax.axhline(1, color="0.2", lw=0.6)
        ax.set_title(f"({'ab'[c]}) N = {n}", loc="left")
        ax.set_xticks(range(len(CELLS)), CELL_LABELS)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel(CELL_AXIS)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylim(0.45, 2.1)
    axes[0].set_ylabel("S with draft / S without")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               frameon=False)  # fmt: skip
    fig.tight_layout()
    save(fig, out, "draft_effect")


def plot_draft_vs(cells: dict, out: Path, name: str, x_of, xlabel: str) -> None:
    """Draft effect of every weights x KV cell against x_of(no-draft cell, draft cell, N)."""
    fig, ax = plt.subplots(figsize=(COLUMN_W, 2.3))
    for model in MODELS:
        for n, marker, fill in ((8, "o", True), (64, "s", False)):
            xs, ys = [], []
            for w, kv in CELLS:
                r = ratio(cells, model, w, kv, n)
                a, d = cells.get((model, w, kv, False, n)), cells.get((model, w, kv, True, n))
                x = x_of(a, d, n) if r is not None else None
                if x is not None:
                    xs.append(x)
                    ys.append(r)
            col = COLORS[model]
            ax.scatter(xs, ys, marker=marker, s=16, linewidths=0.8, edgecolors=col,
                       facecolors=col if fill else "white", label=f"{model}, N = {n}",
                       zorder=3)  # fmt: skip
    ax.axhline(1, color="0.2", lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("S with draft / S without")
    ax.grid()
    ax.set_axisbelow(True)
    ax.legend(frameon=False, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, out, name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "e6")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = collect(a.results)
    rows.sort(key=lambda r: (MODELS.index(r["model"]), r["N"], WEIGHTS.index(r["weights"]),
                             KVS.index(r["kv"]), r["draft"], r["repeat"]))  # fmt: skip
    with (a.out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cells = summarise(rows)
    with (a.out / "cells.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["model", "weights", "kv", "draft", "N", "n"]
        fields += [x for m in METRICS for x in (m, m + "_sd")]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for k in sorted(cells, key=lambda k: (MODELS.index(k[0]), k[4], WEIGHTS.index(k[1]),
                                              KVS.index(k[2]), k[3])):  # fmt: skip
            w.writerow(
                dict(zip(fields[:5], (*k[:3], "yes" if k[3] else "no", k[4]), strict=True))
                | cells[k]
            )
    write_table(cells, a.out / "table.md")
    paper_style()
    plot_scores(cells, a.out)
    plot_draft_effect(cells, a.out)
    plot_draft_vs(
        cells, a.out, "draft_vs_kv",
        lambda a, d, n: d["kv_cache_tokens"] / 1000 if d["kv_cache_tokens"] else None,
        "KV-cache capacity with draft (thousand tokens)",
    )  # fmt: skip
    plot_draft_vs(
        cells, a.out, "draft_vs_speed",
        lambda a, d, n: a["throughput_tok_s"] / n if a["throughput_tok_s"] else None,
        "Tokens/s per request without draft",
    )  # fmt: skip
    expected = len(MODELS) * len(WEIGHTS) * len(KVS) * 2 * len(NS)
    short = [k for k, c in cells.items() if c["n"] < 3]
    print(f"{len(rows)} runs in {len(cells)} of {expected} cells; cells with < 3 runs: {short}")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
