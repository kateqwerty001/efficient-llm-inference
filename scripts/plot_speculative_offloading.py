# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Charts of E4 (speculative decoding) and E5 (CPU offloading) against runs without the technique.

Every E4/E5 run is compared with runs of the same model at the same concurrency N that use no
technique: B0 at N = 1 and the concurrency sweep (E3x, or E3 where the plan keeps it) at N > 1.
Only runs of the fixed protocol count (1-hour budget, 48 GB memory budget, no task limit), so
smoke tests and the E7 memory-sensitivity runs are left out.

Usage (laptop):
  uv run --group plots python scripts/plot_speculative_offloading.py
  uv run --group plots python scripts/plot_speculative_offloading.py --out figs/

Output (default figures/speculative_offloading/):
  runs.csv          one row per E4/E5 run and per run without a technique: variant, N, S, TPOT,
                    KV capacity, acceptance rate, host RAM and PCIe traffic
  e4_<model>.png    S, TPOT, TPOT speed-up, throughput, accuracy, acceptance rate, KV capacity
                    and preemptions per N: one bar per drafter and k and one without speculation
                    (H3, docs/EXPERIMENT_PLAN.md §7.4)
  e5_<model>.png    S, TPOT, throughput, accuracy, KV capacity, preemptions, host RAM and PCIe
                    traffic per N, with and without offloading (H2, §7.5)
Bars are means over repeats, with +-1 SD error bars where a bar has at least 2 repeats.
A figure shows only the settings (drafter and k) measured at more than one N and only the N at
which all of them were measured, so the grid of bars has no gaps; the other runs are named below
the figure and kept in runs.csv.
Technique runs with no run to compare at the same model and N are listed on the console.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import plot_results  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_EXPERIMENTS = {"B0", "E3", "E3x"}
TECHNIQUE_EXPERIMENTS = {"E4", "E5"}
SERIES_COLORS = plot_results.EXTRA_COLORS + ["#d98a00", "#0b8bb3"]
VERTICAL_LABELS_FROM = 4  # bars per N group from which value labels are written vertically

# experiment -> (figure title, label of the runs without the technique, panels: (field, title))
FIGURES = {
    "E4": (
        "speculative decoding",
        "no speculation",
        (
            ("S", "S: correct answers in 1 h"),
            ("tpot_ms", "Time per output token, median (ms)"),
            ("tpot_speedup", "TPOT speed-up vs no speculation (x)"),
            ("throughput_tok_s", "Output throughput (tokens/s)"),
            ("accuracy_finished", "Accuracy on finished tasks"),
            ("acceptance_rate", "Acceptance rate (accepted / drafted)"),
            ("kv_cache_tokens", "KV-cache capacity (tokens)"),
            ("preemptions", "Preemptions per run"),
        ),
    ),
    "E5": (
        "CPU offloading",
        "no offloading",
        (
            ("S", "S: correct answers in 1 h"),
            ("tpot_ms", "Time per output token, median (ms)"),
            ("throughput_tok_s", "Output throughput (tokens/s)"),
            ("accuracy_finished", "Accuracy on finished tasks"),
            ("kv_cache_tokens", "KV-cache capacity (tokens)"),
            ("preemptions", "Preemptions per run"),
            ("server_rss_gib_max", "Peak RAM of the vLLM process (GiB)"),
            ("pcie_rx_gib_s_mean", "PCIe traffic host -> GPU, mean (GiB/s)"),
        ),
    ),
}


# ------------------------------------------------------------------------------------- loading
def variant_label(speculative: dict, cpu_offload_gb: float) -> str:
    """Short name of a setting: 'Qwen3-0.6B, k=5', 'EAGLE-3, k=3', 'MTP, k=2', '12 GB offloaded'."""
    if speculative:
        method = speculative.get("method", "")
        if "mtp" in method:
            drafter = "MTP"
        elif method == "eagle3":
            drafter = "EAGLE-3"
        else:
            drafter = speculative.get("model", "draft model").split("/")[-1]
        return f"{drafter}, k={speculative.get('num_speculative_tokens')}"
    if cpu_offload_gb:
        return f"{cpu_offload_gb:g} GB offloaded"
    return "no technique"


def follows_fixed_protocol(cfg: dict) -> bool:
    run, server = cfg["run"], cfg["server"]
    return (
        run["budget_s"] == 3600
        and run.get("limit_tasks") is None
        and server["gpu_memory_utilization"] == 0.5
    )


def describe_run(run: dict) -> dict | None:
    """One CSV row for a run selected by plot_results.load_runs, or None outside the protocol."""
    cfg = yaml.safe_load((run["dir"] / "config.yaml").read_text("utf-8"))
    if not follows_fixed_protocol(cfg):
        return None
    speculative = cfg["server"].get("speculative") or {}
    cpu_offload_gb = cfg["server"].get("cpu_offload_gb") or 0
    summary = run["s"]
    speculative_summary = summary.get("speculative") or {}
    offload_summary = summary.get("offload") or {}
    tpot_s = summary["tpot_s"]["median"]
    return {
        "experiment": run["exp"],
        "model": run["model"],
        "variant": variant_label(speculative, cpu_offload_gb),
        "N": run["N"],
        "repeat": run["repeat"],
        "k": speculative.get("num_speculative_tokens"),
        "cpu_offload_gb": cpu_offload_gb or None,
        "S": summary["S"],
        "S(1800)": summary.get("S(1800)"),
        "tasks_finished": summary["tasks_finished"],
        "accuracy_finished": summary["accuracy_finished"],
        "throughput_tok_s": summary["throughput_tok_s"],
        "tpot_ms": tpot_s * 1000 if tpot_s is not None else None,
        "kv_cache_tokens": summary["server_log"].get("kv_cache_tokens"),
        "preemptions": summary.get("preemptions"),
        "acceptance_rate": speculative_summary.get("acceptance_rate"),
        "mean_acceptance_length": speculative_summary.get("mean_acceptance_length"),
        "server_rss_gib_max": offload_summary.get("server_rss_gib_max"),
        "pcie_rx_gib_s_mean": offload_summary.get("pcie_rx_gib_s_mean"),
        "run_id": run["dir"].name,
    }


def add_tpot_speedup(rows: list[dict]) -> None:
    """TPOT without the technique / TPOT with it, same model and N (above 1 = faster)."""
    reference_tpot = defaultdict(list)
    for row in rows:
        if row["experiment"] in REFERENCE_EXPERIMENTS and row["tpot_ms"] is not None:
            reference_tpot[(row["model"], row["N"])].append(row["tpot_ms"])
    for row in rows:
        reference = reference_tpot.get((row["model"], row["N"]))
        has_technique = row["experiment"] in TECHNIQUE_EXPERIMENTS
        row["tpot_speedup"] = (
            statistics.fmean(reference) / row["tpot_ms"]
            if has_technique and reference and row["tpot_ms"]
            else None
        )


def points_without_reference(rows: list[dict]) -> list[tuple[str, str, int]]:
    """(experiment, model, N) of technique runs that have no run without the technique."""
    reference_points = {
        (row["model"], row["N"]) for row in rows if row["experiment"] in REFERENCE_EXPERIMENTS
    }
    return sorted(
        {
            (row["experiment"], row["model"], row["N"])
            for row in rows
            if row["experiment"] in TECHNIQUE_EXPERIMENTS
            and (row["model"], row["N"]) not in reference_points
        }
    )


def load_rows(results: Path) -> list[dict]:
    runs = plot_results.load_runs(results, REFERENCE_EXPERIMENTS | TECHNIQUE_EXPERIMENTS)
    rows = [row for run in runs if (row := describe_run(run)) is not None]
    add_tpot_speedup(rows)
    return sorted(
        rows, key=lambda r: (r["experiment"], r["model"], r["variant"], r["N"], r["repeat"])
    )


# --------------------------------------------------------------------------------------- figures
def values_by_n(rows: list[dict], field: str) -> dict[int, list[float]]:
    values = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            values[row["N"]].append(row[field])
    return values


def value_label(mean: float, field: str) -> str:
    """The mean above a bar; the SD is shown by the error bar, not in the text."""
    if field == "accuracy_finished":
        return f"{mean:.0%}"
    if mean >= 10_000:
        return f"{mean / 1000:.0f}k"
    return f"{mean:,.0f}" if mean >= 100 else f"{mean:.3g}"


def draw_bars(
    ax, series: list[tuple[str, list[dict], str]], field: str, ns: list[int], vertical: bool
) -> bool:
    """One group of bars per N, one bar per series; a series without data here gets no slot.

    Bar = mean over repeats, error bar = +-1 SD, dots = single runs. With many bars per group
    the value labels are written vertically, so that they do not overlap.
    """
    present = [(label, values, color) for label, rows, color in series
               if (values := values_by_n(rows, field))]  # fmt: skip
    width = 0.8 / max(1, len(present))
    for i, (label, values, color) in enumerate(present):
        offset = (i - (len(present) - 1) / 2) * width
        legend_label = label  # only the first bar of a series goes into the legend
        for j, n in enumerate(ns):
            if n not in values:
                continue
            x, runs = j + offset, values[n]
            mean = statistics.fmean(runs)
            sd = statistics.stdev(runs) if len(runs) > 1 else 0.0
            ax.bar(x, mean, width=width * 0.85, color=color, alpha=0.35, edgecolor=color, lw=1.5,
                   label=legend_label)  # fmt: skip
            legend_label = None
            if sd:
                ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=plot_results.INK, elinewidth=1.5,
                            capsize=4, capthick=1.5, zorder=4)  # fmt: skip
            ax.plot([x] * len(runs), runs, "o", color=color, mec="white", mew=1, ms=5, zorder=5)
            # above the error bar and every single-run dot, on a white box over grid lines
            ax.annotate(value_label(mean, field), (x, max(mean + sd, max(runs))), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.5 if vertical else 7, rotation=90 if vertical else 0,
                        color=plot_results.INK, zorder=6,
                        bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none",
                              "alpha": 0.85})  # fmt: skip
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.36 if vertical else 0.2)
    return bool(present)


def variant_colors(variants: list[str], model: str) -> dict[str, str]:
    """One setting: the model's colour. Several (a k sweep): one series colour per setting."""
    if len(variants) == 1:
        return {variants[0]: plot_results.MODEL_COLORS.get(model, SERIES_COLORS[0])}
    return {variant: SERIES_COLORS[i % len(SERIES_COLORS)] for i, variant in enumerate(variants)}


def complete_ns(technique_rows: list[dict], variants: list[str]) -> list[int]:
    """The N at which every setting was measured; all N if there is none yet."""
    measured = {(row["variant"], row["N"]) for row in technique_rows}
    all_ns = sorted({row["N"] for row in technique_rows})
    ns = [n for n in all_ns if all((variant, n) in measured for variant in variants)]
    return ns or all_ns


def left_out_note(technique_rows: list[dict], variants: list[str], ns: list[int]) -> str:
    """Names the runs outside the grid of drawn settings and N, with their mean S."""
    s_by_point = defaultdict(list)
    for row in technique_rows:
        if row["variant"] not in variants or row["N"] not in ns:
            s_by_point[(row["variant"], row["N"])].append(row["S"])
    if not s_by_point:
        return ""
    points = [
        f"{variant} at N = {n} (S = {statistics.fmean(s):.0f})"
        for (variant, n), s in sorted(s_by_point.items(), key=lambda item: item[0][1])
    ]
    return "Not drawn, because outside the full grid of settings and N: " + "; ".join(points)


def figure_rows(rows: list[dict], experiment: str, model: str) -> tuple[list[dict], list[dict]]:
    """Runs of one experiment and model, and the runs without a technique at the same N."""
    technique_rows = [
        row for row in rows if row["experiment"] == experiment and row["model"] == model
    ]
    technique_ns = {row["N"] for row in technique_rows}
    reference_rows = [
        row
        for row in rows
        if row["experiment"] in REFERENCE_EXPERIMENTS
        and row["model"] == model
        and row["N"] in technique_ns
    ]
    return technique_rows, reference_rows


def thousands(value: float, _position) -> str:
    return f"{value / 1000:g}k"


def plot_experiment(rows: list[dict], experiment: str, model: str, out: Path) -> Path:
    title, reference_label, panels = FIGURES[experiment]
    technique_rows, reference_rows = figure_rows(rows, experiment, model)
    k_of_variant = {row["variant"]: row["k"] or 0 for row in technique_rows}
    ns_of_variant = defaultdict(set)
    for row in technique_rows:
        ns_of_variant[row["variant"]].add(row["N"])
    variants = sorted(
        (variant for variant, ns in ns_of_variant.items() if len(ns) > 1),
        key=lambda variant: (k_of_variant[variant], variant),
    )
    colors = variant_colors(variants, model)
    ns = complete_ns(technique_rows, variants)
    note = left_out_note(technique_rows, variants, ns)
    if note:
        print(f"{experiment} {model}: {note}")
    series = [(reference_label, reference_rows, plot_results.INK2)] + [
        (variant, [row for row in technique_rows if row["variant"] == variant], colors[variant])
        for variant in variants
    ]
    vertical = len(series) >= VERTICAL_LABELS_FROM
    headroom = 1.35 if vertical else 1.1

    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
    for ax, (field, panel_title) in zip(axes.flat, panels, strict=True):
        drawn = draw_bars(ax, series, field, ns, vertical)
        if field == "tpot_speedup":
            ax.axhline(1, color=plot_results.INK2, linewidth=1, linestyle=":")
        if field == "accuracy_finished":
            ax.set_ylim(0, headroom if vertical else 1.12)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        if field == "kv_cache_tokens":
            ax.yaxis.set_major_formatter(thousands)
        if field in ("kv_cache_tokens", "preemptions", "server_rss_gib_max", "pcie_rx_gib_s_mean"):
            # from 0; up to at least 1 when every value is 0
            ax.set_ylim(0, max(ax.get_ylim()[1] * headroom, 1))
        if field == "preemptions":
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if not drawn:
            ax.set_yticks([])
            ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center",
                    color=plot_results.INK2)  # fmt: skip
        ax.set_title(panel_title, loc="left")
        ax.set_xticks(range(len(ns)), labels=[str(n) for n in ns])
        ax.set_xlabel("concurrency N (parallel requests)")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(f"{experiment}, {title}, {model}: bar = mean, error bar = ±1 SD, dots = single"
                 f" runs; grey = {reference_label} (B0 at N = 1, E3x at N ≥ 2)", x=0.01,
                 ha="left", color=plot_results.INK, fontsize=11)  # fmt: skip
    if note:
        fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=9, color=plot_results.INK2)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(labels),
               fontsize=8.5)  # fmt: skip
    path = out / f"{experiment.lower()}_{model}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "speculative_offloading")
    args = parser.parse_args(argv)

    rows = load_rows(args.results)
    technique_rows = [row for row in rows if row["experiment"] in TECHNIQUE_EXPERIMENTS]
    if not technique_rows:
        print(f"No E4/E5 runs in {args.results} yet: nothing to plot.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "runs.csv")
    written = []
    for experiment in sorted({row["experiment"] for row in technique_rows}):
        models = sorted({row["model"] for row in technique_rows if row["experiment"] == experiment})
        written += [plot_experiment(rows, experiment, model, args.out) for model in models]
    print(f"{len(rows)} runs -> {args.out / 'runs.csv'} and {', '.join(p.name for p in written)}")
    for experiment, model, n in points_without_reference(rows):
        print(f"Note: {experiment} {model} at N = {n} has no run without the technique to compare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
