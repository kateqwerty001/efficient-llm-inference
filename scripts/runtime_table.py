# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Runtime and memory of every finished run, measured (Phase-2 criterion 2.7).

Reads the committed run folders (results/<experiment>/<run_id>/: meta.json, summary.json,
config.yaml) and writes:
  figures/runtime_memory.csv   one row per run
  (stdout)                     two Markdown tables, ready for the report: the baseline (B0 and
                               the concurrency sweep, BF16 without a technique) per model, and
                               the runs with a technique (E1, E2, E4, E5) per setting

Every number comes from the run's own measurements: vLLM start-up time and memory split from the
server log, GPU memory and energy from NVML (1 s samples), timing from the runner. There is no
training in this project; all times are inference times.

Usage:
  uv run python scripts/runtime_table.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ("B0", "E3", "E3x")  # BF16 without a technique, as in scripts/latex_tables.py
COLS = [
    "experiment", "model", "N", "repeat", "node", "gpu", "startup_s", "elapsed_s",
    "tasks_finished", "S", "output_tokens", "throughput_tok_s", "latency_median_s",
    "latency_p95_s", "ttft_median_s", "tpot_median_ms", "weights_gib", "kv_cache_gib",
    "kv_cache_tokens", "gpu_mem_max_gib", "kv_usage_mean", "preemptions", "energy_wh",
    "energy_wh_per_correct", "run_id",
]  # fmt: skip


def load(results: Path) -> list[dict]:
    rows = []
    for sp in sorted(results.glob("*/*/summary.json")):
        d = sp.parent
        s = json.loads(sp.read_text("utf-8"))
        m = json.loads((d / "meta.json").read_text("utf-8"))
        c = yaml.safe_load((d / "config.yaml").read_text("utf-8"))
        log = s.get("server_log") or {}
        tpot = s["tpot_s"]["median"]
        mem = s.get("gpu_mem_used_mib_max")
        rows.append({
            "experiment": c["experiment"], "model": c["model"]["served_name"],
            "N": int(c["run"]["concurrency"]), "repeat": int(c["run"].get("repeat", 0)),
            "node": m.get("node"), "gpu": (m.get("gpu") or {}).get("gpu_name"),
            "startup_s": m.get("server_startup_s"), "elapsed_s": s["elapsed_s"],
            "tasks_finished": s["tasks_finished"], "S": s["S"],
            "output_tokens": s["output_tokens_total"], "throughput_tok_s": s["throughput_tok_s"],
            "latency_median_s": s["latency_s"]["median"], "latency_p95_s": s["latency_s"]["p95"],
            "ttft_median_s": s["ttft_s"]["median"],
            "tpot_median_ms": 1000 * tpot if tpot else None,
            "weights_gib": log.get("weights_gib"), "kv_cache_gib": log.get("kv_cache_gib"),
            "kv_cache_tokens": log.get("kv_cache_tokens"),
            "gpu_mem_max_gib": mem / 1024 if mem else None,
            "kv_usage_mean": s["kv_usage"]["mean"], "preemptions": s.get("preemptions"),
            "energy_wh": s.get("energy_wh"),
            "energy_wh_per_correct": s.get("energy_wh_per_correct"),
            "run_id": d.name,
            "technique": technique(c),  # not in the CSV
        })  # fmt: skip
    return rows


def technique(c: dict) -> str:
    """What a run changes against the BF16 baseline, read from its config ("" for nothing)."""
    srv = c.get("server") or {}
    parts = [f"{q} weights" for q in ("FP8", "AWQ", "GPTQ") if q in c["model"]["id"].upper()]
    if srv.get("kv_cache_dtype", "auto") != "auto":
        parts.append(f"{str(srv['kv_cache_dtype']).upper()} KV cache")
    if spec := srv.get("speculative"):
        method = spec.get("method", "")
        if method == "draft_model":
            method = "draft " + str(spec.get("model", "")).split("/")[-1]
        elif "mtp" in method:
            method = "MTP"
        parts.append(f"{method}, k = {spec.get('num_speculative_tokens')}")
    if srv.get("cpu_offload_gb"):
        parts.append(f"CPU offload {srv['cpu_offload_gb']} GB")
    return "; ".join(parts)


def span(vals: list[float], fmt: str) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
    return lo if lo == hi else f"{lo}–{hi}"


def ranged(key: str, fmt: str):
    return lambda rs: span([r[key] for r in rs], fmt)


def mean_where(key: str, fmt: str, keep: Callable[[dict], bool]):
    def cell(rs: list[dict]) -> str:
        vals = [r[key] for r in rs if keep(r) and r[key] is not None]
        return fmt.format(st.fmean(vals)) if vals else "–"

    return cell


def b0_mean(key: str, fmt: str):
    return mean_where(key, fmt, lambda r: r["experiment"] == "B0")


def n1_mean(key: str, fmt: str):
    return mean_where(key, fmt, lambda r: r["N"] == 1)


def peak(rs: list[dict]) -> str:
    """Highest mean throughput over the repeats at one N, with that N."""
    by_n: dict[int, list[float]] = {}
    for r in rs:
        by_n.setdefault(r["N"], []).append(r["throughput_tok_s"])
    n = max(by_n, key=lambda k: st.fmean(by_n[k]))
    return f"{st.fmean(by_n[n]):,.0f} (N = {n})"


SPEC = [
    ("runs (B0 + sweep)", lambda rs: str(len(rs))),
    ("vLLM start-up, s (not in the budget)", ranged("startup_s", "{:,.0f}")),
    ("model weights in GPU memory, GiB", ranged("weights_gib", "{:.2f}")),
    ("KV cache, GiB", ranged("kv_cache_gib", "{:.1f}")),
    ("KV cache, tokens", ranged("kv_cache_tokens", "{:,.0f}")),
    ("GPU memory used, max (NVML), GiB", ranged("gpu_mem_max_gib", "{:.1f}")),
    ("throughput at N = 1 (B0), tokens/s", b0_mean("throughput_tok_s", "{:.1f}")),
    ("time per output token at N = 1 (B0), ms", b0_mean("tpot_median_ms", "{:.1f}")),
    ("median latency per problem at N = 1 (B0), s", b0_mean("latency_median_s", "{:.0f}")),
    ("peak throughput (mean over repeats), tokens/s (at N)", peak),
    ("GPU energy per run, Wh", ranged("energy_wh", "{:,.0f}")),
    ("GPU energy per correct answer, Wh", ranged("energy_wh_per_correct", "{:.2f}")),
]

# columns of the technique table (one row per experiment, model and technique)
TECH_SPEC = [
    ("runs", lambda rs: str(len(rs))),
    ("N", lambda rs: ", ".join(str(n) for n in sorted({r["N"] for r in rs}))),
    ("vLLM start-up, s", ranged("startup_s", "{:,.0f}")),
    ("weights in GPU memory, GiB", ranged("weights_gib", "{:.2f}")),
    ("KV cache, tokens", ranged("kv_cache_tokens", "{:,.0f}")),
    ("GPU memory used, max, GiB", ranged("gpu_mem_max_gib", "{:.1f}")),
    ("throughput at N = 1, tokens/s", n1_mean("throughput_tok_s", "{:.1f}")),
    ("peak throughput (mean over repeats), tokens/s (at N)", peak),
    ("GPU energy per correct answer, Wh", ranged("energy_wh_per_correct", "{:.2f}")),
]


def baseline_table(rows: list[dict]) -> list[str]:
    models = sorted({r["model"] for r in rows})
    lines = ["| | " + " | ".join(models) + " |", "|" + "---|" * (len(models) + 1)]
    for label, fn in SPEC:
        cells = [fn([r for r in rows if r["model"] == m]) for m in models]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    return lines


def technique_table(rows: list[dict]) -> list[str]:
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["experiment"], r["model"], r["technique"]), []).append(r)
    head = ["experiment", "model", "technique"] + [label for label, _ in TECH_SPEC]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key in sorted(groups):
        cells = list(key) + [fn(groups[key]) for _, fn in TECH_SPEC]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main() -> int:
    rows = load(ROOT / "results")
    if not rows:
        print("no finished runs under results/", file=sys.stderr)
        return 1
    out = ROOT / "figures" / "runtime_memory.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["model"], r["experiment"], r["N"], r["repeat"])):
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    gpus = ", ".join(sorted({r["gpu"] for r in rows if r["gpu"]}))
    nodes = ", ".join(sorted({r["node"] for r in rows if r["node"]}))
    print(f"Hardware: 1x {gpus} per run (nodes {nodes}); {len(rows)} runs; "
          "budget 3,600 s of inference per run (start-up excluded).\n")  # fmt: skip
    base = [r for r in rows if r["experiment"] in BASELINE]
    other = [r for r in rows if r["experiment"] not in BASELINE]
    print(f"Baseline (BF16, no technique): {', '.join(BASELINE)}, {len(base)} runs\n")
    print("\n".join(baseline_table(base)))
    if other:
        exps = ", ".join(sorted({r["experiment"] for r in other}))
        print(f"\nRuns with a technique: {exps}, {len(other)} runs\n")
        print("\n".join(technique_table(other)))
    print(f"\nwrote {out.relative_to(ROOT)} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
