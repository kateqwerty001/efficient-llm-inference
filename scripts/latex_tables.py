# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""LaTeX tables of the measured results, for the report.

Reads the committed run folders (results/<experiment>/<run_id>/: summary.json, meta.json,
config.yaml) of the baseline B0 and the concurrency sweep (E3x, plus E3) and writes three LaTeX
tables:

  figures/tables/b0.tex        \\label{tab:b0}       B0 per model, mean and SD over the repeats
  figures/tables/e3.tex        \\label{tab:e3}       sweep per model and N (B0 as the row N = 1)
  figures/tables/runtime.tex   \\label{tab:runtime}  runtime and GPU memory per model

Each file holds one table environment, ready to paste into the report or to \\input. The tables
use booktabs rules, so the report needs \\usepackage{booktabs}. The numbers are rounded for
reading; figures/concurrency/runs.csv and figures/runtime_memory.csv keep full precision.

Which runs count is the rule of scripts/plot_results.py (plan §4.4 and §13, 2026-11-29): every
result counts as a run on the 5,000-task queue. A run on the 500-task queue is used only if it
still had unstarted tasks when the hour ended (then it is identical to a 5,000-task run), and at
the same model and N a run on the 5,000-task queue is preferred.

Usage:
  uv run python scripts/latex_tables.py
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "tables"
MODEL_NAMES = {"qwen3-8b": "Qwen3-8B", "qwen3-14b": "Qwen3-14B", "qwen3.5-9b": "Qwen3.5-9B"}
EXPERIMENTS = ("B0", "E3", "E3x")
SWEEP = ("E3", "E3x")


def load(results: Path) -> list[dict]:
    """One dict per finished B0 / E3 / E3x run that counts (module docstring), with the fields
    the tables need."""
    runs = []
    for sp in sorted(results.glob("*/*/summary.json")):
        d = sp.parent
        c = yaml.safe_load((d / "config.yaml").read_text("utf-8"))
        if c["experiment"] not in EXPERIMENTS:
            continue
        s = json.loads(sp.read_text("utf-8"))
        short = "5000" not in str(c["run"]["order_file"])
        if short and s["status_counts"].get("not_started", 0) == 0:
            continue  # used up the 500-task queue: S capped by the queue, not reported
        m = json.loads((d / "meta.json").read_text("utf-8"))
        log = s.get("server_log") or {}
        mem = s.get("gpu_mem_used_mib_max")
        tpot = s["tpot_s"]["median"]
        runs.append({
            "exp": c["experiment"], "model": c["model"]["served_name"],
            "N": int(c["run"]["concurrency"]), "S": s["S"], "S1800": s["S(1800)"],
            "finished": s["tasks_finished"], "acc": 100 * s["accuracy_finished"],
            "short_queue": short,
            "elapsed_s": s["elapsed_s"], "tok_s": s["throughput_tok_s"],
            "latency": s["latency_s"]["median"], "ttft": s["ttft_s"]["median"],
            "tpot_ms": 1000 * tpot if tpot else math.nan, "kv": 100 * s["kv_usage"]["mean"],
            "preempt": s.get("preemptions") or 0, "wh_correct": s.get("energy_wh_per_correct"),
            "wh": s.get("energy_wh"), "out_tokens": s["output_tokens_total"],
            "out_len": s["output_len"]["mean"], "startup_s": m.get("server_startup_s"),
            "weights": log.get("weights_gib"), "kv_gib": log.get("kv_cache_gib"),
            "kv_tokens": log.get("kv_cache_tokens"),
            "mem_max": mem / 1024 if mem else None,
        })  # fmt: skip
    return runs


def models_of(runs: list[dict]) -> list[str]:
    order = list(MODEL_NAMES)
    return sorted(
        {r["model"] for r in runs}, key=lambda m: (order.index(m) if m in order else 99, m)
    )


def name(model: str) -> str:
    return MODEL_NAMES.get(model, model)


# ---- number formatting -------------------------------------------------------------------------


def num(x: float, decimals: int) -> str:
    """A number for math mode, with {,} as the thousands separator."""
    return f"{x:,.{decimals}f}".replace(",", "{,}")


def sd_decimals(sd: float) -> int:
    """Decimals that keep one significant digit of the SD (two if that digit is 1)."""
    if sd <= 0 or not math.isfinite(sd):
        return 1
    exp = math.floor(math.log10(sd))
    lead = int(sd / 10**exp)
    return max(0, -exp + (1 if lead == 1 else 0))


def mean_sd(vals: list[float], min_decimals: int = 0) -> str:
    """Mean ± sample SD, both rounded to the precision of the SD."""
    if len(vals) < 2:
        return f"${num(vals[0], min_decimals)}$"
    m, sd = st.fmean(vals), st.stdev(vals)
    d = min(3, max(min_decimals, sd_decimals(sd)))
    return f"${num(m, d)} \\pm {num(sd, d)}$"


def short(x: float | None) -> str:
    """Two significant digits below 10, whole numbers above."""
    if x is None or not math.isfinite(x):
        return "--"
    if x < 1:
        return f"${x:.2f}$"
    if x < 10:
        return f"${x:.1f}$"
    return f"${num(x, 0)}$"


def energy(x: float) -> str:
    """Wh per correct answer: one decimal from 1 Wh up, two below."""
    return f"${num(x, 1 if x >= 1 else 2)}$" if math.isfinite(x) else "--"


def span(vals: list[float], decimals: int) -> str:
    vals = [v for v in vals if v is not None]
    lo, hi = num(min(vals), decimals), num(max(vals), decimals)
    return f"${lo}$" if lo == hi else f"${lo}$--${hi}$"


# ---- tables ------------------------------------------------------------------------------------


def table_b0(runs: list[dict]) -> str:
    b0 = [r for r in runs if r["exp"] == "B0"]
    models = models_of(b0)
    reps = {m: [r for r in b0 if r["model"] == m] for m in models}
    n_rep = sorted({len(v) for v in reps.values()})
    rows: list[tuple[str, Callable[[list[dict]], str]]] = [
        ("Correct in 1~h, $S$", lambda rs: mean_sd([r["S"] for r in rs], 1)),
        ("Correct in 30~min, $S(1800)$", lambda rs: mean_sd([r["S1800"] for r in rs], 1)),
        ("Finished answers", lambda rs: mean_sd([r["finished"] for r in rs], 1)),
        ("Accuracy on finished (\\%)", lambda rs: mean_sd([r["acc"] for r in rs], 1)),
        ("Throughput (tokens/s)", lambda rs: mean_sd([r["tok_s"] for r in rs], 1)),
        ("Median TPOT (ms)", lambda rs: mean_sd([r["tpot_ms"] for r in rs], 1)),
        ("Median latency (s)", lambda rs: mean_sd([r["latency"] for r in rs], 1)),
        ("Mean answer (tokens)", lambda rs: mean_sd([r["out_len"] for r in rs])),
        ("Energy per correct (Wh)", lambda rs: mean_sd([r["wh_correct"] for r in rs], 1)),
    ]
    reps_txt = " or ".join(str(n) for n in n_rep)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}l" + "r" * len(models) + "@{}}",
        "\\toprule",
        " & " + " & ".join(name(m) for m in models) + " \\\\",
        "\\midrule",
    ]
    lines += [
        label + " & " + " & ".join(fn(reps[m]) for m in models) + " \\\\" for label, fn in rows
    ]
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Baseline B0: one request at a time ($N=1$), BF16 weights, vLLM limited to 48~GB "
        "of GPU memory, one hour per run, MATH-500 problems (test split) in a fixed order. "
        f"Mean $\\pm$ sample standard deviation over {reps_txt} one-hour repeats per model. "
        "$S$ counts the problems "
        "answered correctly within the hour. TPOT: time per output token. Latency runs from "
        "sending a problem to the last token of its answer. Energy: GPU energy per correct "
        "answer.}",
        "\\label{tab:b0}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def table_e3(runs: list[dict]) -> str:
    models = models_of(runs)
    header = [
        "$N$", "$S$", "$S(1800)$", "Fin.", "Acc.", "Thr.", "Lat.", "TTFT", "TPOT", "KV",
        "Preempt.", "Energy",
    ]  # fmt: skip
    units = [
        "", "", "", "", "(\\%)", "(tok/s)", "(s)", "(s)", "(ms)", "(\\%)", "",
        "(Wh)",
    ]  # fmt: skip
    ncol = len(header)
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{@{}r" + "r" * (ncol - 1) + "@{}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        " & ".join(units) + " \\\\",
    ]
    sizes: set[int] = set()  # runs per row, for the caption
    for m in models:
        rs = [r for r in runs if r["model"] == m]
        if not rs:
            continue
        lines += ["\\midrule", f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{name(m)}}}}} \\\\"]
        b0 = [r for r in rs if r["exp"] == "B0"]
        groups = [("1", b0)] if b0 else []
        for n in sorted({r["N"] for r in rs if r["exp"] in SWEEP}):
            g = [r for r in rs if r["exp"] in SWEEP and r["N"] == n]
            groups.append((str(n), [r for r in g if not r["short_queue"]] or g))
        sizes |= {len(g) for _, g in groups}
        for label, g in groups:

            def mean(key: str, g: list[dict] = g) -> float:
                vals = [r[key] for r in g if r[key] is not None]
                return st.fmean(vals) if vals else math.nan

            lines.append(" & ".join([
                f"${label}$",
                f"${num(mean('S'), 1 if len(g) > 1 else 0)}$",
                f"${num(mean('S1800'), 1 if len(g) > 1 else 0)}$",
                f"${num(mean('finished'), 1 if len(g) > 1 else 0)}$",
                f"${num(mean('acc'), 1)}$",
                f"${num(mean('tok_s'), 0)}$",
                f"${num(mean('latency'), 0)}$",
                short(mean("ttft")),
                f"${num(mean('tpot_ms'), 1)}$",
                f"${num(mean('kv'), 0)}$",
                f"${num(mean('preempt'), 0)}$",
                energy(mean("wh_correct")),
            ]) + " \\\\")  # fmt: skip
    if sizes == {1}:
        runs_txt = "one run per setting"
    elif len(sizes) == 1:
        runs_txt = f"each row is the mean of {sizes.pop()} one-hour runs"
    else:
        runs_txt = f"each row is the mean of {min(sizes)} to {max(sizes)} one-hour runs"
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Concurrency sweep: each model served with $N$ requests in flight for one "
        "hour under the 48~GB memory budget, on a fixed-order queue of 5,000 MATH test problems "
        "(test split) that starts with the 500 MATH-500 problems, so that no setting runs out "
        f"of problems ({runs_txt}; the row $N=1$ is the B0 baseline of "
        "Table~\\ref{tab:b0}). $S$: problems answered correctly within the hour; $S(1800)$: within "
        "the first 30~minutes. Fin.: finished answers. Acc.: accuracy on finished answers. "
        "Thr.: generated tokens per second. Lat., "
        "TTFT, TPOT: median latency per problem, time to first token and time per output token. "
        "KV: mean KV-cache usage. Preempt.: requests preempted because the KV cache was full. "
        "Energy: GPU energy per correct answer.}",
        "\\label{tab:e3}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def table_runtime(runs: list[dict]) -> str:
    models = models_of(runs)

    def per_model(fn: Callable[[list[dict]], str]) -> str:
        return " & ".join(fn([r for r in runs if r["model"] == m]) for m in models)

    def b0(key: str, d: int) -> Callable[[list[dict]], str]:
        return lambda rs: f"${num(st.fmean(r[key] for r in rs if r['exp'] == 'B0'), d)}$"

    def rng(key: str, d: int) -> Callable[[list[dict]], str]:
        return lambda rs: span([r[key] for r in rs], d)

    def peak(rs: list[dict]) -> str:  # highest mean over the repeats at one N, as in tab:e3
        by_n: dict[int, list[float]] = {}
        for r in rs:
            by_n.setdefault(r["N"], []).append(r["tok_s"])
        n = max(by_n, key=lambda k: st.fmean(by_n[k]))
        return f"${num(st.fmean(by_n[n]), 0)}$ ({n})"

    def per_mtok(rs: list[dict]) -> str:  # runs with too few finished answers would be noise
        return span([1e6 * r["S"] / r["out_tokens"] for r in rs if r["finished"] >= 50], 0)

    def kv_thousands(rs: list[dict]) -> str:
        return span([r["kv_tokens"] / 1000 for r in rs if r["kv_tokens"]], 1)

    rows = [
        ("Runs (B0 and sweep)", lambda rs: str(len(rs))),
        ("Server start-up (s)$^{a}$", rng("startup_s", 0)),
        ("Weights (GiB)", rng("weights", 2)),
        ("KV cache (GiB)", rng("kv_gib", 1)),
        ("KV cache ($10^3$ tokens)", kv_thousands),
        ("Max GPU memory (GiB)$^{b}$", rng("mem_max", 1)),
        ("Throughput, $N=1$ (tok/s)", b0("tok_s", 1)),
        ("TPOT, $N=1$ (ms)", b0("tpot_ms", 1)),
        ("Peak tok/s (at $N$)", peak),
        ("Energy per run (Wh)", rng("wh", 0)),
        ("Energy per correct (Wh)", rng("wh_correct", 2)),
        ("Correct per $10^6$ tokens", per_mtok),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}l" + "r" * len(models) + "@{}}",
        "\\toprule",
        " & " + " & ".join(name(m) for m in models) + " \\\\",
        "\\midrule",
    ]
    lines += [f"{label} & {per_model(fn)} \\\\" for label, fn in rows]
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Runtime and GPU memory of every reported B0 and concurrency-sweep run "
        "(ranges over the runs), each on one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU "
        "with vLLM limited to 50\\% of its 96~GB. There is "
        "no training: all times are inference. $N$: requests in flight. TPOT: median time per "
        "output token. Peak tok/s: highest mean throughput over the repeats at one $N$. Energy: "
        "GPU energy, per one-hour run and per correct answer. Correct per $10^6$ tokens: correct "
        "answers per million generated tokens, in runs with at least 50 finished answers. "
        "$^{a}$Until the vLLM server answers; not part of the one-hour budget. $^{b}$Whole "
        "device, from NVML samples every second; it includes memory that vLLM allocates outside "
        "its limit.}",
        "\\label{tab:runtime}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    runs = load(ROOT / "results")
    if not runs:
        print("no finished B0, E3 or E3x runs under results/", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for fname, build in (
        ("b0.tex", table_b0),
        ("e3.tex", table_e3),
        ("runtime.tex", table_runtime),
    ):
        path = OUT / fname
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(build(runs))
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    print(f"{len(runs)} runs; the report needs \\usepackage{{booktabs}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
