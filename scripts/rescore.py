# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Re-score finished runs with the current scorer, from the saved model outputs (no GPU).

For every run folder results/<experiment>/<run_id>/:
  - every finished task (correct / incorrect / parse_error / truncated) is scored again from its
    saved output with llm_inference.scoring.score; timeout, not_started and error stay as they
    are, because they depend on timing, not on the answer;
  - tasks.jsonl gets the new status and pred;
  - summary.json gets the new answer-dependent fields (S, S(t), accuracy_finished,
    status_counts, energy_wh_per_correct, by) and "scorer_version". Timing, throughput,
    memory and energy fields are not touched.
Dry run by default: prints what would change. --write applies it. Running it twice is a no-op.

Outputs are read from the run folder (outputs.jsonl.gz, committed) or, on Eden, from
$OUTPUT_DIR/<experiment>/<run_id>/outputs.jsonl.

Runs without saved outputs cannot be re-scored: they are listed as skipped and keep the S
scored by the runner. The exit code is 1 only if such a run was scored with an older scorer
version, because then its S cannot be brought up to date.

Usage:
  uv run python scripts/rescore.py                    # dry run over all runs in results/
  uv run python scripts/rescore.py --write
  uv run python scripts/rescore.py --exp B0,E3 --write
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # always the scorer of this checkout

from llm_inference.runner import summarize  # noqa: E402
from llm_inference.scoring import SCORER_VERSION, score  # noqa: E402

RESCORED = ("correct", "incorrect", "parse_error", "truncated")
SUMMARY_KEYS = ("accuracy_finished", "status_counts", "energy_wh_per_correct", "by")


def find_outputs(run_dir: Path) -> Path | None:
    out_root = Path(os.environ.get("OUTPUT_DIR") or ROOT / "outputs")
    for p in (
        run_dir / "outputs.jsonl.gz",
        run_dir / "outputs.jsonl",
        out_root / run_dir.parent.name / run_dir.name / "outputs.jsonl",
    ):
        if p.exists():
            return p
    return None


def read_outputs(path: Path) -> dict[int, dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return {o["pos"]: o for o in (json.loads(line) for line in f if line.strip())}


def rescore_run(run_dir: Path, write: bool) -> tuple[int, int, list[str]]:
    """Returns (S before, S after, one line per changed task)."""
    out_path = find_outputs(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    if out_path is None:
        raise FileNotFoundError(f"no outputs for {run_dir.name}")
    outputs = read_outputs(out_path)
    records = [json.loads(x) for x in (run_dir / "tasks.jsonl").read_text("utf-8").splitlines()]

    changes = []
    for rec in records:
        if rec.get("status") not in RESCORED:
            continue
        out = outputs.get(rec["pos"])
        if out is None:
            raise KeyError(f"{run_dir.name}: no saved output for task at pos {rec['pos']}")
        new = score(rec["gold"], out["content"], out["reasoning"], out["finish_reason"])
        if (new["status"], new["pred"]) != (rec["status"], rec["pred"]):
            changes.append(
                f"  pos {rec['pos']:>4} {rec['unique_id']}: {rec['status']} -> {new['status']}"
                f"   pred {rec['pred']!r} -> {new['pred']!r}   gold {rec['gold']!r}"
            )
            rec["status"], rec["pred"] = new["status"], new["pred"]

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text("utf-8"))
    new_sum = summarize(
        cfg, records, summary["elapsed_s"], run_dir / "timeseries.csv", summary["server_log"]
    )
    if new_sum["tasks_finished"] != summary["tasks_finished"]:  # rescoring never changes this
        raise RuntimeError(f"{run_dir.name}: tasks_finished changed, refusing to write")
    s_before = summary["S"]
    for key in [k for k in new_sum if k.startswith("S")] + list(SUMMARY_KEYS):
        summary[key] = new_sum[key]
    summary["scorer_version"] = SCORER_VERSION

    if write:  # same format as the runner: LF line ends, tasks.jsonl one JSON object per line
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        (run_dir / "tasks.jsonl").write_bytes(lines.encode("utf-8"))
        (run_dir / "summary.json").write_bytes(json.dumps(summary, indent=1).encode("utf-8"))
    return s_before, summary["S"], changes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--exp", default=None, help="comma-separated experiments, e.g. B0,E3")
    ap.add_argument("--write", action="store_true", help="apply the changes (default: dry run)")
    a = ap.parse_args(argv)
    # answers may contain characters a Windows console cannot encode (e.g. π, °): escape them
    sys.stdout.reconfigure(errors="backslashreplace")
    exps = set(a.exp.split(",")) if a.exp else None
    runs = [
        p.parent
        for p in sorted(Path(a.results).glob("*/*/summary.json"))
        if exps is None or p.parent.parent.name in exps
    ]
    if not runs:
        print(f"no finished runs under {a.results}", file=sys.stderr)
        return 1
    total, skipped, outdated = 0, Counter(), []
    for run_dir in runs:
        exp = run_dir.parent.name
        if find_outputs(run_dir) is None:
            summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
            version = summary.get("scorer_version", 1)  # missing = version 1
            skipped[exp] += 1
            note = ""
            if version != SCORER_VERSION:
                outdated.append(run_dir.name)
                note = f", scored with version {version}"
            print(f"{exp:4} {run_dir.name}  skipped: no saved outputs{note}")
            continue
        s0, s1, changes = rescore_run(run_dir, a.write)
        total += len(changes)
        print(f"{exp:4} {run_dir.name}  S {s0} -> {s1}  ({len(changes)} changed)")
        for line in changes:
            print(line)
    verb = "rewrote" if a.write else "would change"
    n_rescored = len(runs) - sum(skipped.values())
    print(f"\n{n_rescored} runs, scorer version {SCORER_VERSION}: {verb} {total} task(s)")
    if not a.write and total:
        print("dry run: nothing written; add --write to apply")
    if skipped:
        by_exp = ", ".join(f"{e}: {n}" for e, n in sorted(skipped.items()))
        print(
            f"skipped {sum(skipped.values())} run(s) without saved outputs ({by_exp}); "
            "they keep the S scored by the runner"
        )
    if outdated:
        print(
            f"error: {len(outdated)} skipped run(s) were scored with an older scorer version "
            f"and need their outputs to be brought up to date: {', '.join(outdated)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
