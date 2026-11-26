# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Build the fixed task order data/math500_order.json (docs/EXPERIMENT_PLAN.md §4.2).

Stratified interleaving over (level, subject), seed 2026: every prefix of the order has the
same level/subject mix as the full set (up to about one task per stratum).
Generated once and committed; never regenerate it after runs exist.

Usage:
  python scripts/make_order.py            # writes data/math500_order.json, prints the balance table
  python scripts/make_order.py --check    # only verifies that the committed file matches
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "math500" / "math500.jsonl"
OUT = ROOT / "data" / "math500_order.json"
PREFIXES = (25, 50, 100, 200)


def load_tasks(path: Path = DATA) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_order(tasks: list[dict], seed: int = SEED) -> list[str]:
    strata: dict[tuple[int, str], list[str]] = {}
    for t in tasks:
        strata.setdefault((int(t["level"]), t["subject"]), []).append(t["unique_id"])
    keyed: list[tuple[float, str]] = []
    for (level, subject), ids in sorted(strata.items()):
        # String seeds are hashed deterministically by random (independent of PYTHONHASHSEED).
        rng = random.Random(f"{seed}|{level}|{subject}")
        ids = sorted(ids)
        rng.shuffle(ids)
        u = rng.random()
        n = len(ids)
        keyed.extend(((r + u) / n, uid) for r, uid in enumerate(ids))
    keyed.sort()
    return [uid for _, uid in keyed]


def balance_table(tasks: list[dict], order: list[str]) -> str:
    by_id = {t["unique_id"]: t for t in tasks}
    n = len(order)
    lines = []
    for field in ("level", "subject"):
        full = Counter(by_id[u][field] for u in order)
        cats = sorted(full)
        header = f"{field:<24}" + "".join(f"{f'k={k}':>9}" for k in PREFIXES) + f"{'full %':>9}"
        lines.append(header)
        for c in cats:
            row = f"{str(c):<24}"
            for k in PREFIXES:
                got = sum(1 for u in order[:k] if by_id[u][field] == c)
                row += f"{100 * got / k:>8.1f}%"
            row += f"{100 * full[c] / n:>8.1f}%"
            lines.append(row)
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    tasks = load_tasks()
    order = make_order(tasks)
    assert len(order) == len(set(order)) == len(tasks) == 500
    if "--check" in argv:
        committed = json.loads(OUT.read_text(encoding="utf-8"))["order"]
        ok = committed == order
        print("order file matches" if ok else "ORDER FILE DIFFERS from the algorithm output")
        return 0 if ok else 1
    OUT.write_text(
        json.dumps(
            {
                "description": "Fixed MATH-500 task order (EXPERIMENT_PLAN §4.2). Never change.",
                "dataset": "HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                "licence": "MIT (see data/math500/LICENSE)",
                "seed": SEED,
                "order": order,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({len(order)} tasks)\n")
    print(balance_table(tasks, order))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
