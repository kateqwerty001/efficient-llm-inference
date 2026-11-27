# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Build the extended 5,000-task order data/math5000_order.json.

  positions    0..499   the committed MATH-500 order (data/math500_order.json), unchanged
  positions  500..4999  the other 4,500 MATH test problems, stratified the same way (§4.2)

Because the first 500 positions are identical, a run that never got past task 500 gives the same
result on either queue (same tasks, same order, same per-task seeds). Only configurations that
used up the 500-task queue need the longer one. The file holds only ids, so it is committed;
the problems themselves come from scripts/fetch_math_extra.py (not committed).

Usage:
  python scripts/fetch_math_extra.py          # first, once per machine
  python scripts/make_order_5000.py           # writes the order, prints the balance table
  python scripts/make_order_5000.py --check   # verifies the committed file
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_order as mo  # noqa: E402

EXTRA = mo.ROOT / "data" / "math_extra" / "math_test4500.jsonl"
OUT = mo.ROOT / "data" / "math5000_order.json"
EXTRA_SEED = f"{mo.SEED}-extra"


def build() -> tuple[list[str], list[dict], list[str]]:
    base = json.loads(mo.OUT.read_text(encoding="utf-8"))["order"]
    extra = mo.load_tasks(EXTRA)
    extra_order = mo.make_order(extra, seed=EXTRA_SEED)
    order = base + extra_order
    assert len(base) == 500 and len(extra_order) == 4500 and len(set(order)) == 5000
    return order, extra, extra_order


def main(argv: list[str]) -> int:
    order, extra, extra_order = build()
    if "--check" in argv:
        ok = json.loads(OUT.read_text(encoding="utf-8"))["order"] == order
        print("order file matches" if ok else "ORDER FILE DIFFERS from the algorithm output")
        return 0 if ok else 1
    OUT.write_text(
        json.dumps(
            {
                "description": "Extended task order: MATH-500 order (positions 0-499, unchanged)"
                " + the other 4,500 MATH test problems (stratified). Never change.",
                "sources": [
                    "HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                    "openai/prm800k@7ecc794703b2877f63226f2477a49b34f9b25163"
                    " prm800k/math_splits/train.jsonl (test/ ids)",
                ],
                "licence": "MIT (MATH © 2021 Dan Hendrycks; PRM800K © 2023 OpenAI)",
                "seed": mo.SEED,
                "extra_seed": EXTRA_SEED,
                "order": order,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT.relative_to(mo.ROOT)} ({len(order)} tasks)\n")
    print("Balance of the appended 4,500 (prefix k of positions 500+):\n")
    print(mo.balance_table(extra, extra_order))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
