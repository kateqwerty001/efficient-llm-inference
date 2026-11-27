# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Download the 4,500 MATH test problems that are NOT in MATH-500 (for the 5,000-task queue).

Source: OpenAI PRM800K, ``prm800k/math_splits/train.jsonl`` at a pinned commit (MIT licence).
That file holds the 12,000 MATH problems outside MATH-500; the ones whose ``unique_id`` starts
with ``test/`` are the rest of the original MATH test split, with the answer already extracted
(same fields as MATH-500). One duplicated entry is dropped, giving 4,500 tasks.

The output is NOT committed (data/math_extra/ is gitignored): the original MATH dataset was taken
down from Hugging Face after a DMCA notice, so we do not redistribute it. Run this on each machine
that needs it (Eden login node, laptop for generating the order). SHA-256 is verified.

Output: data/math_extra/math_test4500.jsonl with fields
  index (500..4999, by unique_id), unique_id, subject, level, problem, answer

Usage:
  python scripts/fetch_math_extra.py                  # download from GitHub (git-LFS media URL)
  python scripts/fetch_math_extra.py path/train.jsonl # use an already downloaded copy
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

COMMIT = "7ecc794703b2877f63226f2477a49b34f9b25163"
URL = f"https://media.githubusercontent.com/media/openai/prm800k/{COMMIT}/prm800k/math_splits/train.jsonl"
SHA256 = "90d96daeac3fe343ebb1e22ce93dd99690f75983e957f88de42f87cffe1e8076"
N_EXPECTED = 4500

ROOT = Path(__file__).resolve().parents[1]
MATH500 = ROOT / "data" / "math500" / "math500.jsonl"
OUT_DIR = ROOT / "data" / "math_extra"
OUT = OUT_DIR / "math_test4500.jsonl"
FIRST_INDEX = 500  # MATH-500 uses 0..499; seeds are 1000 * repeat + index


def build(raw: bytes) -> list[dict]:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"SHA-256 mismatch: got {digest}, expected {SHA256}")
    math500 = {json.loads(x)["unique_id"] for x in MATH500.read_text("utf-8").splitlines() if x}
    seen: dict[str, dict] = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        uid = r["unique_id"]
        if not uid.startswith("test/") or uid in math500:
            continue
        if uid in seen:
            if (seen[uid]["problem"], seen[uid]["answer"]) != (r["problem"], r["answer"]):
                raise SystemExit(f"conflicting duplicate entries for {uid}")
            continue
        seen[uid] = r
    rows = []
    for i, uid in enumerate(sorted(seen)):
        r = seen[uid]
        rows.append(
            {
                "index": FIRST_INDEX + i,
                "unique_id": uid,
                "subject": r["subject"],
                "level": int(r["level"]),
                "problem": r["problem"],
                "answer": r["answer"],
            }
        )
    if len(rows) != N_EXPECTED:
        raise SystemExit(f"expected {N_EXPECTED} tasks, got {len(rows)}")
    return rows


def main(argv: list[str]) -> int:
    if argv:
        raw = Path(argv[0]).read_bytes()
    else:
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as r:
            raw = r.read()
    rows = build(raw)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "README.md").write_text(
        "# MATH test problems outside MATH-500 (not committed)\n\n"
        "Built by `scripts/fetch_math_extra.py` from OpenAI PRM800K"
        f" `prm800k/math_splits/train.jsonl` @ `{COMMIT}` (sha256 `{SHA256}`).\n\n"
        "Licence: MIT. MATH © 2021 Dan Hendrycks; PRM800K © 2023 OpenAI. The problems come from"
        " AoPS competitions; the original MATH dataset was taken down from Hugging Face after a"
        " DMCA notice, so this folder is gitignored and never redistributed.\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} tasks)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
