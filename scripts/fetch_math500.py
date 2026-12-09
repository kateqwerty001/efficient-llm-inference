# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Download MATH-500 at a pinned revision and build the benchmark files in data/math500/.

Outputs:
  data/math500/math500.jsonl   all 500 tasks, verbatim from Hugging Face (+ original index)
  data/math500/index.csv       one row per task: metadata and answer, no problem/solution text
  data/math500/README.md       data card: source, licence, statistics

Usage:
  python scripts/fetch_math500.py                 # download from Hugging Face
  python scripts/fetch_math500.py path/test.jsonl # use an already downloaded copy
The SHA-256 checksum is verified in both cases.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO = "HuggingFaceH4/MATH-500"
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/test.jsonl"

OUT = Path(__file__).resolve().parents[1] / "data" / "math500"
SUBJECTS = [
    "Prealgebra",
    "Algebra",
    "Number Theory",
    "Counting & Probability",
    "Geometry",
    "Intermediate Algebra",
    "Precalculus",
]


def load(local: str | None) -> bytes:
    if local:
        raw = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as r:
            raw = r.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"checksum mismatch: got {digest}, expected {SHA256}")
    return raw


def answer_kind(a: str) -> str:
    s = a.strip()
    if "\\begin{pmatrix}" in s:
        return "matrix/vector"
    if s.startswith(("(", "[", "\\left(", "\\left[")) and "," in s:
        return "tuple/interval"
    if s.lstrip("-").isdigit():
        return "integer"
    if "\\frac" in s or "\\dfrac" in s or "/" in s:
        return "fraction"
    if "\\sqrt" in s or "\\pi" in s:
        return "radical/pi expression"
    if any(c.isalpha() for c in s.replace("\\", "")):
        return "expression/text"
    return "other"


def main() -> None:
    rows = [
        json.loads(line)
        for line in load(sys.argv[1] if len(sys.argv) > 1 else None).decode("utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 500 and len({r["unique_id"] for r in rows}) == 500

    for i, r in enumerate(rows):
        r["index"] = i
        r["has_diagram"] = "[asy]" in r["problem"]
        r["answer_kind"] = answer_kind(r["answer"])

    OUT.mkdir(parents=True, exist_ok=True)

    with open(OUT / "math500.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            rec = {
                k: r[k]
                for k in ("index", "unique_id", "subject", "level", "problem", "solution", "answer")
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "index",
                "unique_id",
                "subject",
                "level",
                "answer",
                "answer_kind",
                "has_diagram",
                "problem_chars",
                "solution_chars",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["index"],
                    r["unique_id"],
                    r["subject"],
                    r["level"],
                    r["answer"],
                    r["answer_kind"],
                    int(r["has_diagram"]),
                    len(r["problem"]),
                    len(r["solution"]),
                ]
            )

    (OUT / "README.md").write_text(datacard(rows), encoding="utf-8")
    print(f"wrote {len(rows)} tasks to {OUT}")


def table(header: list[str], body: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def datacard(rows: list[dict]) -> str:
    n = len(rows)
    lv = Counter(r["level"] for r in rows)
    sj = Counter(r["subject"] for r in rows)
    cross = Counter((r["subject"], r["level"]) for r in rows)
    diag = Counter(r["level"] for r in rows if r["has_diagram"])
    kinds = Counter(r["answer_kind"] for r in rows)
    plen = sorted(len(r["problem"]) for r in rows)
    slen_by_level = {
        L: sorted(len(r["solution"]) for r in rows if r["level"] == L) for L in range(1, 6)
    }

    def med(xs: list[int]) -> int:
        return xs[len(xs) // 2]

    level_tbl = table(
        [
            "Level",
            "Tasks",
            "Share",
            "With [asy] diagram",
            "Median reference-solution length (chars)",
        ],
        [[L, lv[L], f"{lv[L] / n:.1%}", diag[L], med(slen_by_level[L])] for L in range(1, 6)]
        + [
            [
                "**Total**",
                n,
                "100%",
                sum(diag.values()),
                med(sorted(len(r["solution"]) for r in rows)),
            ]
        ],
    )
    subj_tbl = table(
        ["Subject"] + [f"L{L}" for L in range(1, 6)] + ["Total"],
        [[s] + [cross[(s, L)] for L in range(1, 6)] + [sj[s]] for s in SUBJECTS]
        + [["**Total**"] + [lv[L] for L in range(1, 6)] + [n]],
    )
    kind_tbl = table(["Answer kind (heuristic)", "Tasks"], [[k, v] for k, v in kinds.most_common()])

    ex = next(r for r in rows if r["level"] == 3 and not r["has_diagram"])

    return f"""# MATH-500: benchmark data

Generated by `scripts/fetch_math500.py`. Do not edit by hand; re-run the script instead.

## Source

| | |
|---|---|
| Dataset | [`{REPO}`](https://huggingface.co/datasets/{REPO}), split `test` |
| Pinned revision | `{REVISION}` |
| SHA-256 of `test.jsonl` | `{SHA256}` |
| Origin | 500-problem subset of the MATH test set (Hendrycks et al., NeurIPS 2021) selected by OpenAI in *Let's Verify Step by Step* (Lightman et al., ICLR 2024), [prm800k](https://github.com/openai/prm800k) |
| Licence | **MIT**: © 2021 Dan Hendrycks (MATH) and © 2023 OpenAI (PRM800K). Full notices in [`LICENSE`](LICENSE) in this folder; keep that file with any copy of the data. The HF card itself states no licence, so the licence follows the upstream works. |
| Personal data | none |

## Files

| File | Content |
|---|---|
| `math500.jsonl` | all 500 tasks: `index`, `unique_id`, `subject`, `level`, `problem`, `solution`, `answer` |
| `index.csv` | one row per task without long text: metadata, reference answer, `answer_kind`, `has_diagram`, lengths. Open it in a spreadsheet. |
| `LICENSE` | MIT notices of the upstream works (required for redistribution) |

Field meanings:

- `unique_id`: stable id (`test/<subject>/<n>.json`), used as the task key everywhere (task order, results).
- `level`: difficulty 1 (easiest) to 5 (hardest), from the original MATH annotation.
- `answer`: reference final answer (LaTeX), compared with the model's final `\\boxed{{}}` answer using `math-verify` (extraction rule: `src/llm_inference/scoring.py`).
- `solution`: human-written reference solution. **Never shown to the model.**
- `index`: position in the original file (0–499). This is *not* our run order (see `data/math500_order.json`).

## Statistics

### By level

{level_tbl}

The levels are **not balanced**: level 1 has only 43 tasks, level 5 has 134. Reference-solution length grows with level and is a rough proxy for how long the model will reason.

### Subject × level

{subj_tbl}

### Answer types

{kind_tbl}

### Other notes

- **{sum(diag.values())} problems contain an Asymptote (`[asy]`) diagram** as source code in the problem text. Text-only models see the code, not a picture. The error analysis reports these problems separately (`notebooks/error_analysis.ipynb`, Section 7).
- Problem length: median {med(plen)} characters, max {plen[-1]}. Prompts are short, so prefill is negligible compared with decode.

## Example (level 3, {ex["subject"]})

**Problem** (`{ex["unique_id"]}`):

> {ex["problem"].replace(chr(10), chr(10) + "> ")}

**Reference answer:** `{ex["answer"]}`
"""


if __name__ == "__main__":
    main()
