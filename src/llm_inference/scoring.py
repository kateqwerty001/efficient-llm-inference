# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Answer extraction and scoring (docs/EXPERIMENT_PLAN.md §3.6, §3.7).

1. Answer region = text after the last ``</think>``. No ``</think>`` means the model never
   finished thinking: status ``truncated``. ``finish_reason == "length"`` is also ``truncated``.
2. Final answer = the last ``\\boxed{...}`` in the answer region (balanced braces), together with
   the boxes directly before it that form one list with it, e.g. ``\\boxed{-2}, \\boxed{1}``
   gives ``-2, 1``. None: ``parse_error``.
3. Compare with the reference via math-verify: ``correct`` / ``incorrect``.
"""

from __future__ import annotations

import os
import re

THINK_END = "</think>"
BOX_COMMANDS = ("\\boxed", "\\fbox")

# Scorer versions, recorded in summary.json ("scorer_version"):
#   1  only the last \boxed{} counts
#   2  adjacent boxes count as one list answer; math-verify also works on Windows (§13, 2026-11-28)
SCORER_VERSION = 2

# Text that may stand between boxes forming one list answer, e.g. "\boxed{-2}, \boxed{1}" or
# "$\boxed{3}$, $\boxed{5}$, and $\boxed{7}$". Any other text ("first ... then ...") separates
# the boxes, and only the last one counts, as in scorer version 1.
_LIST_SEP = re.compile(
    r"(?:\s|[,;$&]|\\\\|\\[,;:! ]|\\q?quad\b|\\[()\[\]]|\band\b|\bor\b"
    r"|\\text\{\s*(?:and|or|,)?\s*\})*"
)

# math-verify times out with SIGALRM on POSIX. Its Windows fallback runs a local function in a new
# process, which cannot start under "spawn" and raises; every answer then scored as incorrect.
# On Windows we therefore verify without a timeout (only offline rescoring runs there).
_TIMEOUT_S: int | None = 5 if os.name == "posix" else None


def _braced_end(text: str, start: int) -> int | None:
    """Index of the '}' closing the brace group that opens at text[start] == '{', else None."""
    depth = 0
    i = start
    while i < len(text):
        c = text[i]
        if c == "\\":  # skip the escaped character, so \{ and \} do not count
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _boxes(text: str) -> list[tuple[int, int, str]]:
    """Every well-formed \\boxed{...} / \\fbox{...} (and the "\\boxed 5" form) in text.

    Returns (start, end, content) sorted by position; end is the index just after the box.
    """
    out = []
    for cmd in BOX_COMMANDS:
        for i in _find_all(text, cmd):
            if not _is_command(text, i, cmd):
                continue
            j = i + len(cmd)
            while j < len(text) and text[j] == " ":
                j += 1
            if j < len(text) and text[j] == "{":
                end = _braced_end(text, j)
                if end is not None:
                    out.append((i, end + 1, text[j + 1 : end].strip()))
            elif j > i + len(cmd) and j < len(text):  # "\boxed 5" form
                k = j
                while k < len(text) and text[k] not in " $\n":
                    k += 1
                if k > j:
                    out.append((i, k, text[j:k].strip()))
    return sorted(out)


def last_boxed(text: str) -> str | None:
    """Content of the last well-formed \\boxed{...} (or \\fbox{...}) in text, else None."""
    boxes = _boxes(text)
    return boxes[-1][2] if boxes else None


def final_answer(text: str) -> str | None:
    """The last box plus the boxes directly before it that form one list, joined by ", "."""
    boxes = _boxes(text)
    if not boxes:
        return None
    group = [boxes[-1]]
    for box in reversed(boxes[:-1]):
        gap_start, gap_end = box[1], group[0][0]
        if gap_start <= gap_end and _LIST_SEP.fullmatch(text, gap_start, gap_end):
            group.insert(0, box)
        else:  # nested box, or real text in between
            break
    return ", ".join(content for _, _, content in group)


def _find_all(text: str, sub: str) -> list[int]:
    out, i = [], text.find(sub)
    while i != -1:
        out.append(i)
        i = text.find(sub, i + 1)
    return out


def _is_command(text: str, i: int, cmd: str) -> bool:
    """True if text[i:] starts the command itself, not e.g. \\boxedx."""
    end = i + len(cmd)
    return end >= len(text) or not text[end].isalpha()


def answer_region(content: str, reasoning: str | None = None) -> str | None:
    """Text in which the final answer is searched, or None if thinking never ended.

    If the server separated the reasoning (``reasoning`` given and non-empty), the content
    already is the answer region. Otherwise split at the last ``</think>``.
    """
    if reasoning:
        return content.split(THINK_END)[-1]
    if THINK_END not in content:
        return None
    return content.rsplit(THINK_END, 1)[1]


def is_equivalent(gold: str, pred: str, timeout_seconds: int | None = _TIMEOUT_S) -> bool:
    """math-verify equivalence of two LaTeX answers (contents of \\boxed{})."""
    from math_verify import parse, verify  # imported lazily: slow import

    g = parse("\\boxed{" + gold + "}", parsing_timeout=timeout_seconds)
    p = parse("\\boxed{" + pred + "}", parsing_timeout=timeout_seconds)
    if not g or not p:
        return False
    return bool(verify(g, p, timeout_seconds=timeout_seconds))


def score(
    gold: str, content: str, reasoning: str | None = None, finish_reason: str | None = None
) -> dict:
    """Status and extracted answer for one finished request."""
    if finish_reason == "length":
        return {"status": "truncated", "pred": None}
    region = answer_region(content, reasoning)
    if region is None:
        return {"status": "truncated", "pred": None}
    pred = final_answer(region)
    if pred is None:
        return {"status": "parse_error", "pred": None}
    try:
        ok = is_equivalent(gold, pred)
    except Exception:  # math-verify failure on exotic input: count as wrong, keep the answer
        ok = False
    return {"status": "correct" if ok else "incorrect", "pred": pred}
