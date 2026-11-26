# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Answer extraction and scoring (docs/EXPERIMENT_PLAN.md §3.6, §3.7).

1. Answer region = text after the last ``</think>``. No ``</think>`` means the model never
   finished thinking: status ``truncated``. ``finish_reason == "length"`` is also ``truncated``.
2. Take the last ``\\boxed{...}`` in the answer region (balanced braces). None: ``parse_error``.
3. Compare with the reference via math-verify: ``correct`` / ``incorrect``.
"""

from __future__ import annotations

THINK_END = "</think>"
BOX_COMMANDS = ("\\boxed", "\\fbox")


def _read_braced(text: str, start: int) -> str | None:
    """Return the content of the brace group opening at text[start] == '{' (balanced)."""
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
                return text[start + 1 : i]
        i += 1
    return None


def last_boxed(text: str) -> str | None:
    """Content of the last well-formed \\boxed{...} (or \\fbox{...}) in text, else None."""
    positions = sorted(
        (i, cmd) for cmd in BOX_COMMANDS for i in _find_all(text, cmd) if _is_command(text, i, cmd)
    )
    for i, cmd in reversed(positions):
        j = i + len(cmd)
        while j < len(text) and text[j] == " ":
            j += 1
        if j < len(text) and text[j] == "{":
            content = _read_braced(text, j)
            if content is not None:
                return content.strip()
        elif j > i + len(cmd) and j < len(text):  # "\boxed 5" form
            k = j
            while k < len(text) and text[k] not in " $\n":
                k += 1
            if k > j:
                return text[j:k].strip()
    return None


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


def is_equivalent(gold: str, pred: str, timeout_seconds: int = 5) -> bool:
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
    pred = last_boxed(region)
    if pred is None:
        return {"status": "parse_error", "pred": None}
    try:
        ok = is_equivalent(gold, pred)
    except Exception:  # math-verify failure on exotic input: count as wrong, keep the answer
        ok = False
    return {"status": "correct" if ok else "incorrect", "pred": pred}
