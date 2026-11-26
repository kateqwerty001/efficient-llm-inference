# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
import pytest

from llm_inference.scoring import answer_region, is_equivalent, last_boxed, score


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"so \boxed{5}", "5"),
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"first \boxed{1} then \boxed{2}", "2"),
        (r"\boxed{\{1,2\}}", r"\{1,2\}"),
        (r"\boxed{ \left( 3, \frac{\pi}{2} \right) }", r"\left( 3, \frac{\pi}{2} \right)"),
        (r"\fbox{7}", "7"),
        (r"\boxed 9", "9"),
        (r"\boxed{unclosed", None),
        ("no box here", None),
        (r"\boxed{a} and \boxed{b", "a"),
    ],
)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


def test_answer_region_ignores_box_in_thinking():
    content = r"<think>maybe \boxed{1}</think>The answer is \boxed{2}."
    assert last_boxed(answer_region(content)) == "2"


def test_answer_region_missing_think_end():
    assert answer_region(r"<think>still thinking \boxed{3}") is None


def test_answer_region_separate_reasoning():
    assert answer_region(r"\boxed{4}", reasoning="thinking") == r"\boxed{4}"


@pytest.mark.parametrize(
    ("gold", "pred", "ok"),
    [
        (r"\frac{1}{2}", "0.5", True),
        (r"\frac{1}{2}", r"\dfrac{1}{2}", True),
        (r"\left( 3, \frac{\pi}{2} \right)", r"(3, \frac{\pi}{2})", True),
        ("391", "391", True),
        ("391", "392", False),
        (r"[-2, 7]", r"[-2,7]", True),
        ("90^\\circ", "90", True),
    ],
)
def test_is_equivalent(gold, pred, ok):
    assert is_equivalent(gold, pred) is ok


def test_score_statuses():
    assert score("5", r"<think>x</think>\boxed{5}")["status"] == "correct"
    assert score("5", r"<think>x</think>\boxed{6}")["status"] == "incorrect"
    assert score("5", "<think>x</think>five")["status"] == "parse_error"
    assert score("5", "<think>x")["status"] == "truncated"
    assert score("5", r"<think>x</think>\boxed{5}", finish_reason="length")["status"] == "truncated"
