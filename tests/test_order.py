# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_order", ROOT / "scripts" / "make_order.py")
mo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mo)


def test_committed_order_matches_algorithm():
    tasks = mo.load_tasks()
    committed = json.loads(mo.OUT.read_text(encoding="utf-8"))["order"]
    assert committed == mo.make_order(tasks)
    assert len(set(committed)) == 500


def test_prefixes_are_stratified():
    tasks = mo.load_tasks()
    by_id = {t["unique_id"]: t for t in tasks}
    order = mo.make_order(tasks)
    strata = Counter((t["level"], t["subject"]) for t in tasks)
    for k in (25, 50, 100, 200):
        got = Counter((by_id[u]["level"], by_id[u]["subject"]) for u in order[:k])
        for s, n in strata.items():
            assert abs(got[s] - k * n / 500) <= 1.0 + 1e-9, (k, s)


def test_math5000_order_starts_with_math500_order():
    o500 = json.loads(mo.OUT.read_text(encoding="utf-8"))["order"]
    o5k = json.loads((ROOT / "data" / "math5000_order.json").read_text(encoding="utf-8"))["order"]
    assert o5k[:500] == o500 and len(o5k) == len(set(o5k)) == 5000
