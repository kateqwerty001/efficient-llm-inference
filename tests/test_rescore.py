# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rescore", ROOT / "scripts" / "rescore.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def _run_without_outputs(results: Path, exp: str, run_id: str, version: int | None) -> None:
    run_dir = results / exp / run_id
    run_dir.mkdir(parents=True)
    summary = {"S": 7} if version is None else {"S": 7, "scorer_version": version}
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_runs_without_outputs_are_skipped(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    _run_without_outputs(tmp_path / "results", "E1", "run_a", rs.SCORER_VERSION)
    _run_without_outputs(tmp_path / "results", "E2", "run_b", rs.SCORER_VERSION)
    assert rs.main(["--results", str(tmp_path / "results")]) == 0
    out = capsys.readouterr().out
    assert "E1   run_a  skipped: no saved outputs" in out
    assert "would change 0 task(s)" in out
    assert "skipped 2 run(s) without saved outputs (E1: 1, E2: 1)" in out


def test_run_without_outputs_on_an_older_scorer_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    _run_without_outputs(tmp_path / "results", "E1", "old_run", None)  # missing = version 1
    assert rs.main(["--results", str(tmp_path / "results")]) == 1
    captured = capsys.readouterr()
    assert "old_run  skipped: no saved outputs, scored with version 1" in captured.out
    assert "old_run" in captured.err
