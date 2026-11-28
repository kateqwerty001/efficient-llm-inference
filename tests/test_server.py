# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""vLLM server wrapper without vLLM: the command line and the stop/cleanup logic."""

import sys
from pathlib import Path

from llm_inference import config as cfgmod
from llm_inference.server import VllmServer, vllm_command

ROOT = Path(__file__).resolve().parents[1]


def _cfg(*overrides: str) -> dict:
    return cfgmod.apply_overrides(cfgmod.load(ROOT / "configs/B0_qwen3-8b.yaml"), list(overrides))


def test_vllm_command_uses_pinned_revision_and_protocol_flags():
    cmd = vllm_command(_cfg("server.extra_args=['--enforce-eager']"), port=8123)
    rev = "b968826d9c46dd6066d109eabc6255188de91218"
    assert cmd[1:3] == ["serve", "Qwen/Qwen3-8B"]
    assert cmd[cmd.index("--revision") + 1] == rev
    assert cmd[cmd.index("--tokenizer-revision") + 1] == rev
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.5"
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "auto"
    assert cmd[cmd.index("--port") + 1] == "8123"
    assert cmd[-1] == "--enforce-eager"


def test_stop_closes_log_when_server_already_exited(tmp_path):
    srv = VllmServer(_cfg(), tmp_path / "server.log", port=1)
    srv.cmd = [sys.executable, "-c", "print('server gone')"]  # exits at once, like a crash
    srv.start()
    srv.proc.wait(timeout=60)
    srv.stop()
    assert srv._log.closed
    assert "server gone" in (tmp_path / "server.log").read_text(encoding="utf-8")


def test_stop_before_start_is_harmless(tmp_path):
    VllmServer(_cfg(), tmp_path / "server.log", port=1).stop()
