# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""vLLM server wrapper without vLLM: the command line and the stop/cleanup logic."""

import json
import sys
from pathlib import Path

import pytest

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


def test_no_technique_flags_by_default():
    cmd = vllm_command(_cfg(), port=8123)
    assert "--speculative-config" not in cmd
    assert "--cpu-offload-gb" not in cmd


def test_speculative_config_is_passed_as_json():
    cfg = cfgmod.load(ROOT / "configs/E4_qwen3-8b_draft.yaml")
    cfg = cfgmod.apply_overrides(cfg, ["server.speculative.num_speculative_tokens=3"])
    cmd = vllm_command(cfg, port=8123)
    speculative = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert speculative["model"] == "Qwen/Qwen3-0.6B"
    assert speculative["num_speculative_tokens"] == 3


def test_cpu_offload_flag():
    cmd = vllm_command(cfgmod.load(ROOT / "configs/E5_qwen3-14b.yaml"), port=8123)
    assert cmd[cmd.index("--cpu-offload-gb") + 1] == "22"


def test_null_turns_a_technique_off():
    cfg = cfgmod.load(ROOT / "configs/E4_qwen3-8b_draft.yaml")
    cmd = vllm_command(cfgmod.apply_overrides(cfg, ["server.speculative=null"]), port=8123)
    assert "--speculative-config" not in cmd


TECHNIQUE_KEYS = ("speculative", "cpu_offload_gb")
# config -> the config of the same model without the technique
TECHNIQUE_CONFIGS = {
    "E4_qwen3-8b_draft.yaml": "E3x_qwen3-8b.yaml",
    "E4_qwen3-8b_eagle3.yaml": "E3x_qwen3-8b.yaml",
    "E4_qwen3.5-9b_mtp.yaml": "B0_qwen3.5-9b.yaml",
    "E4_qwen3.5-9b_draft.yaml": "E3x_qwen3.5-9b.yaml",
    "E5_qwen3-8b.yaml": "E3x_qwen3-8b.yaml",
    "E5_qwen3-14b.yaml": "E3x_qwen3-14b.yaml",
}


@pytest.mark.parametrize(("technique_file", "reference_file"), TECHNIQUE_CONFIGS.items())
def test_technique_config_keeps_the_fixed_protocol(technique_file, reference_file):
    technique = cfgmod.load(ROOT / "configs" / technique_file)
    reference = cfgmod.load(ROOT / "configs" / reference_file)
    cfgmod.validate(technique)

    assert technique["experiment"] == technique_file[:2]
    assert technique["model"] == reference["model"]
    assert technique["generation"] == reference["generation"]

    # only the technique itself (and, for Qwen3.5, the start-up timeout) may differ
    server_without_technique = {
        key: value
        for key, value in technique["server"].items()
        if key not in (*TECHNIQUE_KEYS, "health_timeout_s")
    }
    reference_server = {k: v for k, v in reference["server"].items() if k != "health_timeout_s"}
    assert server_without_technique == reference_server
    assert any(technique["server"].get(key) for key in TECHNIQUE_KEYS)

    run = technique["run"]
    assert run["order_file"] == "data/math5000_order.json"
    assert run["budget_s"] == 3600
    assert run["concurrency"] == 1  # N is set per job with --set / --grid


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
