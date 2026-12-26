# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""E7 memory sensitivity: each config is a 48 GB configuration at another memory budget.

Only the experiment name and the memory budget may differ from the 48 GB config of the same
technique, and for CPU offloading also the amount kept in host RAM.
"""

from pathlib import Path

import pytest

from llm_inference import config as cfgmod
from llm_inference.server import vllm_command

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# E7 config -> (48 GB config of the same technique, server settings that E7 changes)
E7_CONFIGS = {
    "E7_qwen3-14b_24gb_awq": ("E1_qwen3-14b_awq", {"gpu_memory_utilization": 0.25}),
    "E7_qwen3-14b_24gb_offload": (
        "E5_qwen3-14b",
        {"gpu_memory_utilization": 0.25, "cpu_offload_gb": 14},
    ),
    "E7_qwen3-8b_86gb_awq_fp8kv": ("E6_qwen3-8b_awq_fp8kv", {"gpu_memory_utilization": 0.9}),
    "E7_qwen3-8b_86gb_fp8_fp8kv": ("E6_qwen3-8b_fp8_fp8kv", {"gpu_memory_utilization": 0.9}),
    "E7_qwen3-14b_86gb_awq_fp8kv": ("E6_qwen3-14b_awq_fp8kv", {"gpu_memory_utilization": 0.9}),
}


def test_every_e7_config_is_checked():
    assert {path.stem for path in CONFIGS.glob("E7_*.yaml")} == set(E7_CONFIGS)


@pytest.mark.parametrize("name", E7_CONFIGS)
def test_e7_config_changes_only_the_memory_budget(name):
    reference_name, changes = E7_CONFIGS[name]
    cfg = cfgmod.load(CONFIGS / f"{name}.yaml")
    reference = cfgmod.load(CONFIGS / f"{reference_name}.yaml")
    cfgmod.validate(cfg)

    assert reference["server"]["gpu_memory_utilization"] == 0.5
    expected = {
        **reference,
        "experiment": "E7",
        "server": {**reference["server"], **changes},
    }
    assert cfg == expected

    cmd = vllm_command(cfg, port=8000)
    budget = str(changes["gpu_memory_utilization"])
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == budget
