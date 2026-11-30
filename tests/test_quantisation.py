# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""E1 (weight) and E2 (KV-cache) quantisation configs keep the E3x protocol."""

from pathlib import Path

import pytest

from llm_inference.config import load, validate
from llm_inference.server import vllm_command

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


# --------------------------------------------------
# E1: Weight quantisation
# --------------------------------------------------


@pytest.mark.parametrize("size", ["8b", "14b"])
@pytest.mark.parametrize("method", ["fp8", "awq"])
def test_weight_quantisation(size, method):

    path = CONFIGS / f"E1_qwen3-{size}_{method}.yaml"
    cfg = load(path)

    validate(cfg)

    cmd = vllm_command(cfg, port=8000)

    assert cfg["experiment"] == "E1"

    assert cfg["model"]["id"].lower().endswith(method)

    assert len(cfg["model"]["revision"]) == 40

    assert cmd[cmd.index("--revision") + 1] == (cfg["model"]["revision"])

    assert cfg["server"]["kv_cache_dtype"] == "auto"

    assert cfg["run"]["order_file"] == ("data/math5000_order.json")

    assert cfg["run"]["budget_s"] == 3600

    assert cfg["server"]["gpu_memory_utilization"] == 0.5

    if method == "fp8":
        assert cfg["server"]["env"]["VLLM_USE_DEEP_GEMM"] == 0

        assert cmd[cmd.index("--linear-backend") + 1] == "cutlass"


# --------------------------------------------------
# E2: KV-cache quantisation
# --------------------------------------------------


@pytest.mark.parametrize("size", ["8b", "14b"])
def test_kv_cache_quantisation(size):

    path = CONFIGS / f"E2_qwen3-{size}_fp8.yaml"
    cfg = load(path)

    baseline = load(CONFIGS / f"E3x_qwen3-{size}.yaml")

    validate(cfg)

    cmd = vllm_command(cfg, port=8000)

    assert cfg["experiment"] == "E2"

    # Model weights must remain unchanged
    assert cfg["model"] == baseline["model"]

    # Generation protocol must remain unchanged
    assert cfg["generation"] == baseline["generation"]

    # Same benchmark and time budget
    assert cfg["run"] == baseline["run"]

    # FP8 KV cache
    assert cfg["server"]["kv_cache_dtype"] == "fp8"

    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"

    # Other server settings must remain unchanged
    expected_server = {
        **baseline["server"],
        "kv_cache_dtype": "fp8",
        "extra_args": [
            "--attention-backend",
            "TRITON_ATTN",
        ],
    }

    assert cfg["server"] == expected_server

    assert cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"
