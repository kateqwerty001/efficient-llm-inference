# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""E1 (weight) and E2 (KV-cache) quantisation configs keep the E3x protocol.

Each config may differ from the E3x config of the same model only in the quantisation: E1 in the
checkpoint (plus the DeepGEMM switch that FP8 weights need), E2 in the KV-cache dtype. Prompt,
sampling, task queue, time budget and memory budget stay the same.
"""

from pathlib import Path

import pytest

from llm_inference.config import load, validate
from llm_inference.server import vllm_command

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _with_reference(name: str, size: str) -> tuple[dict, dict]:
    """The quantisation config and the E3x config of the same model."""
    cfg = load(CONFIGS / f"{name}.yaml")
    validate(cfg)
    reference = load(CONFIGS / f"E3x_qwen3-{size}.yaml")
    # the E3x protocol: 5,000-task queue, 1-hour budget, 48 GB (0.50 of the 96 GB GPU)
    assert reference["run"]["order_file"] == "data/math5000_order.json"
    assert reference["run"]["budget_s"] == 3600
    assert reference["server"]["gpu_memory_utilization"] == 0.5
    return cfg, reference


@pytest.mark.parametrize("size", ["8b", "14b"])
@pytest.mark.parametrize("method", ["fp8", "awq"])
def test_weight_quantisation_changes_only_the_checkpoint(size, method):
    cfg, reference = _with_reference(f"E1_qwen3-{size}_{method}", size)

    assert cfg["experiment"] == "E1"
    # the official quantised checkpoint of the same model, pinned to a commit
    assert cfg["model"]["id"] == f"{reference['model']['id']}-{method.upper()}"
    assert cfg["model"]["served_name"] == f"{reference['model']['served_name']}-{method}"
    assert len(cfg["model"]["revision"]) == 40
    assert cfg["generation"] == reference["generation"]
    assert cfg["run"] == reference["run"]
    # BF16 KV cache as in E3x; FP8 weights use CUTLASS
    deep_gemm = {"VLLM_USE_DEEP_GEMM": 0} if method == "fp8" else {}
    env = {**reference["server"]["env"], **deep_gemm}
    extra_args = ["--linear-backend", "cutlass"] if method == "fp8" else []

    assert cfg["server"] == {
        **reference["server"],
        "env": env,
        "extra_args": extra_args,
    }
    assert cfg["server"]["kv_cache_dtype"] == "auto"

    # so the vLLM command line differs only in the checkpoint (id, revisions, served name)
    swap = {reference["model"][k]: cfg["model"][k] for k in ("id", "revision", "served_name")}
    expected = [swap.get(arg, arg) for arg in vllm_command(reference, port=8000)]
    assert vllm_command(cfg, port=8000) == expected + extra_args


@pytest.mark.parametrize("size", ["8b", "14b"])
def test_kv_cache_quantisation_changes_only_the_kv_cache_dtype(size):
    cfg, reference = _with_reference(f"E2_qwen3-{size}_fp8", size)

    assert cfg["experiment"] == "E2"
    assert cfg["model"] == reference["model"]  # BF16 weights
    assert cfg["generation"] == reference["generation"]
    assert cfg["run"] == reference["run"]
    assert cfg["server"] == {
        **reference["server"],
        "kv_cache_dtype": "fp8",
        "extra_args": ["--attention-backend", "TRITON_ATTN"],
    }

    reference_cmd = vllm_command(reference, port=8000)
    i = reference_cmd.index("--kv-cache-dtype") + 1
    expected = [*reference_cmd[:i], "fp8", *reference_cmd[i + 1 :]]
    assert vllm_command(cfg, port=8000) == expected + [
        "--attention-backend", "TRITON_ATTN"
    ]
