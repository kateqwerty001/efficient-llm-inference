# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""E6 joint configurations: each file changes only the factors named in its file name.

Name pattern: E6_qwen3-<size>_<weights>_<kv>[_draft].yaml with weights in {bf16, fp8, awq} and
kv in {bf16kv, fp8kv}. Everything else must equal the E3x reference of the same model, so the
E6 cells compare with B0/E3x, E1, E2 and E4.
"""

from pathlib import Path

import pytest

from llm_inference import config as cfgmod
from llm_inference.server import vllm_command

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FILES = sorted(CONFIGS.glob("E6_*.yaml"))


def test_e6_grid_is_complete():
    names = {f.stem for f in FILES}
    for size in ("8b", "14b"):
        for w in ("bf16", "fp8", "awq"):
            for kv in ("bf16kv", "fp8kv"):
                for draft in ("", "_draft"):
                    stem = f"E6_qwen3-{size}_{w}_{kv}{draft}"
                    # cells measured in earlier experiments, with 3 repeats each
                    earlier = (w == "bf16" or kv == "bf16kv") and not draft
                    if earlier or (size == "8b" and stem.endswith("bf16_bf16kv_draft")):
                        assert stem not in names  # E3x, E1, E2; 8B draft is E4
                    else:
                        assert stem in names


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_e6_config_changes_only_its_factors(path):
    _, model, w, kv, *draft = path.stem.split("_")
    size = model.split("-")[1]
    cfg = cfgmod.load(path)
    ref = cfgmod.load(CONFIGS / f"E3x_qwen3-{size}.yaml")
    cfgmod.validate(cfg)

    assert cfg["experiment"] == "E6"
    assert cfg["generation"] == ref["generation"]
    assert cfg["run"] == ref["run"]

    if w == "bf16":
        assert cfg["model"] == ref["model"]
    else:
        assert cfg["model"]["id"] == f"Qwen/Qwen3-{size.upper()}-{w.upper()}"
        assert len(cfg["model"]["revision"]) == 40
        assert cfg["model"]["served_name"] == f"qwen3-{size}-{w}"

    s = dict(cfg["server"])
    expected_extra = []
    expected_env = dict(ref["server"]["env"])
    if w == "fp8":
        expected_extra += ["--linear-backend", "cutlass"]
        expected_env["VLLM_USE_DEEP_GEMM"] = 0
    if kv == "fp8kv":
        expected_extra += ["--attention-backend", "TRITON_ATTN"]
    assert s.pop("kv_cache_dtype") == ("fp8" if kv == "fp8kv" else "auto")
    assert s.pop("extra_args") == expected_extra
    assert s.pop("env") == expected_env
    spec = s.pop("speculative", None)
    if draft:
        assert spec == {
            "method": "draft_model",
            "model": "Qwen/Qwen3-0.6B",
            "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
            "num_speculative_tokens": 3,
        }
    else:
        assert spec is None
    changed = ("kv_cache_dtype", "extra_args", "env")
    assert s == {k: v for k, v in ref["server"].items() if k not in changed}

    cmd = vllm_command(cfg, port=8000)
    assert ("--speculative-config" in cmd) == bool(draft)
    if expected_extra:
        assert cmd[-len(expected_extra) :] == expected_extra
