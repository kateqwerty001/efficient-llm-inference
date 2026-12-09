# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "runtime_table.py"
spec = importlib.util.spec_from_file_location("runtime_table", SCRIPT)
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def _cfg(model_id: str, **server) -> dict:
    return {"model": {"id": model_id}, "server": {"kv_cache_dtype": "auto", **server}}


def test_technique_labels():
    assert rt.technique(_cfg("Qwen/Qwen3-8B")) == ""
    assert rt.technique(_cfg("Qwen/Qwen3-8B-FP8")) == "FP8 weights"
    assert rt.technique(_cfg("Qwen/Qwen3-14B-AWQ")) == "AWQ weights"
    assert rt.technique(_cfg("Qwen/Qwen3-8B", kv_cache_dtype="fp8")) == "FP8 KV cache"
    draft = {"method": "draft_model", "model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5}
    assert rt.technique(_cfg("Qwen/Qwen3-8B", speculative=draft)) == "draft Qwen3-0.6B, k = 5"
    mtp = {"method": "qwen3_next_mtp", "num_speculative_tokens": 3}
    assert rt.technique(_cfg("Qwen/Qwen3.5-9B", speculative=mtp)) == "MTP, k = 3"
    assert rt.technique(_cfg("Qwen/Qwen3-14B", cpu_offload_gb=22)) == "CPU offload 22 GB"


def test_model_without_b0_runs_gets_a_dash():
    rows = [{"experiment": "E1", "model": "qwen3-8b-fp8", "N": 32, "throughput_tok_s": 900.0}]
    assert rt.b0_mean("throughput_tok_s", "{:.1f}")(rows) == "–"
    assert rt.n1_mean("throughput_tok_s", "{:.1f}")(rows) == "–"
    assert rt.span([None], "{:.1f}") == "–"


def test_peak_is_the_highest_mean_over_the_repeats_at_one_n():
    rows = [
        {"N": 32, "throughput_tok_s": 1150.0},
        {"N": 32, "throughput_tok_s": 1160.0},
        {"N": 256, "throughput_tok_s": 1180.0},
        {"N": 256, "throughput_tok_s": 1000.0},
    ]
    assert rt.peak(rows) == "1,155 (N = 32)"
