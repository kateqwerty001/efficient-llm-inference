# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""End-to-end runner test against a tiny fake OpenAI-compatible streaming server (no GPU)."""

import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from llm_inference import config as cfgmod
from llm_inference import runner

ROOT = Path(__file__).resolve().parents[1]
GOLD = {}
with (ROOT / "data/math500/index.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        GOLD[row["unique_id"]] = row["answer"]
PROBLEMS = {}
for line in (ROOT / "data/math500/math500.jsonl").read_text("utf-8").splitlines():
    t = json.loads(line)
    PROBLEMS[t["problem"]] = t["unique_id"]


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    delay = 0.3
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b"vllm:num_requests_running 1\nvllm:kv_cache_usage_perc 0.25\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(req)
        prompt = req["messages"][0]["content"]
        uid = next(u for p, u in PROBLEMS.items() if prompt.startswith(p))
        n = int(uid.split("/")[-1].split(".")[0])
        answer = GOLD[uid] if n % 2 == 0 else "wrong"  # even ids correct, odd ids wrong
        pieces = ["<think>", "hmm", "</think>", f"\\boxed{{{answer}}}"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for i, p in enumerate(pieces):
                time.sleep(self.delay / len(pieces))
                ch = {
                    "id": "x",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": p},
                            "finish_reason": "stop" if i == len(pieces) - 1 else None,
                        }
                    ],
                }
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                self.wfile.flush()
            usage = {
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 50, "completion_tokens": 4, "total_tokens": 54},
            }
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def test_budget_run_end_to_end(tmp_path, monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("WANDB_MODE", "disabled")

    cfg = cfgmod.apply_overrides(
        cfgmod.load(ROOT / "configs/B0_qwen3-8b.yaml"),
        ["experiment=TEST", "run.concurrency=2", "run.budget_s=2", "run.limit_tasks=40"],
    )
    run_dir = runner.run_one(cfg, repeat=1, base_url=url)
    srv.shutdown()

    for name in ("config.yaml", "meta.json", "tasks.jsonl", "timeseries.csv", "summary.json"):
        assert (run_dir / name).exists(), name
    tasks = [json.loads(x) for x in (run_dir / "tasks.jsonl").read_text().splitlines()]
    assert [t["pos"] for t in tasks] == list(range(40))
    st = [t["status"] for t in tasks]
    assert set(st) <= set(runner.STATUSES) and None not in st
    assert "not_started" in st and st[-1] == "not_started"
    finished = [t for t in tasks if t["status"] in ("correct", "incorrect")]
    assert 4 <= len(finished) <= 20
    for t in finished:
        n = int(t["unique_id"].split("/")[-1].split(".")[0])
        assert t["status"] == ("correct" if n % 2 == 0 else "incorrect"), t
        assert t["t_end"] <= 2.0
    # tasks were sent in the fixed order, with the per-task seed
    assert sorted(r["seed"] for r in Fake.seen[:2]) == sorted(t["seed"] for t in tasks[:2])
    index = {
        json.loads(x)["unique_id"]: json.loads(x)["index"]
        for x in (ROOT / "data/math500/math500.jsonl").read_text().splitlines()
    }
    assert all(t["seed"] == 1000 + index[t["unique_id"]] for t in tasks if "seed" in t)
    assert Fake.seen[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert Fake.seen[0]["top_k"] == 20 and Fake.seen[0]["max_tokens"] == 32768
    s = json.loads((run_dir / "summary.json").read_text())
    assert s["S"] == sum(1 for t in tasks if t["status"] == "correct")
    assert s["scorer_version"] == runner.SCORER_VERSION
    assert s["kv_usage"]["max"] == 0.25
    raw = (tmp_path / "outputs" / "TEST" / run_dir.name / "outputs.jsonl").read_text()
    assert "</think>" in raw


def test_failed_run_stops_the_metrics_sampler(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("WANDB_MODE", "disabled")

    async def boom(self, repeat):
        raise RuntimeError("server died")

    monkeypatch.setattr(runner.BudgetRun, "run", boom)
    cfg = cfgmod.apply_overrides(
        cfgmod.load(ROOT / "configs/B0_qwen3-8b.yaml"), ["experiment=TEST", "run.limit_tasks=2"]
    )
    try:
        runner.run_one(cfg, repeat=0, base_url="http://127.0.0.1:9")  # nothing listens there
    except RuntimeError as e:
        assert "server died" in str(e)
    else:
        raise AssertionError("run_one should re-raise the failure")
    alive = [t for t in threading.enumerate() if isinstance(t, runner.Sampler) and t.is_alive()]
    assert alive == []


def test_parse_server_log():
    log = (
        "INFO GPU KV cache size: 204,800 tokens\n"
        "INFO Maximum concurrency for 40,960 tokens per request: 5.00x\n"
        "INFO Model loading took 15.27 GiB and 3.1 seconds\n"
    )
    out = runner.parse_server_log(log)
    assert out == {
        "kv_cache_tokens": 204800,
        "max_concurrency_at_max_len": 5.0,
        "weights_gib": 15.27,
    }


def test_extended_queue_keeps_math500_prefix(tmp_path, monkeypatch):
    extra = [
        {
            "index": 500 + i,
            "unique_id": f"test/algebra/x{i}.json",
            "subject": "Algebra",
            "level": 1,
            "problem": f"extra problem {i}",
            "answer": str(i),
        }
        for i in range(3)
    ]
    (tmp_path / "extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra))
    base = json.loads((ROOT / "data/math500_order.json").read_text())["order"]
    (tmp_path / "order.json").write_text(
        json.dumps({"order": base + [r["unique_id"] for r in extra]})
    )
    b0 = cfgmod.load(ROOT / "configs/B0_qwen3-8b.yaml")
    ext = cfgmod.apply_overrides(
        b0,
        [
            f"run.order_file={tmp_path / 'order.json'}",
            f"run.extra_data_file={tmp_path / 'extra.jsonl'}",
        ],
    )
    t_b0, t_ext = runner.load_tasks(b0), runner.load_tasks(ext)
    assert len(t_ext) == 503 and t_ext[:500] == t_b0
    assert t_ext[501]["gold"] == "1" and t_ext[501]["index"] == 501 and t_ext[501]["pos"] == 501


def test_grid_runs_each_value(monkeypatch):
    seen = []
    monkeypatch.setattr(
        runner, "run_one", lambda c, rep, url: seen.append((c["run"]["concurrency"], rep))
    )
    rc = runner.main(
        [
            str(ROOT / "configs/B0_qwen3-8b.yaml"),
            "--grid",
            "run.concurrency=16,32",
            "--repeats",
            "0,1",
        ]
    )
    assert rc == 0 and seen == [(16, 0), (16, 1), (32, 0), (32, 1)]


def spec_counters(drafts, draft_tokens, accepted_tokens) -> dict:
    return {
        "spec_drafts_total": drafts,
        "spec_draft_tokens_total": draft_tokens,
        "spec_accepted_tokens_total": accepted_tokens,
    }


def test_speculative_summary_from_counter_growth():
    timeseries = [
        spec_counters(100, 500, 200),
        spec_counters(None, None, None),  # a failed /metrics scrape
        spec_counters(300, 1500, 800),
    ]
    summary = runner.speculative_summary(timeseries)
    assert summary["acceptance_rate"] == 600 / 1000
    assert summary["mean_acceptance_length"] == 1 + 600 / 200


def test_speculative_summary_without_drafts_is_none():
    timeseries = [spec_counters(0, 0, 0), spec_counters(0, 0, 0)]
    assert runner.speculative_summary(timeseries) is None


def test_offload_summary():
    timeseries = [
        {"server_rss_gib": 20.0, "pcie_rx_kbs": 2**20, "pcie_tx_kbs": None},
        {"server_rss_gib": 30.0, "pcie_rx_kbs": 3 * 2**20, "pcie_tx_kbs": None},
    ]
    assert runner.offload_summary(timeseries) == {
        "server_rss_gib_max": 30.0,
        "pcie_rx_gib_s_mean": 2.0,
        "pcie_tx_gib_s_mean": None,
    }


def test_technique_tags():
    cfg = cfgmod.load(ROOT / "configs/E4_qwen3-8b_draft.yaml")
    assert runner.technique_tags(cfg["server"]) == ["spec=draft_model-k5"]
    cfg = cfgmod.load(ROOT / "configs/E5_qwen3-8b.yaml")
    assert runner.technique_tags(cfg["server"]) == ["offload=12GB"]
    assert runner.technique_tags(cfgmod.load(ROOT / "configs/B0_qwen3-8b.yaml")["server"]) == []
