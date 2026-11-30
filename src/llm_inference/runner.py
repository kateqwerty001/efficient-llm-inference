# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Fixed-budget benchmark runner (docs/EXPERIMENT_PLAN.md §3.5, §10).

For each repeat: start vLLM, wait until healthy, then t = 0. Tasks are sent in the fixed order
with exactly N requests in flight. At t = budget all in-flight requests are aborted (``timeout``)
and the rest are ``not_started``. Answers are scored live in a separate process.

Usage (on a GPU node, after ``source cluster/env.sh``):
  uv run python -m llm_inference.runner configs/B0_qwen3-8b.yaml --repeats 0,1,2
  uv run python -m llm_inference.runner configs/B0_qwen3-8b.yaml --repeats 0 \\
      --set experiment=E3 --set run.concurrency=16
  # several N values in one job (one fresh server per run):
  uv run python -m llm_inference.runner configs/E3x_qwen3-8b.yaml --grid run.concurrency=16,32
  # against an already running server (no launch):  --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import datetime as dt
import importlib.metadata as md
import json
import multiprocessing as mp
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

from . import config as cfgmod
from .metrics import Nvml, Sampler
from .scoring import SCORER_VERSION, score
from .server import VllmServer, tail

REPO = Path(__file__).resolve().parents[2]
STATUSES = ("correct", "incorrect", "parse_error", "truncated", "error", "timeout", "not_started")
CHECKPOINTS = (900, 1800, 3600)


# ----------------------------------------------------------------------------- data


def load_tasks(cfg: dict) -> list[dict]:
    run = cfg["run"]
    data = [json.loads(x) for x in (REPO / run["data_file"]).read_text("utf-8").splitlines() if x]
    gold = {}
    import csv

    with (REPO / run["answers_file"]).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold[row["unique_id"]] = row["answer"]
    by_id = {t["unique_id"]: t for t in data}
    # Optional extra tasks (the 4,500 MATH test problems outside MATH-500, for the 5,000-task
    # queue). Each line carries its own answer; see scripts/fetch_math_extra.py.
    if run.get("extra_data_file"):
        path = REPO / run["extra_data_file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `python scripts/fetch_math_extra.py`")
        for x in path.read_text("utf-8").splitlines():
            if x.strip():
                t = json.loads(x)
                if t["unique_id"] in by_id:
                    raise ValueError(f"duplicate task {t['unique_id']} in extra_data_file")
                by_id[t["unique_id"]] = t
                gold[t["unique_id"]] = t["answer"]
    order = json.loads((REPO / run["order_file"]).read_text("utf-8"))["order"]
    tasks = []
    for pos, uid in enumerate(order):
        t = by_id[uid]
        tasks.append(
            {
                "pos": pos,
                "index": t["index"],
                "unique_id": uid,
                "level": t["level"],
                "subject": t["subject"],
                "problem": t["problem"],
                "gold": gold[uid],
            }
        )
    if run.get("limit_tasks"):
        tasks = tasks[: int(run["limit_tasks"])]
    return tasks


def make_prompt(cfg: dict, problem: str) -> str:
    return cfg["generation"]["prompt_template"].replace("{problem}", problem)


# ----------------------------------------------------------------------------- meta


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except Exception:
        return None


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def collect_meta(run_id: str) -> dict:
    return {
        "run_id": run_id,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "versions": {
            p: _version(p)
            for p in ("vllm", "torch", "transformers", "openai", "math-verify", "llm-inference")
        },
        "python": platform.python_version(),
        "node": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": Nvml().info(),
        "start_time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def parse_server_log(text: str) -> dict:
    """KV capacity and weight memory from the vLLM start-up log (format varies by version)."""
    out: dict = {}
    pats = {
        "kv_cache_tokens": r"GPU KV cache size:\s*([\d,]+)\s*tokens",
        "max_concurrency_at_max_len": (
            r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x"
        ),
        "weights_gib": r"[Mm]odel (?:weights|loading) took\s*([\d.]+)\s*Gi?B",
        "kv_cache_gib": r"[Aa]vailable KV cache memory:\s*([\d.]+)\s*Gi?B",
    }
    for key, pat in pats.items():
        m = re.findall(pat, text)
        if m:
            v = m[-1].replace(",", "")
            out[key] = float(v) if "." in v else int(v)
    return out


# ----------------------------------------------------------------------------- W&B


def technique_tags(server_cfg: dict) -> list[str]:
    """W&B tags for the optional techniques, e.g. ``spec=draft_model-k5`` or ``offload=12GB``."""
    tags = []
    speculative = server_cfg.get("speculative")
    if speculative:
        method = speculative.get("method", "auto")
        tags.append(f"spec={method}-k{speculative.get('num_speculative_tokens')}")
    cpu_offload_gb = server_cfg.get("cpu_offload_gb")
    if cpu_offload_gb:
        tags.append(f"offload={cpu_offload_gb}GB")
    return tags


class Wandb:
    """Optional live mirror. Every call is wrapped: W&B can never stop or slow a run."""

    def __init__(self, cfg: dict, meta: dict, run_id: str, group: str):
        self.run = None
        if os.environ.get("WANDB_MODE", "").lower() == "disabled":
            return
        try:
            import wandb

            r = cfg["run"]
            self.run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", "efficient-llm-inference"),
                entity=os.environ.get("WANDB_ENTITY") or None,
                dir=os.environ.get("WANDB_DIR") or None,
                name=run_id,
                group=group,
                job_type=cfg["experiment"],
                tags=[
                    cfg["model"]["served_name"],
                    f"N={r['concurrency']}",
                    f"kv={cfg['server']['kv_cache_dtype']}",
                    f"mem={cfg['server']['gpu_memory_utilization']}",
                    *technique_tags(cfg["server"]),
                ],
                config={"config": cfg, "meta": meta},
                reinit="finish_previous",
            )
            self.run.define_metric("t")
            self.run.define_metric("*", step_metric="t")
        except Exception as e:
            print(f"[wandb] disabled: {e}", file=sys.stderr)
            self.run = None

    def log(self, data: dict) -> None:
        if self.run is not None:
            try:
                self.run.log(data)
            except Exception:
                pass

    def finish(self, summary: dict, run_dir: Path) -> None:
        if self.run is None:
            return
        try:
            import wandb

            self.run.summary.update(_flat(summary))
            rows = [json.loads(x) for x in (run_dir / "tasks.jsonl").read_text().splitlines()]
            cols = [k for k in rows[0]] if rows else []
            self.run.log(
                {"tasks": wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in rows])}
            )
            self.run.save(str(run_dir / "server.log"), base_path=str(run_dir), policy="now")
            self.run.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", file=sys.stderr)


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}/")
        else:
            out[f"{prefix}{k}"] = v
    return out


# ----------------------------------------------------------------------------- run


class BudgetRun:
    def __init__(
        self,
        cfg: dict,
        tasks: list[dict],
        base_url: str,
        raw_path: Path,
        wb: Wandb,
        sampler: Sampler | None = None,
    ):
        self.cfg, self.tasks, self.wb, self.sampler = cfg, tasks, wb, sampler
        self.base_url = base_url
        self.raw_path = raw_path
        self.records: dict[int, dict] = {}
        self.t0 = 0.0
        self.pool = cf.ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"))
        self.score_futs: list[asyncio.Future] = []
        self.out_tokens = 0  # streamed chunks (≈ tokens), for the live throughput

    def now(self) -> float:
        return time.monotonic() - self.t0

    async def one(self, client, task: dict, repeat: int) -> None:
        g = self.cfg["generation"]
        rec = {
            "pos": task["pos"],
            "unique_id": task["unique_id"],
            "level": task["level"],
            "subject": task["subject"],
            "seed": 1000 * repeat + task["index"],
            "t_start": round(self.now(), 3),
            "t_first": None,
            "t_end": None,
            "finish_reason": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "stream_chunks": 0,
            "status": None,
            "pred": None,
            "gold": task["gold"],
            "error": None,
        }
        self.records[task["pos"]] = rec
        content, reasoning = [], []
        try:
            stream = await client.chat.completions.create(
                model=self.cfg["model"]["served_name"],
                messages=[{"role": "user", "content": make_prompt(self.cfg, task["problem"])}],
                max_tokens=g["max_tokens"],
                temperature=g["temperature"],
                top_p=g["top_p"],
                presence_penalty=g["presence_penalty"],
                seed=rec["seed"],
                stream=True,
                stream_options={"include_usage": True},
                extra_body={
                    "top_k": g["top_k"],
                    "min_p": g["min_p"],
                    "repetition_penalty": g["repetition_penalty"],
                    "chat_template_kwargs": {"enable_thinking": g["enable_thinking"]},
                },
            )
            async for chunk in stream:
                if chunk.usage is not None:
                    rec["prompt_tokens"] = chunk.usage.prompt_tokens
                    rec["completion_tokens"] = chunk.usage.completion_tokens
                if not chunk.choices:
                    continue
                ch = chunk.choices[0]
                d = ch.delta
                piece = d.content or ""
                rpiece = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
                if piece or rpiece:
                    if rec["t_first"] is None:
                        rec["t_first"] = round(self.now(), 3)
                    rec["stream_chunks"] += 1
                    self.out_tokens += 1
                    if piece:
                        content.append(piece)
                    if rpiece:
                        reasoning.append(rpiece)
                if ch.finish_reason:
                    rec["finish_reason"] = ch.finish_reason
            rec["t_end"] = round(self.now(), 3)
            text, rtext = "".join(content), "".join(reasoning)
            self._save_raw(rec, text, rtext)
            budget = self.cfg["run"]["budget_s"]
            if budget is not None and rec["t_end"] > budget:  # finished just after T: not counted
                rec["status"] = "timeout"
                return
            fut = asyncio.get_running_loop().run_in_executor(
                self.pool, score, task["gold"], text, rtext or None, rec["finish_reason"]
            )
            fut.add_done_callback(lambda f, rec=rec: self._scored(rec, f))
            self.score_futs.append(fut)
        except asyncio.CancelledError:
            rec["status"] = "timeout"
            rec["completion_tokens"] = rec["stream_chunks"]  # partial, approximate
            self._save_raw(rec, "".join(content), "".join(reasoning))
            raise
        except Exception as e:  # server error, OOM, connection loss
            rec["t_end"] = round(self.now(), 3)
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
            self._save_raw(rec, "".join(content), "".join(reasoning))

    def _scored(self, rec: dict, fut) -> None:
        try:
            res = fut.result()
            rec["status"], rec["pred"] = res["status"], res["pred"]
        except Exception as e:
            rec["status"], rec["error"] = "error", f"scoring: {e}"[:500]

    def _save_raw(self, rec: dict, text: str, rtext: str) -> None:
        try:
            with self.raw_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "pos": rec["pos"],
                            "unique_id": rec["unique_id"],
                            "seed": rec["seed"],
                            "finish_reason": rec["finish_reason"],
                            "reasoning": rtext or None,
                            "content": text,
                        }
                    )
                    + "\n"
                )
        except Exception as e:
            print(f"[raw] write failed: {e}", file=sys.stderr)

    def live_stats(self) -> dict:
        recs = list(self.records.values())
        counts = {s: sum(1 for x in recs if x["status"] == s) for s in STATUSES}
        finished = sum(
            counts[s] for s in ("correct", "incorrect", "parse_error", "truncated", "error")
        )
        return {
            "score/correct": counts["correct"],
            "score/finished": finished,
            "score/accuracy": counts["correct"] / finished if finished else None,
            "score/in_flight": sum(1 for x in recs if x["t_end"] is None and x["status"] is None),
        } | {f"status/{k}": v for k, v in counts.items() if k not in ("not_started",)}

    async def run(self, repeat: int) -> float:
        import httpx
        import openai

        r = self.cfg["run"]
        n = int(r["concurrency"])
        budget = r["budget_s"]
        http = openai.DefaultAsyncHttpxClient(
            limits=httpx.Limits(max_connections=n + 16, max_keepalive_connections=n + 16)
        )
        # No request timeout (the budget is the only limit) and no retries (a retry would
        # silently resend a task).
        client = openai.AsyncOpenAI(
            base_url=self.base_url + "/v1",
            api_key="EMPTY",
            http_client=http,
            max_retries=0,
            timeout=None,
        )
        queue = iter(self.tasks)

        async def worker() -> None:
            for task in queue:  # shared iterator: tasks leave in the fixed order
                await self.one(client, task, repeat)

        async def live() -> None:
            while True:
                await asyncio.sleep(5)
                self.wb.log({"t": round(self.now(), 1)} | self.live_stats())

        self.t0 = time.monotonic()  # budget t = 0: the first requests are sent right now
        if self.sampler is not None:
            self.sampler.t0 = self.t0
        workers = [asyncio.create_task(worker()) for _ in range(n)]
        live_task = asyncio.create_task(live())
        try:
            await asyncio.wait_for(asyncio.gather(*workers), timeout=budget)
        except TimeoutError:
            pass
        elapsed = self.now()
        live_task.cancel()
        if self.score_futs:
            await asyncio.gather(*self.score_futs, return_exceptions=True)
        await client.close()
        for t in self.tasks:
            if t["pos"] not in self.records:
                self.records[t["pos"]] = {
                    "pos": t["pos"],
                    "unique_id": t["unique_id"],
                    "level": t["level"],
                    "subject": t["subject"],
                    "status": "not_started",
                    "gold": t["gold"],
                }
        self.pool.shutdown(wait=True)
        return elapsed


# ----------------------------------------------------------------------------- summary


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def summarize(cfg: dict, records: list[dict], elapsed: float, timeseries: Path, log: dict) -> dict:
    budget = cfg["run"]["budget_s"]
    counts = {s: sum(1 for r in records if r.get("status") == s) for s in STATUSES}
    done = [r for r in records if r.get("status") not in ("timeout", "not_started", None)]
    correct = [r for r in records if r.get("status") == "correct"]
    lat = [r["t_end"] - r["t_start"] for r in done if r.get("t_end") is not None]
    ttft = [r["t_first"] - r["t_start"] for r in done if r.get("t_first") is not None]
    tpot = [
        (r["t_end"] - r["t_first"]) / (r["completion_tokens"] - 1)
        for r in done
        if r.get("t_first") is not None and (r.get("completion_tokens") or 0) > 1
    ]
    out_len = [r["completion_tokens"] for r in done if r.get("completion_tokens")]
    all_tokens = sum(r.get("completion_tokens") or 0 for r in records)
    cps = sorted(
        {c for c in CHECKPOINTS if budget is None or c <= budget}
        | ({int(budget)} if budget else set())
    )
    s_at = {f"S({c})": sum(1 for r in correct if r["t_end"] <= c) for c in cps}

    ts = _read_ts(timeseries)
    kv = [x["kv_usage"] for x in ts if x.get("kv_usage") is not None]
    pre = [x["preemptions_total"] for x in ts if x.get("preemptions_total") is not None]
    power = [(x["t"], x["gpu_power_w"]) for x in ts if x.get("gpu_power_w") is not None]
    energy_j = sum((b[0] - a[0]) * a[1] for a, b in zip(power, power[1:], strict=False))
    by = {}
    for field in ("level", "subject"):
        by[field] = {}
        for v in sorted({r[field] for r in records}, key=str):
            rs = [r for r in records if r[field] == v]
            by[field][str(v)] = {s: sum(1 for r in rs if r.get("status") == s) for s in STATUSES}

    return {
        "S": len(correct) if budget is None else s_at[f"S({int(budget)})"],
        **s_at,
        "elapsed_s": round(elapsed, 1),
        "tasks_finished": len(done),
        "accuracy_finished": len(correct) / len(done) if done else None,
        "tasks_per_hour": len(done) / (elapsed / 3600) if elapsed else None,
        "status_counts": counts,
        "output_tokens_total": all_tokens,
        "throughput_tok_s": all_tokens / elapsed if elapsed else None,
        "latency_s": {"median": _pct(lat, 0.5), "p95": _pct(lat, 0.95)},
        "ttft_s": {"median": _pct(ttft, 0.5), "p95": _pct(ttft, 0.95)},
        "tpot_s": {"median": _pct(tpot, 0.5)},
        "output_len": {
            "mean": statistics.fmean(out_len) if out_len else None,
            "median": _pct(out_len, 0.5),
            "p95": _pct(out_len, 0.95),
        },
        "kv_usage": {"mean": statistics.fmean(kv) if kv else None, "max": max(kv, default=None)},
        "preemptions": (pre[-1] - pre[0]) if len(pre) > 1 else None,
        "gpu_mem_used_mib_max": max(
            (x["gpu_mem_used_mib"] for x in ts if x.get("gpu_mem_used_mib") is not None),
            default=None,
        ),
        "energy_wh": energy_j / 3600 if power else None,
        "energy_wh_per_correct": energy_j / 3600 / len(correct) if power and correct else None,
        "speculative": speculative_summary(ts) if cfg["server"].get("speculative") else None,
        "offload": offload_summary(ts) if cfg["server"].get("cpu_offload_gb") else None,
        "server_log": log,
        "by": by,
    }


def counter_increase(timeseries: list[dict], column: str) -> float | None:
    """How much a cumulative vLLM counter grew between the first and the last timed sample."""
    values = [row[column] for row in timeseries if row.get(column) is not None]
    return values[-1] - values[0] if len(values) > 1 else None


def speculative_summary(timeseries: list[dict]) -> dict | None:
    """How many drafted tokens the target model accepted (E4, EXPERIMENT_PLAN §6.4)."""
    drafts = counter_increase(timeseries, "spec_drafts_total")
    draft_tokens = counter_increase(timeseries, "spec_draft_tokens_total")
    accepted_tokens = counter_increase(timeseries, "spec_accepted_tokens_total")
    if not drafts or not draft_tokens or accepted_tokens is None:
        return None
    return {
        "drafts": drafts,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted_tokens,
        "acceptance_rate": accepted_tokens / draft_tokens,
        # tokens produced per target forward pass: the accepted drafts plus the model's own token
        "mean_acceptance_length": 1 + accepted_tokens / drafts,
    }


def offload_summary(timeseries: list[dict]) -> dict:
    """Host-side cost of CPU offloading: server RAM and PCIe traffic (E5, EXPERIMENT_PLAN §6.4)."""

    def present(column: str) -> list[float]:
        return [row[column] for row in timeseries if row.get(column) is not None]

    kib_per_gib = 2**20  # NVML reports PCIe throughput in KiB/s
    server_rss = present("server_rss_gib")
    pcie_rx = present("pcie_rx_kbs")
    pcie_tx = present("pcie_tx_kbs")
    return {
        "server_rss_gib_max": max(server_rss, default=None),
        "pcie_rx_gib_s_mean": statistics.fmean(pcie_rx) / kib_per_gib if pcie_rx else None,
        "pcie_tx_gib_s_mean": statistics.fmean(pcie_tx) / kib_per_gib if pcie_tx else None,
    }


def _read_ts(path: Path) -> list[dict]:
    import csv

    rows = []
    try:
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("t") in (None, ""):
                    continue
                rows.append({k: (float(v) if v not in ("", None) else None) for k, v in r.items()})
        return [r for r in rows if r["t"] >= 0]
    except OSError:
        return []


# ----------------------------------------------------------------------------- main


def run_one(cfg: dict, repeat: int, base_url: str | None) -> Path:
    cfg = cfgmod.apply_overrides(cfg, [f"run.repeat={repeat}"])
    cfgmod.validate(cfg)
    chash = cfgmod.config_hash(cfg)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}_{cfg['model']['served_name']}_{chash}_r{repeat}"
    results = Path(os.environ.get("RESULTS_DIR") or REPO / "results")
    run_dir = results / cfg["experiment"] / run_id
    raw_dir = Path(os.environ.get("OUTPUT_DIR") or REPO / "outputs") / cfg["experiment"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"== run {run_id}\n   results: {run_dir}\n   raw:     {raw_dir}", flush=True)

    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    meta = collect_meta(run_id) | {"config_hash": chash, "repeat": repeat}
    tasks = load_tasks(cfg)

    server = None
    sampler = None
    log_path = run_dir / "server.log"
    try:
        if base_url is None:
            server = VllmServer(cfg, log_path)
            print("   " + " ".join(server.cmd), flush=True)
            server.start()
            startup = server.wait_healthy(cfg["server"]["health_timeout_s"])
            meta["server_startup_s"] = round(startup, 1)
            base_url = server.base_url
        print(f"   server ready ({meta.get('server_startup_s', 'external')} s)", flush=True)
        meta["server_cmd"] = server.cmd if server else None
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))

        wb = Wandb(cfg, meta, run_id, group=chash)
        sampler = Sampler(
            base_url + "/metrics",
            run_dir / "timeseries.csv",
            cfg["run"]["sample_interval_s"],
            server.proc.pid if server and server.proc else None,
        )
        prev = {"t": None, "gen": None}

        def to_wandb(row: dict) -> None:
            if row.get("t") is None or int(row["t"]) % 5:
                return
            data = {"t": row["t"]} | {
                f"vllm/{k}": row[k] for k in ("kv_usage", "running", "waiting", "preemptions_total")
            }
            if row.get("gen_tokens_total") is not None and prev["gen"] is not None:
                data["perf/throughput"] = (row["gen_tokens_total"] - prev["gen"]) / max(
                    1e-6, row["t"] - prev["t"]
                )
            prev["t"], prev["gen"] = row["t"], row.get("gen_tokens_total")
            data |= {f"sys/{k}": row[k] for k in ("server_rss_gib", "pcie_tx_kbs", "pcie_rx_kbs")}
            wb.log(data)

        sampler.on_row = to_wandb
        sampler.start()
        br = BudgetRun(cfg, tasks, base_url, raw_dir / "outputs.jsonl", wb, sampler)
        elapsed = asyncio.run(br.run(repeat))
        time.sleep(2)  # one more sample after the budget ends
    finally:
        # also on failure: a sampler left running would keep writing into this run's
        # timeseries.csv while the next --grid / --repeats run goes on
        if sampler is not None and sampler.is_alive():
            sampler.stop()
        if server is not None:
            server.stop()

    records = [br.records[k] for k in sorted(br.records)]
    with (run_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log = parse_server_log(log_path.read_text("utf-8", "replace")) if log_path.exists() else {}
    summary = summarize(cfg, records, elapsed, run_dir / "timeseries.csv", log)
    summary["run_id"] = run_id
    summary["scorer_version"] = SCORER_VERSION
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    wb.finish(summary, run_dir)
    print(
        f"== done {run_id}: S={summary['S']} finished={summary['tasks_finished']} "
        f"statuses={summary['status_counts']}",
        flush=True,
    )
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--repeats", default="0", help="comma-separated repeat ids, e.g. 0,1,2")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="override a config value, e.g. --set run.concurrency=16",
    )
    ap.add_argument("--base-url", default=None, help="use a running server instead of launching")
    ap.add_argument(
        "--grid",
        default=None,
        help="run several values of one setting in a row, e.g. --grid run.concurrency=16,32,64",
    )
    a = ap.parse_args(argv)
    cfg = cfgmod.apply_overrides(cfgmod.load(a.config), a.overrides)
    if a.grid:
        key, _, values = a.grid.partition("=")
        cfgs = [cfgmod.apply_overrides(cfg, [f"{key}={v}"]) for v in values.split(",") if v]
    else:
        cfgs = [cfg]
    failed = []
    for c in cfgs:
        for rep in [int(x) for x in a.repeats.split(",") if x.strip()]:
            try:
                run_one(c, rep, a.base_url)
            except Exception as e:  # one failed run must not cancel the others
                n = c["run"]["concurrency"]
                failed.append((n, rep))
                print(f"!! N={n} repeat {rep} failed: {type(e).__name__}: {e}", file=sys.stderr,
                      flush=True)  # fmt: skip
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["main", "run_one", "summarize", "parse_server_log", "tail"]
