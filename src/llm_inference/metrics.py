# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""System metrics sampled every second into timeseries.csv (docs/EXPERIMENT_PLAN.md §6.3, §10).

Sources: vLLM Prometheus ``/metrics``, NVML (GPU) and psutil (host). Every source is optional:
a failing source leaves empty cells and never stops the run.
"""

from __future__ import annotations

import csv
import os
import threading
import time
import urllib.request
from pathlib import Path

# column -> candidate Prometheus metric names (first one present wins; names differ by version)
VLLM_METRICS = {
    "kv_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "preemptions_total": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
    "gen_tokens_total": ("vllm:generation_tokens_total",),
    "prompt_tokens_total": ("vllm:prompt_tokens_total",),
    "prefix_hits_total": ("vllm:prefix_cache_hits_total",),
    "prefix_queries_total": ("vllm:prefix_cache_queries_total",),
    "spec_drafts_total": ("vllm:spec_decode_num_drafts_total",),
    "spec_draft_tokens_total": ("vllm:spec_decode_num_draft_tokens_total",),
    "spec_accepted_tokens_total": ("vllm:spec_decode_num_accepted_tokens_total",),
}
NVML_COLS = (
    "gpu_mem_used_mib",
    "gpu_util",
    "gpu_power_w",
    "gpu_temp_c",
    "pcie_tx_kbs",
    "pcie_rx_kbs",
)
HOST_COLS = ("host_ram_used_gib", "server_rss_gib")
COLUMNS = ("t", "wall", *VLLM_METRICS, *NVML_COLS, *HOST_COLS)


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum of sample values per metric name (labels ignored; one model per server)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{", 1)[0].strip()
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def pick_vllm(samples: dict[str, float]) -> dict[str, float | None]:
    row: dict[str, float | None] = {}
    for col, names in VLLM_METRICS.items():
        row[col] = next((samples[n] for n in names if n in samples), None)
    return row


class Nvml:
    """The GPU of this job. Under Slurm the job usually sees only its own GPU."""

    def __init__(self) -> None:
        self.ok = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            if pynvml.nvmlDeviceGetCount() == 1 or not vis:
                self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            elif vis.isdigit():
                self.h = pynvml.nvmlDeviceGetHandleByIndex(int(vis))
            else:
                self.h = pynvml.nvmlDeviceGetHandleByUUID(vis)
            self.ok = True
        except Exception:
            pass

    def info(self) -> dict:
        if not self.ok:
            return {}
        nv, h = self.nv, self.h
        out = {}
        for key, fn in (
            ("gpu_name", lambda: nv.nvmlDeviceGetName(h)),
            ("gpu_uuid", lambda: nv.nvmlDeviceGetUUID(h)),
            ("gpu_mem_total_mib", lambda: nv.nvmlDeviceGetMemoryInfo(h).total // 2**20),
            ("driver", lambda: nv.nvmlSystemGetDriverVersion()),
            ("cuda_driver", lambda: nv.nvmlSystemGetCudaDriverVersion_v2()),
            ("pcie_gen", lambda: nv.nvmlDeviceGetCurrPcieLinkGeneration(h)),
            ("pcie_width", lambda: nv.nvmlDeviceGetCurrPcieLinkWidth(h)),
        ):
            try:
                v = fn()
                out[key] = v.decode() if isinstance(v, bytes) else v
            except Exception:
                out[key] = None
        return out

    def sample(self) -> dict:
        row = dict.fromkeys(NVML_COLS)
        if not self.ok:
            return row
        nv, h = self.nv, self.h
        for col, fn in (
            ("gpu_mem_used_mib", lambda: nv.nvmlDeviceGetMemoryInfo(h).used / 2**20),
            ("gpu_util", lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu),
            ("gpu_power_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
            ("gpu_temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
            ("pcie_tx_kbs", lambda: nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES)),
            ("pcie_rx_kbs", lambda: nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES)),
        ):
            try:
                row[col] = fn()
            except Exception:
                pass
        return row


class Sampler(threading.Thread):
    """Background thread: one row per interval. ``t`` is seconds since budget t = 0."""

    def __init__(
        self,
        metrics_url: str,
        out_csv: Path,
        interval_s: float = 1.0,
        server_pid: int | None = None,
        on_row=None,
    ):
        super().__init__(daemon=True)
        self.url = metrics_url
        self.out_csv = out_csv
        self.interval = interval_s
        self.server_pid = server_pid
        self.on_row = on_row  # callback(row) e.g. for W&B; exceptions are ignored
        self.t0: float | None = None  # set by the runner at budget start
        self._halt = threading.Event()
        self.nvml = Nvml()
        self.last: dict = {}

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=10)

    def _host(self) -> dict:
        row = dict.fromkeys(HOST_COLS)
        try:
            import psutil

            row["host_ram_used_gib"] = psutil.virtual_memory().used / 2**30
            if self.server_pid:
                p = psutil.Process(self.server_pid)
                rss = p.memory_info().rss
                for c in p.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except Exception:
                        pass
                row["server_rss_gib"] = rss / 2**30
        except Exception:
            pass
        return row

    def _vllm(self) -> dict:
        try:
            with urllib.request.urlopen(self.url, timeout=2) as r:
                return pick_vllm(parse_prometheus(r.read().decode("utf-8", "replace")))
        except Exception:
            return dict.fromkeys(VLLM_METRICS)

    def run(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            nxt = time.monotonic()
            while not self._halt.is_set():
                now = time.monotonic()
                row = {
                    "t": round(now - self.t0, 3) if self.t0 is not None else None,
                    "wall": round(time.time(), 3),
                }
                row |= self._vllm() | self.nvml.sample() | self._host()
                w.writerow(row)
                f.flush()
                self.last = row
                if self.on_row is not None:
                    try:
                        self.on_row(row)
                    except Exception:
                        pass
                nxt += self.interval
                self._halt.wait(max(0.0, nxt - time.monotonic()))
