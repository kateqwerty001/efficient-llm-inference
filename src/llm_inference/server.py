# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Start and stop a local vLLM OpenAI-compatible server for one run (EXPERIMENT_PLAN §3.4)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def vllm_command(cfg: dict, port: int) -> list[str]:
    exe = Path(sys.executable).with_name("vllm")
    exe = str(exe) if exe.exists() else (shutil.which("vllm") or "vllm")
    m, s = cfg["model"], cfg["server"]
    cmd = [
        exe,
        "serve",
        m["id"],
        "--revision",
        m["revision"],
        "--tokenizer-revision",
        m["revision"],
        "--served-model-name",
        m["served_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        str(s["dtype"]),
        "--gpu-memory-utilization",
        str(s["gpu_memory_utilization"]),
        "--max-model-len",
        str(s["max_model_len"]),
        "--max-num-seqs",
        str(s["max_num_seqs"]),
        "--kv-cache-dtype",
        str(s["kv_cache_dtype"]),
        "--seed",
        str(s["seed"]),
    ]
    cmd += technique_args(s)
    cmd += [str(a) for a in s.get("extra_args") or []]
    return cmd


def technique_args(server_cfg: dict) -> list[str]:
    """vLLM flags for the optional techniques. A missing or null key leaves the technique off.

    server.speculative     dict passed unchanged as --speculative-config (E4, EXPERIMENT_PLAN §7.4)
    server.cpu_offload_gb  GB of weights kept in host RAM: --cpu-offload-gb (E5, §7.5)
    """
    args = []
    speculative = server_cfg.get("speculative")
    if speculative:
        args += ["--speculative-config", json.dumps(speculative, sort_keys=True)]
    cpu_offload_gb = server_cfg.get("cpu_offload_gb")
    if cpu_offload_gb:
        args += ["--cpu-offload-gb", str(cpu_offload_gb)]
    return args


class VllmServer:
    def __init__(self, cfg: dict, log_path: Path, port: int | None = None):
        self.cfg = cfg
        self.port = port or free_port()
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self._log = None
        self.cmd = vllm_command(cfg, self.port)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w", encoding="utf-8")
        self._log.write("$ " + " ".join(self.cmd) + "\n")
        self._log.flush()
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=os.environ | {k: str(v) for k, v in (self.cfg["server"].get("env") or {}).items()},
        )

    def wait_healthy(self, timeout_s: float) -> float:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited with code {self.proc.returncode} during start-up; "
                    f"see {self.log_path}\n" + tail(self.log_path)
                )
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return time.monotonic() - t0
            except OSError:
                pass
            time.sleep(5)
        raise TimeoutError(f"vLLM not healthy after {timeout_s:.0f} s; see {self.log_path}")

    def stop(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                for sig, wait in ((signal.SIGINT, 60), (signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                    try:
                        os.killpg(self.proc.pid, sig)
                    except ProcessLookupError:
                        break
                    try:
                        self.proc.wait(timeout=wait)
                        break
                    except subprocess.TimeoutExpired:
                        continue
        finally:  # also when vLLM already exited (crash): close the log file
            if self._log is not None:
                self._log.close()


def tail(path: Path, n: int = 40) -> str:
    try:
        return "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-n:])
    except OSError:
        return ""
