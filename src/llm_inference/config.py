# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
"""Run configs: YAML files with an optional ``base:`` file, plus ``--set key.sub=value`` overrides.

The resolved config (after merging) is what defines a run; it is saved next to the results.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

REQUIRED = ("experiment", "model.id", "model.revision", "run.concurrency", "run.budget_s")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _merge(load(path.parent / base), cfg)
    return cfg


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must be key=value, got {item!r}")
        node = cfg
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg


def get(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def validate(cfg: dict) -> None:
    for key in REQUIRED:
        try:
            get(cfg, key)
        except (KeyError, TypeError):
            raise ValueError(f"config is missing {key}") from None


def config_hash(cfg: dict) -> str:
    """Short hash of everything that defines the configuration, excluding the repeat id."""
    c = copy.deepcopy(cfg)
    c.get("run", {}).pop("repeat", None)
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]
