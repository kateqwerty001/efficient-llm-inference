# Third-party licences

Everything this project uses but did not write, with its licence.
Rule: **anything new (dataset, model checkpoint, library, copied code) is added here before it is used.**

Status column:
- **verified (2026-11-26)**: licence read from the source (repository LICENSE file or Hugging Face metadata).
- **check at pinning**: re-confirm when the version is pinned in `uv.lock`.

## Data (redistributed in this repo)

| Asset | Where in repo | Licence | Copyright | Source | Status |
|---|---|---|---|---|---|
| MATH-500 (`HuggingFaceH4/MATH-500`, rev `6e4ed1a`) | `data/math500/` | MIT | © 2021 Dan Hendrycks (MATH); © 2023 OpenAI (PRM800K split) | [MATH](https://github.com/hendrycks/math), [PRM800K](https://github.com/openai/prm800k) | verified (2026-11-26) |

## Data (downloaded at run time, not redistributed)

| Asset | Where | Licence | Copyright | Source | Status |
|---|---|---|---|---|---|
| Other 4,500 MATH test problems (from PRM800K `prm800k/math_splits/train.jsonl`, `test/` ids, commit `7ecc794`) | `data/math_extra/` (gitignored), built by `scripts/fetch_math_extra.py`; the `train/` problems of the same file are read only by `notebooks/eda.ipynb` (cached in `data/math_extra/`) | MIT | © 2021 Dan Hendrycks (MATH); © 2023 OpenAI (PRM800K) | [PRM800K](https://github.com/openai/prm800k) | verified (2026-11-27) |

Not committed: the original MATH dataset was taken down from Hugging Face after a DMCA notice (the problems come from AoPS competitions), so we only download it where needed. Only the task ids are committed (`data/math5000_order.json`). The models' generated answers to these problems (`results/*/*/outputs.jsonl.gz`) often restate them; they are committed in the public repository, because the problems are MIT-licensed and public in PRM800K (decision log, `docs/EXPERIMENT_PLAN.md` §13, 2026-12-08).

The full notices are in [`data/math500/LICENSE`](data/math500/LICENSE). The Hugging Face dataset card itself states no licence, so the licence follows the upstream works.

## Models (downloaded at run time, not redistributed)

| Model | Licence | Role | Status |
|---|---|---|---|
| `Qwen/Qwen3-8B` | Apache-2.0 | primary target | verified (2026-11-26) |
| `Qwen/Qwen3-14B` | Apache-2.0 | primary target | verified (2026-11-26) |
| `Qwen/Qwen3.5-9B` | Apache-2.0 | MTP target | verified (2026-11-26) |
| `Qwen/Qwen3-8B-FP8`, `Qwen/Qwen3-14B-FP8` | Apache-2.0 | weight quantisation (FP8) | verified (2026-11-26) |
| `Qwen/Qwen3-8B-AWQ`, `Qwen/Qwen3-14B-AWQ` | Apache-2.0 | weight quantisation (AWQ INT4) | verified (2026-11-26) |
| `Qwen/Qwen3-0.6B` | Apache-2.0 | speculative-decoding draft model | verified (2026-11-26) |
| GPTQ checkpoints | TBD | weight quantisation (GPTQ INT4) | add when chosen. A self-quantised model is a derivative of an Apache-2.0 model: keep its licence and NOTICE. |

If model outputs (generated reasoning) are ever published, they are subject to the model licence (Apache-2.0).

## Software (installed via `uv`, not redistributed)

Versions are the ones pinned in `uv.lock` (2026-11-26). Licences were read from PyPI metadata.

| Package | Version | Licence | Use | Status |
|---|---|---|---|---|
| vLLM | 0.33.0 | Apache-2.0 | serving engine (Linux only) | verified (2026-11-26) |
| PyTorch | 2.14.0 | BSD-3-Clause | backend of vLLM | check at first sync on Eden |
| Hugging Face `transformers` / `huggingface_hub` | 5.20.2 / 2.4.0 | Apache-2.0 | model loading | check at first sync on Eden |
| FlashInfer | 0.7.2.post1 | Apache-2.0 | attention kernels used by vLLM | check at first sync on Eden |
| `openai` | 3.60.0 | Apache-2.0 | client for the vLLM server | verified (2026-11-26) |
| `httpx` | 0.28.1 | BSD-3-Clause | HTTP client used by the runner (dependency of `openai`) | verified (2026-11-26) |
| `matplotlib` | 3.11.2 | Matplotlib License (PSF-based, BSD-compatible) | charts (`scripts/plot_results.py`, `plots` dependency group) | verified (2026-11-28) |
| `numpy` | 2.3.5 | BSD-3-Clause | dependency of matplotlib | verified (2026-11-28) |
| `pillow` | 13.0.0 | MIT-CMU | dependency of matplotlib (PNG output) | verified (2026-11-28) |
| `contourpy` | 1.4.0 | BSD-3-Clause | dependency of matplotlib | verified (2026-11-28) |
| `cycler` | 0.12.1 | BSD-3-Clause | dependency of matplotlib | verified (2026-11-28) |
| `fonttools` | 4.69.1 | MIT | dependency of matplotlib | verified (2026-11-28) |
| `kiwisolver` | 1.5.1 | BSD-3-Clause | dependency of matplotlib | verified (2026-11-28) |
| `pyparsing` | 3.3.3 | MIT | dependency of matplotlib | verified (2026-11-28) |
| `python-dateutil` | 4.0.0 | Apache-2.0 OR BSD-3-Clause | dependency of matplotlib | verified (2026-11-28) |
| `jupyter` / `ipython` / `nbconvert` | 1.1.1 / 9.19.1 / 7.17.2 | BSD-3-Clause | running the notebooks (`notebooks/*.ipynb`; not in `uv.lock`, added with `uv run --with jupyter`) | verified (2026-11-29) |
| `math-verify` | 0.9.0 | Apache-2.0 | answer equivalence | verified (2026-11-26) |
| `wandb` (client SDK) | 0.31.2 | MIT | live monitoring | verified (2026-11-26) |
| PyYAML | 6.0.x | MIT | configs | verified (2026-11-26) |
| `nvidia-ml-py` | 13.615.71 | BSD | GPU metrics (Linux only) | verified (2026-11-26) |
| `psutil` | 7.x | BSD-3-Clause | host metrics | verified (2026-11-26) |
| `pytest` (dev) | 9.x | MIT | tests | verified (2026-11-26) |
| `ruff` (dev) | 0.17.x | MIT | linting and formatting | verified (2026-11-26) |
| `hatchling` (build) | 1.x | MIT | build backend | verified (2026-11-26) |
| `lm-evaluation-harness` (if used) | | MIT | reference evaluation code | check when added |
| `llm-compressor` (if used for GPTQ) | | Apache-2.0 | self-quantisation | check when added |

## Services

| Service | Terms | Note |
|---|---|---|
| Weights & Biases | W&B terms of service (academic plan) | Logged data is stored by W&B; we log no personal data. |
| Eden cluster (MiNI, WUT) | faculty usage rules | Usage is monitored. Follow the rules in `cluster/EDEN.md`. |
