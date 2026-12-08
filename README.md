# Efficient LLM Inference for Mathematical Reasoning under a Fixed Budget

NLP course project, Warsaw University of Technology, Winter 2026/27.

**Question:** which inference configuration solves the most MATH-500 problems on a single GPU within a 1-hour wall-clock budget?

Inference optimisations (quantisation, speculative decoding, CPU offloading, concurrency) are usually evaluated in isolation and on short contexts. We evaluate them individually and jointly on long chain-of-thought mathematical reasoning under fixed hardware and time constraints.

## Setup

| | |
|---|---|
| Hardware | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), Eden HPC cluster (Slurm) |
| Models | Qwen3-8B, Qwen3-14B (main targets), Qwen3.5-9B (native MTP) |
| Benchmark | MATH-500 (`HuggingFaceH4/MATH-500`), extended by the other 4,500 MATH test problems into a 5,000-task queue so that fast configurations do not run out of tasks within the hour |
| Serving | vLLM |
| Scoring | Final answer extracted from `\boxed{}` (adjacent boxes count as one list answer, scorer version 2), checked for mathematical equivalence with Math-Verify |
| Memory budget | 48 GB GPU memory cap for main experiments (sensitivity checks at 86 GB and 24 GB) |
| Monitoring | Weights & Biases (live dashboards); local result files are the source of truth |

Full experiment design: [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md).

## Quick start

Everything below needs only a laptop; the committed results of all runs are in `results/`. Install [uv](https://docs.astral.sh/uv/) first.

### Reproduce the reported numbers without a GPU

```bash
git clone https://github.com/kateqwerty001/efficient-llm-inference.git && cd efficient-llm-inference
uv sync --group plots                        # Linux x86_64 or macOS arm64; Windows: see below
uv run pytest -q                             # all tests must pass

uv run python scripts/rescore.py             # re-scores every run from its saved outputs;
                                             # must print "would change 0 task(s)"; runs whose
                                             # outputs are not committed (E1, E2) are listed as skipped
uv run --group plots python scripts/plot_results.py   # rebuilds figures/concurrency/ (charts and runs.csv)
git status --short figures/                  # figures/concurrency/runs.csv must be unchanged
uv run python scripts/runtime_table.py       # runtime and memory per model -> figures/runtime_memory.csv
uv run python scripts/latex_tables.py        # report tables (B0, concurrency sweep, runtime) -> figures/tables/*.tex
```

`figures/concurrency/runs.csv` holds one row per run (correct answers in 1 h, throughput, latency, KV-cache usage, energy); [`docs/PROGRESS.md`](docs/PROGRESS.md) explains the results.

The two notebooks below are committed with their outputs, which describe the earlier runs (B0 and the E3 sweep on the 500-task queue, commit `07b05ce`); they do not yet run on the current `results/`, so re-run them on a checkout of that commit.

**Exploratory data analysis** of MATH-500, the extended task queue and the generated answers: [`notebooks/eda.ipynb`](notebooks/eda.ipynb) (committed with its outputs). To run it again (about 30 s; downloads 11 MB of MATH problems that are not redistributed here):

```bash
uv run python scripts/fetch_math_extra.py
uv run --group plots --with jupyter jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
```

**Error analysis** of the wrong and truncated answers of all runs (error types with counts, every failed problem with what went wrong, cost of the errors): [`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb), also committed with its outputs. It reads only `results/` and `data/math500/` (under a minute):

```bash
uv run --group plots --with jupyter jupyter nbconvert --to notebook --execute --inplace notebooks/error_analysis.ipynb
```

**Windows.** `uv sync` refuses to run, because the lockfile covers Linux and macOS only. Use a throw-away environment with the versions pinned in `uv.lock` instead (Git Bash; the full list of commands is in [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md#development)), e.g.:

```bash
uv run --no-project --with pyyaml==6.0.4 --with "math-verify[antlr4-13-2]==0.9.0" python scripts/rescore.py
uv run --no-project --with matplotlib==3.11.2 --with pyyaml==6.0.4 python scripts/plot_results.py
```

### Run one experiment on a GPU

On a Linux machine with an NVIDIA GPU, after `uv sync`, a short baseline run (20 problems, 15-minute budget; the runner starts and stops its own vLLM server and downloads the model at its pinned revision):

```bash
WANDB_MODE=disabled uv run python -m llm_inference.runner configs/B0_qwen3-8b.yaml \
    --set experiment=smoke --set run.limit_tasks=20 --set run.budget_s=900
```

The run writes `results/smoke/<run_id>/` (`summary.json`, `tasks.jsonl`, `timeseries.csv`, ...; see [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md#run-outputs)). The protocol caps vLLM at `gpu_memory_utilization = 0.50` of a 96 GB GPU; on a GPU with less memory, change it with `--set server.gpu_memory_utilization=<fraction>`, and note that such results are not comparable with ours. The study's runs were submitted to a Slurm cluster with `cluster/submit.sh`; that workflow is described in [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md) and [`cluster/EDEN.md`](cluster/EDEN.md).

## Research questions

- **RQ1** – How do weight and KV-cache quantisation, alone and combined, affect memory, accuracy and the number of correct answers?
- **RQ2** – How do concurrency and CPU offloading affect latency, throughput and the number of correct answers?
- **RQ3** – How does speculative decoding (draft model or MTP) affect decoding speed and correct answers as concurrency grows?

## Experiments

**Baseline:** BF16, concurrency N = 1, no offloading, no speculative decoding.

**One-factor-at-a-time sweeps:**

| Factor | Settings |
|---|---|
| Weight quantisation (E1) | FP8 (W8A8), AWQ (W4A16), GPTQ (planned) |
| KV-cache quantisation (E2) | FP8 (E4M3), with BF16 model weights |
| Concurrency | N ∈ {1, 2, 4, 8, 16, 32, 64, 128} |
| Speculative decoding | off / draft model, k ∈ {3, 5, 7} / MTP, k ∈ {1, 2, 3, 5, 7} |
| CPU offloading | off / on, under a GPU memory cap |

The best settings are then combined into joint configurations. Key runs are repeated ≥ 3 times.

**Metrics:** correct answers within 1 h (primary); throughput (tokens/s); per-task latency (median, p95); time to first token; peak VRAM; KV-cache utilisation; draft acceptance rate; host RAM and PCIe usage. Unsolved tasks are categorised as timeout, resource exhaustion, incorrect answer or parse error.

## Status

B0 baselines and the concurrency sweep on the 5,000-task queue are done for Qwen3-8B, Qwen3-14B and Qwen3.5-9B: N = 2–256, 3 repeats at every N (best N by mean S: 32 for 8B with S = 736 ± 19, 128 for 14B with S = 523 ± 29, where N = 32–128 is a plateau, and 64 for Qwen3.5-9B with S = 898 ± 13). The sweep is E3; its runs are stored as `E3x` (`configs/E3x_*.yaml`, `results/E3x/`). All finished runs are scored with scorer version 2 (adjacent `\boxed{}` answers count as one list; [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) §3.6). Results and findings: [`docs/PROGRESS.md`](docs/PROGRESS.md); data analysis: [`notebooks/eda.ipynb`](notebooks/eda.ipynb); error analysis: [`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb); runtime and memory: `scripts/runtime_table.py`. What is where in the repo: [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md).

E1 (weight quantisation) and E2 (KV-cache quantisation)
configurations are implemented for Qwen3-8B and Qwen3-14B.
E1 currently covers official FP8 and AWQ checkpoints,
while E2 uses FP8 KV cache with unchanged BF16 weights.
The configurations include pinned model revisions and
unit tests. GPU smoke tests and full benchmark runs on
Eden are pending. GPTQ remains planned.

E4 (speculative decoding) on the 5,000-task queue is done for Qwen3-8B with the Qwen3-0.6B draft model (k ∈ {3, 5, 7}) and Qwen3.5-9B with MTP (k ∈ {1, 2, 3, 5, 7}), N ∈ {1, 8, 32, 64}, 3 repeats of the best setting (best: N = 32, k = 5 for 8B with S = 589 ± 7, below B1 with 736 ± 19; N = 64, k = 3 for Qwen3.5-9B with S = 892 ± 9, on a par with B1 with 898 ± 13). Charts: `figures/speculative_offloading/`.

E5 (CPU offloading) on the 5,000-task queue is done for Qwen3-8B with 12 GB offloaded and Qwen3-14B with 22 GB offloaded, N ∈ {1, 32, 64, 128, 256}, 3 repeats of the best setting (best N: 128 for 8B with S = 85 ± 7, 32 for 14B with S = 34 ± 0). Charts: `figures/speculative_offloading/`.

## Licence

- **Code and documentation** of this project: [MIT](LICENSE).
- **MATH-500 data** in `data/math500/`: MIT, © 2021 Dan Hendrycks (MATH) and © 2023 OpenAI (PRM800K). See [`data/math500/LICENSE`](data/math500/LICENSE).
- **The other 4,500 MATH test problems** (extended queue) and the MATH train split (used only in the EDA): MIT, downloaded from OpenAI PRM800K by `scripts/fetch_math_extra.py` and not redistributed, because the original MATH dataset was taken down from Hugging Face after a DMCA notice. Only the ids of the queue are committed (`data/math5000_order.json`).
- **Models** (Qwen3-8B, Qwen3-14B, Qwen3.5-9B and their FP8/AWQ variants, Qwen3-0.6B): Apache-2.0. They are downloaded at run time and not redistributed.
- **Software:** vLLM (Apache-2.0), PyTorch (BSD-3-Clause), Math-Verify (Apache-2.0) and the other dependencies pinned in `uv.lock`, each under its own licence.
- Full list of third-party data, models and software: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Team

Michał Kukla, Katsiaryna Bokhan, Sebastian Pergała, Norbert Frydrysiak. Supervisor: Michał Gromadzki.
