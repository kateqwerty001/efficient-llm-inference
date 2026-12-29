# Efficient LLM Inference for Mathematical Reasoning under a Fixed Budget

NLP course project, Warsaw University of Technology, Winter 2026/27.

**Question:** which inference configuration solves the most MATH problems (MATH-500 first) on a single GPU within a 48 GB memory budget and a 1-hour wall-clock budget?

Inference optimisations (quantisation, speculative decoding, CPU offloading, concurrency) are usually evaluated in isolation and on short contexts. We evaluate them on long chain-of-thought mathematical reasoning under fixed hardware and time constraints: one at a time in Phase 2 and jointly in Phase 3.

## Setup

| | |
|---|---|
| Hardware | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), Eden HPC cluster (Slurm) |
| Models | Qwen3-8B, Qwen3-14B (main targets), Qwen3.5-9B (native MTP) |
| Benchmark | MATH-500 (`HuggingFaceH4/MATH-500`), extended by the other 4,500 MATH test problems into a 5,000-task queue so that fast configurations do not run out of tasks within the hour |
| Serving | vLLM |
| Scoring | Final answer extracted from `\boxed{}` (adjacent boxes count as one list answer, scorer version 2), checked for mathematical equivalence with Math-Verify |
| Memory budget | 48 GB GPU memory cap for main experiments (sensitivity checks at 86 GB and 24 GB: E7) |
| Monitoring | Weights & Biases (live dashboards); local result files are the source of truth |

Full experiment design: [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md).

## Quick start

Install [uv](https://docs.astral.sh/uv/) first.

### Reproduce the reported numbers without a GPU

This needs only a laptop; the committed results of all runs are in `results/`.

```bash
git clone https://github.com/kateqwerty001/efficient-llm-inference.git && cd efficient-llm-inference
uv sync --group plots                        # Linux x86_64 or macOS arm64; Windows: see below
uv run pytest -q                             # all tests must pass

uv run python scripts/rescore.py             # re-scores every run from its saved outputs;
                                             # must print "would change 0 task(s)"
uv run --group plots python scripts/plot_results.py   # rebuilds figures/concurrency/ (charts and runs.csv)
git status --short figures/                  # figures/concurrency/runs.csv must be unchanged
uv run python scripts/runtime_table.py       # runtime and memory per model -> figures/runtime_memory.csv
uv run python scripts/latex_tables.py        # report tables (B0, concurrency sweep, runtime) -> figures/tables/*.tex
```

`figures/concurrency/runs.csv` holds one row per run (correct answers in 1 h, throughput, latency, KV-cache usage, energy); [`docs/PROGRESS.md`](docs/PROGRESS.md) explains the results.

The charts of the other experiments are rebuilt the same way:

```bash
uv run --group plots python scripts/plot_speculative_offloading.py   # E4, E5 -> figures/speculative_offloading/
uv run --group plots python scripts/plot_quantisation.py             # E1, E2 -> figures/quantisation/
uv run --group plots python scripts/plot_e6.py                       # E6 -> figures/e6/
uv run --group plots python scripts/plot_e7.py                       # E7 -> figures/e7/
```

The two notebooks below are committed with their outputs. They analyse the baseline runs of Qwen3-8B and Qwen3-14B (B0 and the E3 sweep, 54 runs; the EDA also reads the three B0 runs of Qwen3.5-9B) and use the answers to the MATH-500 problems.

**Exploratory data analysis** of MATH-500, the extended task queue and the generated answers: [`notebooks/eda.ipynb`](notebooks/eda.ipynb). To run it again (about 30 s once the environment is installed; it downloads 11 MB of MATH problems that are not committed here):

```bash
uv run python scripts/fetch_math_extra.py
uv run --group plots --with jupyter jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
```

**Error analysis** of the wrong and truncated answers of these runs (error types with counts, every failed problem with what went wrong, cost of the errors): [`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb). It reads only `results/` and `data/math500/` (under a minute):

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

To reproduce a reported result, run B0 for Qwen3-8B in full: three one-hour runs at N = 1, which solved 52, 54 and 56 problems in our study (54 ± 2, B0 in the Phase 2 report). B0 uses only MATH-500, which is in the repository:

```bash
WANDB_MODE=disabled uv run python -m llm_inference.runner configs/B0_qwen3-8b.yaml --repeats 0,1,2
```

Each run writes `results/B0/<run_id>/summary.json`; its field `S` is the number of problems solved within the hour.

## Research questions

- **RQ1:** How do weight and KV-cache quantisation, alone and combined, affect memory, accuracy and the number of correct answers?
- **RQ2:** How do concurrency and CPU offloading affect latency, throughput and the number of correct answers?
- **RQ3:** How does speculative decoding (draft model or MTP) affect decoding speed and correct answers as concurrency grows?

## Experiments

**Baseline:** BF16, concurrency N = 1, no offloading, no speculative decoding.

**One-factor-at-a-time sweeps:**

| Factor | Settings |
|---|---|
| Weight quantisation (E1) | FP8 (W8A8), AWQ (W4A16); GPTQ in Phase 3 |
| KV-cache quantisation (E2) | FP8 (E4M3), with BF16 model weights |
| Concurrency (E3) | N ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256} |
| Speculative decoding (E4) | off / draft model, k ∈ {3, 5, 7} / EAGLE-3 head, k ∈ {2, 3, 5} / MTP, k ∈ {1, 2, 3, 5, 7} |
| CPU offloading (E5) | off / on, under a GPU memory cap |

Joint configurations (E6, Phase 3): a factorial grid of weights {BF16, FP8, AWQ} × KV cache {BF16, FP8} × draft model {off, Qwen3-0.6B} for Qwen3-8B and Qwen3-14B at N ∈ {8, 64}. B0, every point of the concurrency sweep and the best setting of E4 and E5 are repeated 3 times. E1 and E2 have one run per setting; their repeats follow in Phase 3.

Memory sensitivity (E7, Phase 3): quantised weights + FP8 KV cache at 86 GB (Qwen3-8B, Qwen3-14B); Qwen3-14B with AWQ weights or CPU offloading at 24 GB, where its BF16 weights do not fit.

**Metrics:** correct answers within 1 h (primary); throughput (tokens/s); per-task latency (median, p95); time to first token; peak VRAM; KV-cache utilisation; draft acceptance rate; host RAM and PCIe usage. Every task gets one status: correct, incorrect, parse error (no `\boxed{}` answer), truncated (hit the 32,768-token limit or never finished thinking), error (server error), timeout (still running when the hour ended) or not started.

## Status

Status on 2026-12-29: 282 one-hour runs in `results/`, all counted as runs on the 5,000-task queue (MATH-500 first; the 9 B0 runs used the 500-task MATH-500 queue, which is the same first 500 tasks with the same seeds and which none of them used up) and scored with scorer version 2 (adjacent `\boxed{}` answers count as one list; [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) §3.6). Results and findings: [`docs/PROGRESS.md`](docs/PROGRESS.md); data analysis: [`notebooks/eda.ipynb`](notebooks/eda.ipynb); error analysis: [`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb); runtime and memory: `scripts/runtime_table.py`. What is where in the repo: [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md).

B0 baselines and the concurrency sweep (E3) are done for Qwen3-8B, Qwen3-14B and Qwen3.5-9B: N = 1–256, 3 repeats at every N, 81 runs (best N by mean S: 32 for 8B with S = 736 ± 19, 128 for 14B with S = 523 ± 29, where N = 32–128 is a plateau, and 64 for Qwen3.5-9B with S = 898 ± 13). The sweep's runs are stored as `E3x` (`configs/E3x_*.yaml`, `results/E3x/`); its runs at the best N serve as B1. Charts: `figures/concurrency/`.

E1 (weight quantisation: official FP8 and AWQ checkpoints) and E2 (FP8 KV cache with BF16 weights) are done for Qwen3-8B (N ∈ {1, 32, 128}) and Qwen3-14B (N ∈ {1, 64, 256}), one run per setting, 18 runs. FP8 and AWQ weights raise S above BF16 at every N; the FP8 KV cache raises it at the two higher N and is on a par with BF16 at N = 1 (56 against 54 ± 2 for 8B, 28 against 30 ± 1 for 14B). Accuracy on finished answers is 91–98%. For 8B at N = 32, FP8 weights give S = 827, AWQ 925 and the FP8 KV cache 848, against 736 ± 19 with BF16; for 14B at N = 64, 715, 806 and 864 against 502 ± 20. The largest S of E1 and E2 is the FP8 KV cache for 8B at N = 128 (1,293 against 700 ± 32): FP8 halves the memory per cached token, so twice as many tokens fit. The generated answers of these 18 runs were committed on 2026-12-09; re-scoring them changes no answer. GPTQ follows in Phase 3. Charts: `figures/quantisation/`.

E4 (speculative decoding) on the 5,000-task queue is done for Qwen3-8B with the Qwen3-0.6B draft model (k ∈ {3, 5, 7}) and Qwen3.5-9B with MTP (k ∈ {1, 2, 3, 5, 7}), N ∈ {1, 8, 32, 64} (MTP k = 3 also at N = 128), 3 repeats of the best setting (best: N = 32, k = 5 for 8B with S = 589 ± 7, below B1 with 736 ± 19; N = 64, k = 3 for Qwen3.5-9B with S = 892 ± 9, on a par with B1 with 898 ± 13). Phase 3 adds an EAGLE-3 head for Qwen3-8B (k = 3 at the same N, k = 2 and 5 at N = 32), best at N = 32, k = 3 with S = 927 ± 8, above B1. Charts: `figures/speculative_offloading/`.

E5 (CPU offloading) on the 5,000-task queue is done for Qwen3-8B with 12 GB offloaded and Qwen3-14B with 22 GB offloaded, N ∈ {1, 32, 64, 128, 256}, 3 repeats of the best setting (best N: 128 for 8B with S = 85 ± 7, 32 for 14B with S = 34 ± 0). Charts: `figures/speculative_offloading/`.

E6 (joint configurations) is done for Qwen3-8B and Qwen3-14B: the factorial grid weights × KV cache × draft model at N ∈ {8, 64}, 3 repeats per cell, 144 runs (94 new, the rest reused from E1, E2, E3x and E4). Table and charts: `figures/e6/`.

E7 (memory sensitivity) covers N ∈ {64, 128, 256} at 86 GB and N ∈ {1, 8, 16, 32, 64, 128} at 24 GB, with 3 repeats of the best N of each configuration. Table and charts: `figures/e7/`.

Not run yet: Qwen3-8B with FP8 weights at 86 GB, and the 48 GB runs for the comparison with 86 GB at N = 128 and 256.

## Licence

- **Code and documentation** of this project: [MIT](LICENSE).
- **MATH-500 data** in `data/math500/`: MIT, © 2021 Dan Hendrycks (MATH) and © 2023 OpenAI (PRM800K). See [`data/math500/LICENSE`](data/math500/LICENSE).
- **The other 4,500 MATH test problems** (extended queue) and the MATH train split (used only in the EDA): MIT, downloaded from OpenAI PRM800K by `scripts/fetch_math_extra.py`; the problem files are not committed, because the original MATH dataset was taken down from Hugging Face after a DMCA notice. Only the ids of the queue are committed (`data/math5000_order.json`). The generated answers in `results/*/*/outputs.jsonl.gz` often restate these problems; they are committed in this public repository, because the problems are MIT-licensed and public in PRM800K and the answers are needed to re-score the runs (decision log, 2026-12-08).
- **Models** (Qwen3-8B and Qwen3-14B with their official FP8 and AWQ checkpoints, Qwen3.5-9B, Qwen3-0.6B, the EAGLE-3 head for Qwen3-8B): Apache-2.0. They are downloaded at run time and not redistributed.
- **Software:** vLLM (Apache-2.0), PyTorch (BSD-3-Clause), Math-Verify (Apache-2.0) and the other dependencies pinned in `uv.lock`, each under its own licence.
- Full list of third-party data, models and software: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Team

Michał Kukla, Katsiaryna Bokhan, Sebastian Pergała, Norbert Frydrysiak. Supervisor: Michał Gromadzki.
