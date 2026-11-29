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
| Scoring | Final answer extracted from `\boxed{}`, checked for mathematical equivalence |
| Memory budget | 48 GB GPU memory cap for main experiments (sensitivity checks at 86 GB and 24 GB) |
| Monitoring | Weights & Biases (live dashboards); local result files are the source of truth |

Full experiment design: [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md).

## Research questions

- **RQ1** – How do weight and KV-cache quantisation, alone and combined, affect memory, accuracy and the number of correct answers?
- **RQ2** – How do concurrency and CPU offloading affect latency, throughput and the number of correct answers?
- **RQ3** – How does speculative decoding (draft model or MTP) affect decoding speed and correct answers as concurrency grows?

## Experiments

**Baseline:** BF16, concurrency N = 1, no offloading, no speculative decoding.

**One-factor-at-a-time sweeps:**

| Factor | Settings |
|---|---|
| Weight quantisation | 4-bit (AWQ / GPTQ) |
| KV-cache quantisation | lower-precision KV cache |
| Concurrency | N ∈ {1, 2, 4, 8, 16, 32, 64, 128} |
| Speculative decoding | off / draft model / MTP, k ∈ {3, 5, 7} |
| CPU offloading | off / on, under a GPU memory cap |

The best settings are then combined into joint configurations. Key runs are repeated ≥ 3 times.

**Metrics:** correct answers within 1 h (primary); throughput (tokens/s); per-task latency (median, p95); time to first token; peak VRAM; KV-cache utilisation; draft acceptance rate; host RAM and PCIe usage. Unsolved tasks are categorised as timeout, resource exhaustion, incorrect answer or parse error.

## Status

B0 baselines (Qwen3-8B, Qwen3-14B) and the concurrency sweep on the 5,000-task queue are done (best N: 32 for 8B, 64 for 14B); Qwen3.5-9B B0 is running with its own sampling settings. Results and findings: [`docs/PROGRESS.md`](docs/PROGRESS.md). What is where in the repo: [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md).

## Licence

- **Code and documentation** of this project: [MIT](LICENSE).
- **MATH-500 data** in `data/math500/`: MIT, © 2021 Dan Hendrycks (MATH) and © 2023 OpenAI (PRM800K). See [`data/math500/LICENSE`](data/math500/LICENSE).
- **The 4,500 extra MATH test problems** (from OpenAI PRM800K, MIT) are downloaded on each machine by `scripts/fetch_math_extra.py` and not redistributed; only their ids are committed (`data/math5000_order.json`).
- **Models** (Qwen3-8B, Qwen3-14B, Qwen3.5-9B and their FP8/AWQ variants, Qwen3-0.6B): Apache-2.0. They are downloaded at run time and not redistributed.
- Full list of third-party data, models and software: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Team

Michał Kukla, Katsiaryna Bokhan, Sebastian Pergała, Norbert Frydrysiak. Supervisor: Michał Gromadzki.
