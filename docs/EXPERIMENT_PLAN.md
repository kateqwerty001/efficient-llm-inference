# Experiment Plan

**Project:** Efficient LLM Inference for Mathematical Reasoning under a Fixed Budget
**Status:** v1.4 (2026-12-09). Phase 2 is done: B0 and the concurrency sweep for all three models, E1 (FP8, AWQ), E2, E4 and E5, 154 runs, all counted as runs on the 5,000-task queue (§4.4). Phase 3: E6 is done and E7 partly done; GPTQ and the E1/E2 repeats are planned (§9). Measured values are added below and marked *Measured* or *Checked*. Results: [`PROGRESS.md`](PROGRESS.md).
**Rule:** anything in §3 *Fixed protocol* changes only by team decision, recorded in §13 *Decision log*. A change there invalidates all earlier runs.

---

## Contents

1. [Goal and research questions](#1-goal-and-research-questions)
2. [Background: where the time and memory go](#2-background-where-the-time-and-memory-go)
3. [Fixed protocol (identical for every run)](#3-fixed-protocol-identical-for-every-run)
4. [Task selection and ordering](#4-task-selection-and-ordering)
5. [Baselines](#5-baselines)
6. [Metrics](#6-metrics)
7. [Techniques](#7-techniques)
8. [Combining techniques](#8-combining-techniques)
9. [Experiment stages and run matrix](#9-experiment-stages-and-run-matrix)
10. [What every run must save](#10-what-every-run-must-save) (incl. 10.1 live monitoring with W&B)
11. [Analysis and statistics](#11-analysis-and-statistics)
12. [Risks and mitigations](#12-risks-and-mitigations)
13. [Decision log](#13-decision-log)

---

## 1. Goal and research questions

**Main question.** Which inference configuration solves the most MATH problems (MATH-500 first, §4.4) on one GPU, within a **48 GB GPU memory budget** and a 1-hour wall-clock budget?

We want each technique to be *really applicable*, so it has to be tested in conditions where it can matter. In practice that means long reasoning, many concurrent requests, and limited GPU memory. With the full 96 GB, memory becomes binding only at very high concurrency, and the memory-saving techniques would look useless because of the generous card. We therefore cap vLLM at 48 GB for all main experiments (§3.4, §7.6).

| RQ | Question | Hypothesis | Experiments |
|---|---|---|---|
| RQ1 | How do weight and KV-cache quantisation, alone and combined, affect memory, accuracy and correct answers per hour? | **H1**: joint quantisation frees the most memory and allows the highest concurrency; aggressive settings may lose accuracy. | E1, E2, E6 |
| RQ2 | How do concurrency and CPU offloading affect latency, throughput and correct answers per hour? | **H2**: correct answers per hour peak at an intermediate concurrency; offloading does not help when the model and KV cache fit in VRAM. | E3, E5, E7 |
| RQ3 | How does speculative decoding (draft model or MTP) affect speed and correct answers as concurrency grows? | **H3**: speed-up at low concurrency, shrinking as concurrency grows. | E4 |

---

## 2. Background: where the time and memory go

This section explains why the techniques work. Read it before §7.

### 2.1 Two phases of generation

| Phase | What happens | Bottleneck |
|---|---|---|
| **Prefill** | The whole prompt is processed in one forward pass. Produces the first token. | Compute (matrix multiplications). Short for MATH-500, whose prompts are about 100–300 tokens. |
| **Decode** | One new token per forward pass, repeated thousands of times for a reasoning model. | **Memory bandwidth.** Every step reads *all model weights* plus the KV cache of every running sequence from GPU memory. |

For reasoning models, decode is more than 99% of the time. Most techniques target decode.

### 2.2 Why batching (concurrency) helps

During decode the GPU's compute units are mostly idle, waiting for weights to arrive from memory. If 32 sequences decode together, the weights are read **once** and used 32 times. Throughput grows almost linearly with batch size until either:

- the GPU becomes **compute-bound** (the batch is large enough to saturate the compute units), or
- the **KV cache runs out of memory** (no room for more sequences).

### 2.3 The KV cache

For every generated token, each attention layer stores a key and a value vector so they need not be recomputed.

```
KV bytes per token = 2 (K and V) × layers × KV heads × head dim × bytes per element
```

| Model | Layers | KV heads | Head dim | KV per token (BF16) | One 32k-token sequence |
|---|---|---|---|---|---|
| Qwen3-8B | 36 | 8 | 128 | 144 KiB | ~4.7 GB |
| Qwen3-14B | 40 | 8 | 128 | 160 KiB | ~5.2 GB |
| Qwen3.5-9B | 32, of which 8 with attention | 4 | 256 | 32 KiB | ~1.0 GB |

*Checked (pinned `config.json`):* Qwen3.5-9B is a hybrid model. Only its 8 full-attention layers keep a growing KV cache; the other 24 layers use linear attention with a state of fixed size. Its KV footprint is therefore much smaller, and KV-cache results are not directly comparable to Qwen3.

*Measured (B0 start-up logs, 48 GB budget):* vLLM fits **785k tokens in 27.3 GiB** of KV cache for Qwen3.5-9B, about 36 KiB per token, against 144 KiB for Qwen3-8B (220–225k tokens in 30.3–30.9 GiB). So it is about 4× smaller per token, as expected for hybrid attention, and up to 19 sequences of 40,960 tokens fit at once.

**Total KV demand = tokens per sequence × concurrent sequences × KV per token.**
The KV cache is the memory that grows. Weights are fixed.

### 2.4 How vLLM uses GPU memory

At startup vLLM reserves `gpu_memory_utilization × total VRAM` and splits it as follows:

```
reserved = model weights + activation workspace + KV cache (everything left)
```

The startup log prints the KV cache capacity in tokens (`GPU KV cache size: N tokens`). Record it for every run.

When the KV cache is full during generation, vLLM **does not crash**. It stops admitting new requests (they wait in a queue) and *preempts* running ones: it frees their KV cache and recomputes it later. The visible effect is lower throughput and higher latency. **This is the mechanism behind H2.**

### 2.5 The memory hierarchy (relevant for offloading)

| Memory | Bandwidth (approximate) | Capacity on our node |
|---|---|---|
| GPU GDDR7 (NVIDIA RTX PRO 6000 Blackwell Server Edition) | ~1.8 TB/s | 96 GB physical; **48 GB budget** for our runs |
| PCIe link GPU ↔ CPU | **Gen5**, ~50 GB/s in practice (verified on stud-2, 2026-11-26) | n/a |
| CPU RAM | ~100+ GB/s | what Slurm `--mem` gives us |

PCIe is about **35× slower** than GPU memory. That is the main cost of offloading. *Measured in E5:* the GPU receives about 40 GiB/s over PCIe at N = 1 (39.5 and 40.4 GiB/s), less than the assumed 50 GB/s (§7.5).

---

## 3. Fixed protocol (identical for every run)

### 3.1 Hardware and software

| Item | Value |
|---|---|
| GPU | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB, Eden node `stud-2` or `stud-3` |
| **GPU memory budget** | **48 GB** (`--gpu-memory-utilization 0.50`) for every run except calibration (§9, Stage 1) and the sensitivity checks (§7.6) |
| Slurm | `-p student --gres=gpu:1 --cpus-per-task=8 --mem=64G` (128G for offloading runs), restricted to `stud-2`/`stud-3` by `cluster/submit.sh` (all other nodes excluded, so a job takes whichever of the two is free first) |
| Serving engine | **vLLM 0.33.0** (PyTorch 2.14.0), pinned in `pyproject.toml` and `uv.lock`. Upgrading means re-running the baselines. |
| Python | 3.12 (`.python-version`) |
| Client | our own async runner talking to the OpenAI-compatible server (`/v1/chat/completions`) |
| vLLM sampler | vLLM's own sampler: `VLLM_USE_FLASHINFER_SAMPLER=0` (set in `configs/base.yaml`, `server.env`). FlashInfer has no prebuilt kernels for this GPU on Eden and the server crashed at start-up (§13, 2026-11-27). Sampling parameters are unchanged. |
| Recorded per run | node name, GPU name, driver, CUDA, vLLM version, git commit, Slurm job id |

Both nodes must have identical GPUs and drivers. *Measured (from `meta.json` of all 154 runs):* both nodes have the NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB), driver 615.71.09, CUDA driver 13.4, PCIe Gen5 x16, so runs from either node are compared directly. (NVML sometimes reports PCIe Gen1 at run start: that is the idle power-saving link state, not a different slot.)

### 3.2 Models

| Model | Role | Hugging Face id | Licence |
|---|---|---|---|
| Qwen3-8B | primary target, all sweeps | `Qwen/Qwen3-8B` | Apache-2.0 |
| Qwen3-14B | primary target, all sweeps (higher memory pressure) | `Qwen/Qwen3-14B` | Apache-2.0 |
| Qwen3.5-9B | native MTP target for RQ3 | `Qwen/Qwen3.5-9B` (one MTP layer, `mtp_num_hidden_layers = 1` in the pinned `config.json`) | Apache-2.0 |

Pin the Hugging Face revision (commit hash) of every checkpoint in the config. Every model, quantised variant and draft model must be listed with its licence in `THIRD_PARTY_LICENSES.md` before use.

### 3.2a Benchmark data

MATH-500 (`HuggingFaceH4/MATH-500`, revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`) is stored in `data/math500/` and rebuilt by `scripts/fetch_math500.py` (SHA-256 verified). **Licence: MIT**, © 2021 Dan Hendrycks (MATH) and © 2023 OpenAI (PRM800K). The notices are in `data/math500/LICENSE`, which must stay with the data. The 4,500 further MATH test problems of the 5,000-task queue (§4.4) come from OpenAI PRM800K (MIT); they are downloaded per machine and the problem files are not committed (the generated answers, which often restate them, are; §13, 2026-12-08).

### 3.3 Generation settings

| Setting | Value | Reason |
|---|---|---|
| Thinking mode | **ON** (`enable_thinking=True`) | Long chain-of-thought is the regime we study. |
| Temperature / top_p / top_k / min_p | 0.6 / 0.95 / 20 / 0 (Qwen3) · **1.0** / 0.95 / 20 / 0 (Qwen3.5) | Each model uses its own card's recommendation for thinking mode. Greedy decoding causes repetition loops in Qwen3. |
| Presence / repetition penalty | 0 / 1.0 (Qwen3) · **1.5** / 1.0 (Qwen3.5) | Qwen3: default. Qwen3.5: its card recommends `presence_penalty` 1.5 against endless repetition; with 0 it looped in 7 of 12 answers (§13, 2026-11-29). Set in `configs/B0_qwen3.5-9b.yaml`. |
| `max_tokens` (output) | **32768** | Qwen's recommendation for reasoning. Under 2% of answers may hit it. *Measured (154 runs):* Qwen3 at most 12 answers per run (E2, 8B at N = 128: 0.9 %) and at most 2.4 % of the finished answers of any run; Qwen3.5-9B up to 28 per run, at most 8 %. |
| `max_model_len` | **40960** | Qwen3 native context (prompt plus output). Qwen3.5-9B runs with it without problems (B0, 2026-11-29). |
| Prompt | System prompt: none. User: `{problem}\n\nPlease reason step by step, and put your final answer within \boxed{}.` | Qwen's recommended math prompt. |
| Chat template | the model's own, from the pinned revision | |
| Per-request seed | `seed = 1000 × repeat_id + task_index` | Reproducible sampling per task. Batching still adds small numerical non-determinism. |
| Repeats | `repeat_id ∈ {0, 1, 2}` | 3 repeats for every key configuration: B0, every N of the sweep and the best E4/E5 setting, plus the settings that were best before the E4/E5 grids were extended (§13, 2026-12-07). The other E4/E5 settings and E1/E2 ran once in Phase 2; E1/E2 repeats follow in Phase 3 (§9). |

### 3.4 Server settings (constant unless the technique itself changes them)

| vLLM flag | Value | Note |
|---|---|---|
| `--dtype` | `bfloat16` | |
| `--gpu-memory-utilization` | **`0.50`** (= 48 GB budget) | `0.90` only for calibration and the 86 GB sensitivity check; `0.25` only for the 24 GB check (§7.6). |
| KV cache size flag | **not used** | Never fix the KV cache size directly (newer vLLM has a flag for this). The budget must cap **total** memory, so that memory freed by smaller weights becomes KV cache. |
| `--max-model-len` | `40960` | |
| `--max-num-seqs` | `256` | Concurrency is limited by the **client** (N), never by this flag. |
| `--enable-prefix-caching` | default (on) | Same for all runs. The shared prompt suffix gives little benefit here. |
| Chunked prefill | default (on) | |
| `--kv-cache-dtype` | `auto` (= BF16) | Changed only in E2. |
| `--seed` | `0` | |

### 3.5 Time budget semantics

- **t = 0** is when the first request is sent, *after* the server reports healthy. Model loading is **not** part of the budget.
- **Budget T = 3600 s.**
- The runner sends tasks **in the fixed order of §4**, keeping exactly N requests in flight.
- At t = T, all in-flight requests are aborted (status `timeout`) and no new requests are sent (remaining tasks: `not_started`).
- A task counts as **solved** only if it finished before T **and** its answer is correct.
- Every task records its finish time, so the score at any t ≤ T (15/30/60 min) can be computed from the same run.

### 3.6 Answer extraction and scoring

1. Split the output at the last `</think>`. If `</think>` is missing, the answer was truncated in its thinking (`finish_reason = length`), so the status is `truncated`.
2. From the text after `</think>`, take the **last** `\boxed{...}` (with balanced-brace parsing), together with the boxes directly before it that form one list with it: only separators (spaces, commas, `$`, `\quad`, "and", "or") stand between them. `\boxed{-2}, \boxed{1}` gives `-2, 1`; `first \boxed{1} then \boxed{2}` still gives `2`. If there is no box, the status is `parse_error`.
3. Compare with the reference using **`math-verify`** (Hugging Face), pinned version: `verify(parse(gold), parse(pred))`. It compares lists as sets, so `-2, 1` matches `1, -2`, and `1 + \sqrt{19}, 1 - \sqrt{19}` matches `1 \pm \sqrt{19}`. Timeout 5 s on Linux; none on Windows, where math-verify's timeout does not work (offline rescoring only).
4. Status is `correct` or `incorrect`.

This is **scorer version 2** (§13, 2026-11-28), recorded as `scorer_version` in every `summary.json`. Version 1 used only the last box. `scripts/rescore.py` re-scores finished runs from their saved outputs; it changes only answer-dependent fields.

Unit-test the extractor on edge cases: nested braces, `\boxed` inside thinking, multiple boxes, `\dfrac` vs `\frac`, intervals, units, degrees.

### 3.7 Task status categories (every task gets exactly one)

| Status | Meaning |
|---|---|
| `correct` | finished before T, answer equivalent to reference |
| `incorrect` | finished, answer parsed, wrong |
| `parse_error` | finished, no `\boxed{}` after `</think>` |
| `truncated` | hit `max_tokens` or `max_model_len` |
| `error` | server error, OOM or crash |
| `timeout` | in flight at T, aborted |
| `not_started` | never sent, budget ran out |

---

## 4. Task selection and ordering

### 4.1 Principles

1. **Use all 500 tasks as the queue.** Fast configurations must not run out of tasks before T; if they do, they hit a ceiling and become indistinguishable. *Measured:* 500 was not enough, so the queue was extended to 5,000 tasks, with MATH-500 unchanged as its first 500 (§4.4).
2. **Do not choose tasks based on our models' results.** Removing "too easy" or "too hard" tasks after seeing results is selection bias. If a difficulty restriction is wanted, it is a team decision taken *before* Stage 1, with a stated reason.
3. **Every prefix of the order must be representative.** A slow configuration only processes the first part of the queue, and that part must have the same mix of levels and subjects as the full set. Otherwise slow and fast configurations face different difficulty.

### 4.2 Ordering algorithm (stratified interleaving)

```
seed = 2026
strata = groups of tasks with the same (level, subject)      # 5 × 7 = 35 strata
for each stratum s with n_s tasks:
    shuffle its tasks with RNG(seed, s)
    u_s ~ Uniform(0, 1) from RNG(seed, s)
    the task at rank r (0-based) gets key = (r + u_s) / n_s
order = all 500 tasks sorted by key (ties broken by task id)
```

With this order, any prefix of length k contains each stratum in proportion n_s/500, up to ±1 task.

**Output:** `data/math500_order.json`, an ordered list of `unique_id`s from `HuggingFaceH4/MATH-500` (pinned dataset revision). It is generated once, committed, and never changed. All runs and repeats use the **same order**; only the sampling seed changes between repeats.

**Check after generating:** for prefixes k = 25, 50, 100 and 200, the level and subject distribution should match the full set (print a table).

### 4.3 Dev subset

For debugging only: the **first 50 tasks** of the fixed order with a 15-minute budget. Never reported as a result.

### 4.4 Extended 5,000-task queue (§13 2026-11-27, adopted 2026-11-29)

*Measured:* principle 1 above did not hold. Qwen3-8B at N = 32 finishes all 500 tasks in 43 min, and Qwen3-14B at N = 32 in 57 min, so at N ≥ 32 S is capped at about accuracy × 500 and fast configurations become indistinguishable.

Fix: `data/math5000_order.json`, built by `scripts/make_order_5000.py`.
- **Positions 0–499:** the MATH-500 order of §4.2, unchanged.
- **Positions 500–4999:** the other 4,500 problems of the MATH test split, ordered by the same algorithm with seed `"2026-extra"`.
- **Source:** OpenAI PRM800K, `prm800k/math_splits/train.jsonl`, ids starting with `test/`, commit `7ecc794`, MIT, one duplicate removed. Task indices are 500–4999, so MATH-500 tasks keep their seeds on both queues and, within a repeat, no extra task shares a seed with a MATH-500 task.
- **Not redistributed:** the problem texts are downloaded per machine by `scripts/fetch_math_extra.py`, SHA-256 checked. The original MATH dataset was taken down from Hugging Face after a DMCA notice, so `data/math_extra/` is gitignored; only the ids are committed.

**Consequence:** a run that never reaches task 500 sees exactly the same tasks, order and seeds on either queue, so its result is valid for both. Since 2026-11-29 the 5,000-task queue is the queue for every scored run, and every reported result counts as a 5,000-task run (§13). The concurrency sweep runs on it as experiment `E3x` (configs `E3x_*.yaml`). B0 ran on the 500-task queue and is reported unchanged. The early E3 runs were replaced by E3x runs at every N (§13, 2026-12-06); E3 runs that used up the 500 tasks were never reported. Every technique sweep (E1, E2, E4, E5, and E6 in Phase 3) uses the long queue.

---

## 5. Baselines

### 5.1 B0, the naive baseline (as in the proposal)

| | |
|---|---|
| Weights | BF16 |
| KV cache | BF16 (`auto`) |
| Concurrency | **N = 1** (one request at a time) |
| Speculative decoding | off |
| Offloading | off |
| GPU memory | 48 GB budget (`0.50`) |
| Everything else | §3 |

Run for all 3 models × 3 repeats.

B0 is the reference point the proposal promised. It is a **weak** baseline, though: nobody serves a GPU at N = 1. Beating it says little about a technique.

### 5.2 B1, the strong baseline (recommended addition)

B1 is B0 with the **best concurrency N\*** found in E3 (plain BF16 vLLM, properly batched).

Each technique should be judged against **B1**: "does it help beyond what plain batching already gives?" Report both B0 and B1.

### 5.3 Reference: the unconstrained accuracy ceiling (from Stage 1)

This is each model's accuracy on all 500 tasks with **no time limit**, run at `0.90` memory for speed. Memory does not change the outputs, only how fast they are produced. No configuration can exceed it. It also lets us split every result into two parts:

```
correct answers in 1 h ≈ (tasks finished in 1 h) × (accuracy on finished tasks)
                         └─ speed (techniques) ┘   └─ quality (quantisation risk) ┘
```

*Measured (instead of a separate Stage 1 run, §13 2026-11-28):* the early E3 runs that finished all 500 tasks (BF16, 48 GB) gave accuracy ceilings on MATH-500 of **96.2–96.4 %** for Qwen3-8B (N = 32, 64, 128) and **97.4 %** for Qwen3-14B (N = 32) (scorer version 2, §3.6). Those runs are no longer reported as results (§13 2026-11-29); they remain in git history (commit `0784915`, `results/E3/`). On the 5,000-task queue, accuracy on finished tasks per E3x run is 95.3–97.8 % (8B) and 93.5–98.4 % (14B), and 96.5–97.6 % and 96.9–98.4 % at N ≥ 16, where each run finishes 395 tasks or more; this is consistent with these ceilings.

---

## 6. Metrics

### 6.1 Primary metric

| Metric | Definition |
|---|---|
| **S(T)**: correct answers within budget | number of tasks with status `correct` and finish time ≤ T, for T = 3600 s. Also report S(900), S(1800) and the full curve S(t). |

A run is **saturated** if no task is left `not_started`. Its S(3600) is then capped by the queue length. On the 5,000-task queue no run comes close (the most any run started in 1 h is 1,464 tasks: E2, Qwen3-8B at N = 128). Runs on the old 500-task queue that were saturated are not reported (§4.4, §13 2026-11-29).

### 6.2 Decomposition metrics (explain *why* S changes)

| Metric | Definition |
|---|---|
| Tasks finished | tasks with a final status other than `timeout` or `not_started` |
| Accuracy on finished tasks | `correct / finished` |
| Accuracy on common prefix | accuracy on the first k tasks of the order, where k = the smallest number finished by any compared configuration. This is a fair accuracy comparison on identical tasks. |
| Tasks per hour | finished ÷ elapsed hours |

### 6.3 System metrics

| Metric | Definition | Source |
|---|---|---|
| Output throughput | total generated tokens ÷ elapsed time (tok/s) | runner |
| Per-task latency (median, p95) | request sent → last token received | runner |
| TTFT (median, p95) | request sent → first token (streaming) | runner |
| TPOT (median) | (latency − TTFT) ÷ (output tokens − 1). **Key for speculative decoding.** | runner |
| Output length (mean, median, p95) | completion tokens per task | runner |
| Weight memory | GB used by weights | vLLM startup log |
| KV cache capacity | tokens the KV cache can hold | vLLM startup log |
| KV cache usage (mean, max %) | `vllm:kv_cache_usage_perc` sampled every 1 s | `/metrics` |
| Running / waiting requests | `vllm:num_requests_running`, `vllm:num_requests_waiting` | `/metrics` |
| Preemptions | `vllm:num_preemptions_total`. **Shows when memory is binding.** | `/metrics` |
| GPU memory used | NVML, 1 s sampling. Mostly reflects vLLM's reservation, so do not interpret it as "real" usage. | NVML |
| GPU utilisation, power | NVML, 1 s sampling | NVML |
| Energy per correct answer | ∫ power dt ÷ S(T) | NVML |

Metric names differ between vLLM versions (older versions use `gpu_cache_usage_perc`). *Checked for vLLM 0.33.0:* `vllm:kv_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_preemptions_total` and `vllm:generation_tokens_total` are all present and sampled in every run (`timeseries.csv`).

### 6.4 Technique-specific metrics

| Technique | Metric | Source |
|---|---|---|
| Speculative decoding | acceptance rate = accepted ÷ drafted tokens; mean accepted length per step | vLLM spec-decode metrics in `/metrics` |
| CPU offloading | host RAM of the vLLM process (RSS); PCIe RX/TX throughput | `psutil`; NVML `nvmlDeviceGetPcieThroughput` or `nvidia-smi dmon -s t` |

### 6.5 Failure analysis

For every run, count tasks per status (§3.7) and break the counts down by level and subject.

---

## 7. Techniques

For each technique: what it is, how we apply it, what it changes, and what we expect on the metrics.

Symbols in the expected-effect tables: ↑ increases, ↓ decreases, ≈ roughly unchanged, ? depends.

### 7.1 Concurrency (batching): E3

**What it is.** Several requests are processed together in each decode step. vLLM uses *continuous batching*: finished requests leave the batch and new ones join at every step (Orca), and the KV cache is stored in pages, so memory is not wasted (PagedAttention).

**How we apply it.** The client keeps N requests in flight, with N ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}, 3 repeats each. Above 32 is an extension of the proposal, needed to reach the memory limit; N = 256 was added on 2026-12-04 as the reference for 4·N\* in E1, E2 and E5 (§13). On the 5,000-task queue the runs are stored as experiment `E3x` (`configs/E3x_*.yaml`, `results/E3x/`), because the experiment name is part of each run's config hash; charts and reports call them E3.

**Why it works.** Decode is bandwidth-bound (§2.2). One weight read serves N sequences.

**When it stops helping.** Either compute saturates, or the KV cache fills up: requests queue and get preempted (§2.4). Under the 48 GB budget, with about 5k-token answers, the KV cache is expected to fill at roughly **N ≈ 40 for 8B and N ≈ 20 for 14B** in BF16 (§7.6). The measured values follow below.

| Metric | Expected effect as N grows |
|---|---|
| Throughput (tok/s) | ↑ strongly, then flattens |
| Per-task latency, TPOT | ↑ (each sequence gets a smaller share of the GPU) |
| KV usage, preemptions | ↑; preemptions appear past the memory limit |
| Accuracy on finished tasks | ≈ (outputs are not changed) |
| **S(T)** | ↑ then flat or ↓ (**H2**: peak at intermediate N) |

*Measured (5,000-task queue, scorer version 2; every N has 3 repeats, values are means, S as mean ± SD; N = 1 is B0; details in [`PROGRESS.md`](PROGRESS.md)):*

| | Qwen3-8B | Qwen3-14B | Qwen3.5-9B |
|---|---|---|---|
| S at N = 1 → 16 | 54 → 522 (9.7×) | 30 → 391 (13.0×) | 24 → 390 (16.0×) |
| **Best N by mean S (N\*)** | **32: S = 736 ± 19** | **128: S = 523 ± 29** (plateau: 64 gives 502 ± 20) | **64: S = 898 ± 13** |
| S at the other N ≥ 32 | 655 ± 56 (64), 700 ± 32 (128), 678 ± 62 (256) | 489 ± 33 (32), 502 ± 20 (64), 484 ± 37 (256) | 604 ± 13 (32), 886 ± 31 (128), 882 ± 17 (256) |
| Peak throughput | 1,157 tok/s at N = 32 | 728 tok/s at N = 128 | 2,236 tok/s at N = 64 |
| KV cache binding (mean usage ≥ 90 %, preemptions in the thousands) | from N = 64 | from N = 32 | from N = 128 |
| Accuracy on finished tasks | 96–98 % at every N | 95–99 % at every N | 92–97 % at every N (most losses are truncations) |

**H2 holds:** S peaks at an intermediate N, just below the point where the KV cache fills up (8B: 4 preemptions per run at N = 32, about 2,800 at N = 64). For 14B (N = 32–128) and Qwen3.5-9B (N = 64–256) the peak is a plateau: neighbouring means differ by less than 1 SD. The estimate above holds: the cache fills between the grid points around it (8B: 70 % full at N = 32, full at 64; 14B: 62 % at N = 16, 94 % at 32), and at N = 32 an 8B sequence holds about 4.9k tokens of KV cache on average, close to the 5k assumed. Qwen3.5-9B, with about 4× less KV memory per token (§2.3), fills its cache only at N = 128 and reaches the highest S of the three models despite answers about 1.6× longer. For 14B the technique sweeps (E1, E2, E5) used N\* = 64, which is within 1 SD of the best mean at N = 128 (§13, 2026-12-06).

Concurrency is the lever through which memory-saving techniques pay off. Quantisation alone at N = 1 mostly shows speed and accuracy effects. Its memory benefit becomes visible only at high N. That is why the sweeps in §9 cross every technique with several N.

### 7.2 Weight quantisation: E1

**What it is.** Storing model weights in fewer bits than BF16 (16 bits).

| Variant | Format | Method | Memory vs BF16 | Notes |
|---|---|---|---|---|
| **FP8** (W8A8) | 8-bit float weights *and* activations | per-block scaling (official `Qwen/Qwen3-*-FP8`) | ~½ | Native FP8 tensor cores on Blackwell. Usually near-lossless. |
| **AWQ** (W4A16) | 4-bit integer weights, 16-bit activations | protects salient channels using activation statistics (official `Qwen/Qwen3-*-AWQ`) | ~¼ (+ scales) | Fast Marlin kernels. Some accuracy risk. |
| **GPTQ** (W4A16) | 4-bit integer weights | layer-wise second-order error compensation | ~¼ (+ scales) | Phase 3: choose an official or trusted checkpoint, or quantise ourselves with `llm-compressor`. Calibration data must **not** be MATH-500 (contamination); use generic text such as C4 or UltraChat. |

**How we apply it.** Load the quantised checkpoint. vLLM detects the format from its config.

**Implementation.** E1 configurations inherit from the corresponding E3x configuration, preserving the 5,000-task queue, generation settings, time budget and GPU memory budget. Each specifies an official quantised checkpoint at a pinned Hugging Face revision; the KV cache stays BF16 (`kv_cache_dtype: auto`).

| Model | FP8 | AWQ |
|---|---|---|
| Qwen3-8B | `configs/E1_qwen3-8b_fp8.yaml` | `configs/E1_qwen3-8b_awq.yaml` |
| Qwen3-14B | `configs/E1_qwen3-14b_fp8.yaml` | `configs/E1_qwen3-14b_awq.yaml` |

*Checked in the E1 runs (2026-11-30 to 2026-12-01):* FP8 weights run with DeepGEMM (`VLLM_USE_DEEP_GEMM: 1` in the FP8 configs) and AWQ with vLLM's default kernel selection; FP8 needs the CUDA compiler set-up in `cluster/EDEN.md`. GPTQ was not run in Phase 2; it follows in Phase 3, after choosing a checkpoint and checking its calibration data.

**Weight sizes (approximate):**

| | BF16 | FP8 | INT4 |
|---|---|---|---|
| Qwen3-8B | 16 GB | 8–9 GB | 5–6 GB |
| Qwen3-14B | 28–30 GB | 15 GB | 9–10 GB |

*Measured (vLLM start-up logs):* Qwen3-8B 15.3 / 8.9 / 5.7 GiB and Qwen3-14B 27.5 / 15.4 / 9.4 GiB (BF16 / FP8 / AWQ).

**What it changes.** (1) Less memory for weights, hence more room for KV cache, hence higher maximum concurrency. (2) Fewer bytes read per decode step, hence faster decode at low N. (3) Small errors in every layer. Over 5–30k reasoning tokens these can accumulate, causing more wrong steps or longer, looping reasoning.

| Metric | Expected effect |
|---|---|
| Weight memory | ↓ by 2× (FP8) to 4× (INT4) |
| KV capacity, max concurrency | ↑ |
| TPOT at low N | ↓ (faster), if the kernels are efficient |
| Throughput at high N | ? INT4 dequantisation costs compute, which matters once compute-bound |
| Accuracy | ≈ (FP8) to ↓ (INT4), largest on level 4–5 problems |
| Output length | ? may ↑ if the model "struggles" more |
| **S(T)** | ↑ if the speed and concurrency gain outweighs the accuracy loss |

*Measured (one run per setting, [`PROGRESS.md`](PROGRESS.md#quantisation-e1-e2)):* both formats raise S at every N (8B at N = 32: FP8 827 and AWQ 925 against 736 ± 19; 14B at N = 64: 715 and 806 against 502 ± 20), and AWQ decodes 2.2–2.6× faster than BF16 at N = 1.

### 7.3 KV-cache quantisation: E2

**What it is.** Storing the cached keys and values in fewer bits.

**How we apply it in vLLM.** `--kv-cache-dtype fp8` (FP8 E4M3). Without calibrated scales vLLM uses a scale of 1.0, which can cost accuracy. *Checked:* the E2 configs do not ask vLLM to compute KV-cache scales and the BF16 checkpoints carry none, so vLLM uses a scale of 1.0; in the E2 runs it chose FlashInfer attention with the FP8 E4M3 cache (Qwen3-8B server log, `cluster/EDEN.md`).

**Implementation.** E2 sets the existing `server.kv_cache_dtype` key. The configs inherit from E3x and change only the experiment name and the KV-cache dtype; the BF16 checkpoint, generation settings, benchmark and budgets stay the same.

| Model | Configuration |
|---|---|
| Qwen3-8B | `configs/E2_qwen3-8b_fp8.yaml` |
| Qwen3-14B | `configs/E2_qwen3-14b_fp8.yaml` |

**Deviation from the proposal.** The proposal mentions 2-bit and 4-bit KV (KIVI, KVQuant). vLLM 0.33.0 implements neither method and has no 2-bit KV cache; its 3- and 4-bit cache formats were not tested in Phase 2. The options were:

- (a) FP8 KV only (same serving stack, fair comparison), with 2/4-bit discussed as related work; or
- (b) an additional small side experiment with HF Transformers' quantised KV cache (2/4-bit, `QuantizedCache`). It cannot be compared on throughput with vLLM, only on accuracy.

Phase 2 used (a); KIVI and KVQuant are discussed as related work in the report.

**What it changes.** KV memory per token halves, so about **2× more tokens** fit and roughly 2× more concurrent long sequences. Attention reads fewer bytes, but there is a small (de)quantisation overhead. Attention scores get slightly noisier, and this noise accumulates over long contexts.

| Metric | Expected effect |
|---|---|
| KV capacity (tokens) | ↑ ~2× |
| Preemptions at high N | ↓ |
| Max useful N | ↑ |
| TPOT | ≈ or slightly ↓ / ↑ (bandwidth saving vs. overhead) |
| Accuracy | ≈ to slightly ↓; risk grows with sequence length |
| **S(T)** | ↑ **only where KV memory was the bottleneck** (high N, long outputs); ≈ at low N |

*Measured (one run per setting):* as expected. At N = 1, S changes by at most 2 problems (8B 56 against 54 ± 2, 14B 28 against 30 ± 1); the KV capacity doubles (8B 444k instead of 220–225k tokens), and 8B at N = 128 reaches S = 1,293 against 700 ± 32 in BF16, the highest S of E1 and E2.

### 7.4 Speculative decoding and MTP: E4

**What it is.** A cheap *drafter* proposes k tokens. The target model checks all k in **one** forward pass and accepts the longest correct prefix, plus one token of its own. A rejection-sampling rule makes the output distribution **identical** to normal sampling, so accuracy is unchanged in theory.

| Variant | Drafter | Applies to |
|---|---|---|
| **Draft model** | small model with the same tokenizer: `Qwen/Qwen3-0.6B` or `Qwen3-1.7B` | Qwen3-8B, Qwen3-14B |
| **MTP** | extra prediction heads built into the model | Qwen3.5-9B |
| **EAGLE-3** (Phase 3) | separate head with one layer that reads the target's hidden states | Qwen3-8B |
| n-gram / prompt lookup (not run) | copies spans from the context; no model | any; cheap, and maths reasoning repeats expressions |

**How we apply it.** `--speculative-config '{"method": ..., "model": ..., "num_speculative_tokens": k}'` with k ∈ {3, 5, 7}. *Checked:* vLLM 0.33.0 supports draft-model speculation in its V1 engine (`method: draft_model`) and Qwen3.5's MTP (`method: qwen3_next_mtp`); the pinned Qwen3.5-9B has one MTP layer, so k > 1 reuses it recursively and acceptance drops as k grows.

**Implementation.** The config key `server.speculative` is passed unchanged to vLLM as `--speculative-config` (`technique_args` in `src/llm_inference/server.py`); a missing or `null` key turns speculation off. Runs with it get a `speculative` block in `summary.json`: acceptance rate (accepted ÷ drafted tokens) and mean acceptance length (tokens per target forward pass), from the growth of vLLM's spec-decode counters during the hour.

| Model | Config | Drafter | k |
|---|---|---|---|
| Qwen3-8B | `configs/E4_qwen3-8b_draft.yaml` (inherits `E3x_qwen3-8b.yaml`) | `Qwen/Qwen3-0.6B`, pinned revision | 5; sweep {3, 5, 7} with `--grid` |
| Qwen3.5-9B | `configs/E4_qwen3.5-9b_mtp.yaml` (inherits `B0_qwen3.5-9b.yaml`, adds the 5,000-task queue) | own MTP layer, `method: qwen3_next_mtp` | 2; sweep {1, 2, 3, 5, 7} (§13, 2026-11-29 and 2026-12-07) |
| Qwen3-8B (Phase 3) | `configs/E4_qwen3-8b_eagle3.yaml` (inherits `E3x_qwen3-8b.yaml`) | `RedHatAI/Qwen3-8B-speculator.eagle3`, pinned revision, `method: eagle3` | 3; 2 and 5 at N = 32 (§13, 2026-12-22 and 2026-12-26) |
| Qwen3.5-9B (Phase 3) | `configs/E4_qwen3.5-9b_draft.yaml` (inherits `E3x_qwen3.5-9b.yaml`) | `Qwen/Qwen3.5-0.8B`, pinned revision, `method: draft_model` | not run: vLLM 0.33.0 does not accept this drafter (§13, 2026-12-26) |

*Checked (2026-11-29):* the pinned Qwen3.5-9B has **one** MTP layer, and its model card gives `{"method": "qwen3_next_mtp", "num_speculative_tokens": 2}` for vLLM, so k ∈ {3, 5, 7} would mostly reuse one layer; we first used k ∈ {1, 2, 3} and added k = 5 and 7 on 2026-12-07, because the best result lay at the edge of the grid (§13). In vLLM 0.33 the rejection sampler applies presence/repetition penalties, so Qwen3.5's `presence_penalty: 1.5` does not switch speculation off. *Checked in the E4 runs:* vLLM 0.33 accepts `method: draft_model` with a `revision`, and the spec-decode counters reach `timeseries.csv` (acceptance rate and length in every E4 `summary.json`).

**Drafter memory.** Qwen3-0.6B has 28 layers against 36 in Qwen3-8B, with the same 8 KV heads × 128 dims, so its KV cache per token is 78 % of the target's. Both share the 48 GB budget, so with the drafter the KV cache holds about **55 %** of the tokens of a run without it (about 120k instead of 220k; *measured:* 119–121k tokens, 54 %). The KV cache then fills at about N ≈ 18 instead of N\* = 32: at N = 32 a loss can come from memory, not only from compute. Report `kv_cache_tokens` and preemptions next to S for every N. MTP adds one layer to a model whose KV cache is already about 4× smaller per token (§2.3), so it costs little memory. The EAGLE-3 head has one layer with the same KV heads, so its KV cache per token is 3 % of the target's (*measured:* 195–200k tokens, 87–89 % of a run without it).

**Why it works.** At low N the GPU is bandwidth-bound and has idle compute. Verifying k tokens costs about the same as generating 1. With acceptance rate α, one target pass yields on average 1 + α + α² + … + α^k tokens.

**Why the gain shrinks with N.** At high N the GPU is already compute-busy, so verifying k extra tokens per sequence is no longer free. The drafter and its KV cache also take memory away from the batch.

| Metric | Expected effect |
|---|---|
| TPOT, per-task latency | ↓ at low N (typically 1.5–2.5×); ≈ or ↑ at high N |
| Throughput | ↑ at low N, ≈ or ↓ at high N |
| Acceptance rate | depends on drafter quality; MTP usually higher than a small draft model |
| Memory | ↑ (draft model weights and KV); MTP adds little |
| Accuracy | ≈ (distribution preserved) |
| **S(T)** | ↑ at low N; the benefit shrinks with N (**H3**) |

### 7.5 CPU offloading: E5

**What it is.** Keeping part of the model in CPU RAM instead of GPU memory.

**How we apply it.** `--cpu-offload-gb X`: X GB of weights live in CPU RAM and are **streamed over PCIe at every forward pass**. Per the proposal, X = the memory 4-bit quantisation would free, about 75% of BF16 weights: **X ≈ 12 GB for 8B and ≈ 22 GB for 14B**. Slurm `--mem=128G`.

**Implementation.** The config key `server.cpu_offload_gb` becomes `--cpu-offload-gb` (`technique_args` in `src/llm_inference/server.py`); a missing or `null` key turns offloading off. Runs with it get an `offload` block in `summary.json`: peak RAM of the vLLM process and mean PCIe RX/TX in GiB/s (NVML, sampled every second).

| Model | Config | Offloaded | KV cache at 48 GB (from the B0 logs → expected) |
|---|---|---|---|
| Qwen3-8B | `configs/E5_qwen3-8b.yaml` (inherits `E3x_qwen3-8b.yaml`) | 12 GB | 30.6 GiB, 220k tokens → about 42 GiB, 300k tokens |
| Qwen3-14B | `configs/E5_qwen3-14b.yaml` (inherits `E3x_qwen3-14b.yaml`) | 22 GB | 18 GiB, 118k tokens → about 38 GiB, 250k tokens |

*Measured (every E5 run):* 42.94 GiB, 312,688 tokens for Qwen3-8B (1.4×) and 40.34 GiB, 264,384 tokens for Qwen3-14B (2.2×).

The jobs need 128 GB of host RAM instead of 64 GB: `SBATCH_MEM_PER_NODE=128G cluster/submit.sh ...` (an environment variable overrides the `#SBATCH --mem` line of `run.sbatch`). With more KV room the best N can move up, so the grid was extended to N ∈ {1, 32, 64, 128, 256} for both models (§13, 2026-11-29 and 2026-12-07); the E3x runs at every N are the references.

KV-cache offloading (via LMCache or vLLM's offloading connector) was not run; E5 offloads model weights only.

**Cost estimate.** At about 50 GB/s (PCIe Gen5, verified), streaming 12 GB takes about **0.25 s per decode step**, so at N = 1 that is about 4 tokens/s. Very slow. *Measured:* about 40 GiB/s at N = 1, and 2.7 tok/s for Qwen3-8B and 1.5 tok/s for Qwen3-14B at N = 1.

**When it can pay off.** The transfer cost per step is **fixed, independent of batch size**. With a large batch it is shared by many sequences (the FlexGen insight). So offloading makes sense only (a) when the model would not fit otherwise, and (b) with high concurrency.

**When it is pointless.** When everything fits in VRAM and memory is not binding. Then it only adds PCIe time (**H2**).

**What we test.**
1. **Under the 48 GB budget:** the model fits, but offloading X GB turns that memory into KV cache, allowing higher N. Does the larger batch outweigh the PCIe cost? For example, 14B with 22 GB offloaded has about as much KV room as the INT4 model. This is a direct comparison of offloading and quantisation.
2. **Under the 24 GB check (§7.6):** 14B BF16 does not fit without offloading, so offloading is the only way to run the unquantised model at all.

| Metric | Expected effect |
|---|---|
| GPU weight memory | ↓ by X GB, so KV capacity ↑ |
| TPOT | ↑↑ (much slower), especially at low N |
| Throughput | ↓↓ at low N; the gap narrows at high N |
| Host RAM, PCIe | ↑ (record both) |
| Accuracy | ≈ (exact computation) |
| **S(T)** | ↓ when the model fits anyway; can win only under a memory cap at high N |

### 7.6 GPU memory budget: fixed at 48 GB, with sensitivity checks E7

**What it is.** vLLM may use at most `gpu_memory_utilization × 96 GB` for weights, activations and KV cache. All main experiments use **0.50 = 48 GB**.

**Why 48 GB.**
- With 96 GB, memory is rarely binding at realistic N, so the memory-saving techniques look useless. The project title says *resource-constrained hardware*.
- At 48 GB the KV cache fills **inside** our concurrency range (N = 1–256). The H2 peak and the benefits of quantisation and offloading all become measurable.
- Every model still runs in BF16, so B0 and B1 exist for all models.
- 48 GB is a common card size (RTX 6000 Ada, RTX A6000, L40S), and it is the figure our Phase 1 report used.

**Expected KV room within 48 GB** (assuming about 2.5 GB activation workspace; Stage 1 and the vLLM startup logs give the real numbers):

| Model | Weights | Weight memory | KV room | KV capacity (BF16 KV) | ≈ concurrent 5k-token answers | with FP8 KV |
|---|---|---|---|---|---|---|
| Qwen3-8B | BF16 | ~16 GB | ~29 GB | ~200k tokens | ~40 | ~80 |
| Qwen3-8B | FP8 | ~8.5 GB | ~37 GB | ~250k tokens | ~50 | ~100 |
| Qwen3-8B | INT4 | ~5.5 GB | ~40 GB | ~270k tokens | ~55 | ~110 |
| Qwen3-14B | BF16 | ~29 GB | ~16.5 GB | ~100k tokens | ~20 | ~40 |
| Qwen3-14B | FP8 | ~15 GB | ~30 GB | ~185k tokens | ~37 | ~75 |
| Qwen3-14B | INT4 | ~9.5 GB | ~36 GB | ~220k tokens | ~44 | ~90 |

*Measured (BF16, from the vLLM start-up log of every run; the value varies by about ±2 % between server starts):*

| Model | Weight memory | KV cache | KV capacity | max. concurrency at full 40,960-token length |
|---|---|---|---|---|
| Qwen3-8B | 15.3 GiB | 30.3–30.9 GiB | 220,736–224,624 tokens | 5.4–5.5 |
| Qwen3-14B | 27.5 GiB | 17.7–18.3 GiB | 115,904–119,664 tokens | 2.8–2.9 |

These match the estimate above (~200k and ~100k tokens) within about 20 %.

For 14B, INT4 roughly **doubles** the number of concurrent answers. That is exactly the effect H1 predicts, and it would be invisible at 96 GB.

**Limitation.** The cap limits memory *capacity* only. Bandwidth (~1.8 TB/s) and compute remain those of the Blackwell card, so absolute speeds are higher than on a real 48 GB GPU. We describe the setting as *"a 48 GB memory budget on an NVIDIA RTX PRO 6000 Blackwell Server Edition"*, not as a simulation of another GPU.

**Sensitivity checks (E7).** These are small and show how the conclusions depend on memory:

| ID | Budget | What runs | Question |
|---|---|---|---|
| E7a | 86 GB (`0.90`) | B1 and the best E6 cell, both main models | How much do the conclusions change when memory is plentiful? |
| E7b | 24 GB (`0.25`) | Qwen3-14B: AWQ INT4 vs. BF16 + offloading (≥ 14 GB offloaded), N ∈ {1, best} | When the model does not fit: quantise or offload? |

| Part | Config | Inherits | N |
|---|---|---|---|
| E7a, AWQ + FP8 KV | `configs/E7_qwen3-8b_86gb_awq_fp8kv.yaml`, `configs/E7_qwen3-14b_86gb_awq_fp8kv.yaml` | `E6_qwen3-<size>_awq_fp8kv.yaml` | 64, 128, 256 |
| E7a, FP8 + FP8 KV | `configs/E7_qwen3-8b_86gb_fp8_fp8kv.yaml` | `E6_qwen3-8b_fp8_fp8kv.yaml` | 64, 128, 256 |
| E7b, AWQ | `configs/E7_qwen3-14b_24gb_awq.yaml` | `E1_qwen3-14b_awq.yaml` | 1, 8, 16, 32, 64, 128 |
| E7b, offloading | `configs/E7_qwen3-14b_24gb_offload.yaml` (14 GB offloaded) | `E5_qwen3-14b.yaml` | 1, 8, 16, 32, 64, 128 |

The 48 GB references come from E6 (E7a), E1 and E5 (E7b). B1 at 86 GB comes from the E3 runs at that budget (§9 timeline). Reasons for these settings: §13, 2026-12-22, 2026-12-26 and 2026-12-29.

Status: the 48 GB budget is used by every Phase-2 run (a change from the proposal, which used the full card; documented in the Phase 2 report). E7: `scripts/plot_e7.py` → `figures/e7/`.

### 7.7 Out of scope

Context compaction (LLMLingua, observation masking, ACON). MATH-500 tasks are independent, so there is no growing history to compact. It is covered as related work only.

---

## 8. Combining techniques

Techniques act on different resources, so some combine well and some conflict.

| Technique | Main resource it saves | Main resource it costs |
|---|---|---|
| Concurrency | GPU idle time (bandwidth) | KV memory, per-task latency |
| Weight quantisation | weight memory, bandwidth | accuracy (small), dequantisation compute |
| KV quantisation | KV memory | accuracy (small), small compute |
| Speculative decoding | sequential decode steps | compute, some memory |
| CPU offloading | GPU memory | PCIe time |

### 8.1 Combination matrix

| Combination | Verdict | Why |
|---|---|---|
| **Weight quant + concurrency** | Strong synergy, core combination | Freed weight memory becomes KV cache, which allows higher N and more throughput. |
| **KV quant + concurrency** | Strong synergy | About 2× more sequences fit; matters exactly when N is limited by KV memory. |
| **Weight quant + KV quant** (+ concurrency) | Synergy (H1); accuracy errors may compound | They save *different* memory (fixed vs. growing). Together they free the most memory (QServe W4A8KV4). The joint accuracy loss must be measured, not assumed additive. |
| **Speculative decoding + low N** | Synergy | Uses idle compute when bandwidth-bound. |
| **Speculative decoding + high N** | Conflict | Compute is already busy and the drafter takes memory from the batch (H3). Combine only at low or moderate N. |
| **Speculative decoding + weight quant** | Plausible synergy | A cheaper target makes verification cheaper. Acceptance may change slightly, because the drafter was not trained against the quantised target. |
| **Speculative decoding + KV quant** | Neutral to positive | Long-context speculation benefits from a smaller KV cache (MagicDec idea). |
| **Offloading + weight quant** | Mostly substitutes | Both solve "the model does not fit". Compare them head to head: *quantise or offload?* Combine only if INT4 alone still does not fit. |
| **Offloading + high concurrency** | Required synergy | The fixed PCIe cost per step is shared across the batch. Without high N, offloading is not viable. |
| **Offloading + speculative decoding** | Interesting synergy (hypothesis) | Speculation reduces the number of target forward passes per token, and with them the number of weight transfers. Not planned: E5 is complete (§13, 2026-12-09). |

### 8.2 Joint configurations (E6)

E6 is a full factorial grid for Qwen3-8B and Qwen3-14B: weights {BF16, FP8, AWQ} × KV cache {BF16, FP8} × speculation {off, Qwen3-0.6B draft with k = 3} at N ∈ {8, 64}, 3 repeats per cell (§13, 2026-12-19). It replaces J1 (best weight quantisation + FP8 KV + best N) and also answers its question: is the gain of the combination larger than the sum of the single gains (H1)? Cells measured earlier are reused: B0/E3x (BF16), E1 (FP8, AWQ weights), E2 (FP8 KV) and, for 8B, E4 (BF16 + draft, k = 3; repeats 1 and 2 added). The new cells are `configs/E6_*.yaml`: 7 for 8B and 8 for 14B.

*Status (2026-12-26):* done, 48 cells with 3 runs each (144 runs, 94 of them new). Table and charts: `scripts/plot_e6.py` → `figures/e6/`.

*Out of scope (§13, 2026-12-26):* J2 (Qwen3.5-9B with MTP + FP8 KV at its best N) and J3 (Qwen3-14B: INT4 + FP8 KV vs. BF16 + offloading + FP8 KV, at 48 GB), planned on 2026-12-09, were not run and are no longer part of E6. If they are run later, they get their own experiment ID.

---

## 9. Experiment stages and run matrix

One "run" is 1 h of budget plus about 15–30 min of loading and shutdown, so about **1.5 GPU-hours**. Calibration runs have no budget limit. *Measured:* the 154 runs of Phase 2 took 179 GPU-hours including server start-up, about 1.2 per run.

**Status (2026-12-09):**

| Stage | State |
|---|---|
| 0 Infrastructure | done: environment, task order, runner, scorer, sampler, Slurm scripts, tests |
| 1 Calibration | not run as a separate stage, because of time (§13). Its outputs came from the real runs instead: KV capacity from the start-up logs (§7.6); truncation rate and parse errors from the scored runs (one parse error in the 81 B0/E3x runs, Qwen3.5-9B); and the accuracy ceiling from the early E3 runs that finished all 500 tasks: about 96 % for 8B and 97 % for 14B (§5.3). |
| 2 Baselines | B0 done for all three models (3 repeats: S = 54.0 ± 2.0, 30.0 ± 1.0 and 24.3 ± 1.5, scorer version 2). Qwen3.5-9B: the first run looped with the Qwen3 sampling settings and is not reported (§13 2026-11-29) |
| 3 Sweeps | E3 done with 3 repeats at every N for all three models (72 runs; N\* = 32 for 8B, 128 for 14B with a plateau at 32–128, 64 for Qwen3.5-9B); its runs at N\* are B1. E1 (FP8, AWQ) and E2 done once per setting (18 runs). E4 and E5 done on extended grids with 3 repeats of the best setting and of the settings that were best before the extension (39 and 16 runs). Phase 3: E1/E2 repeats and extended grids, GPTQ |
| 4 | E7: 26 runs done; the rest: [`PROGRESS.md`](PROGRESS.md), section 6 |
| 5 | E6 done on 2026-12-26: the factorial grid of §8.2, 144 runs in 48 cells; J2 and J3 are out of scope (§13, 2026-12-26) |

### Stage 0: infrastructure (no results yet)

| Step | Output | Done when |
|---|---|---|
| Environment with uv, vLLM pinned; `cluster/env.sh` | `pyproject.toml`, `uv.lock` | `uv sync` works on Eden |
| Models downloaded to scratch | `HF_HOME` populated | all checkpoints load |
| Task order generated | `data/math500_order.json` | prefix balance table printed and checked |
| Runner, scorer and metrics sampler | `src/…` | unit tests pass (scorer edge cases) |
| W&B: team and project created; internet check from a compute node; online/offline mode chosen (§10.1) | `.env` on each machine; standard dashboard | a smoke-test run appears in W&B with all panels |
| Smoke test | dev subset, 15 min, N = 4 | statuses, metrics and files all present |

### Stage 1: calibration (untimed)

For each model: all 500 tasks, BF16, **N = 64, no time limit, `0.90` memory** (only to finish faster; memory does not change the outputs), 1 repeat.

| Output | Used for |
|---|---|
| Accuracy ceiling per model, per level and subject | §5.3 reference |
| Output-length distribution | confirms `max_tokens` (truncation under 2%) and the KV-demand estimate |
| Parse-error rate | must be about 0, otherwise fix the prompt or extractor *before* Stage 2 |
| Single-stream speed (separate 10-task run at N = 1) | predicts how many tasks B0 finishes |
| KV capacity at 48 GB (start the server at `0.50` and read the log) | confirms the §7.6 table and the N at which memory becomes binding; adjust the N grid if needed |

**Gate:** the team reviews the numbers and freezes §3. After this point §3 changes only via §13.

### Stage 2: baselines

| ID | Models | Config | Repeats | Runs |
|---|---|---|---|---|
| B0 | 8B, 14B, 3.5-9B | §5.1 | 3 | 9 |

### Stage 3: single-factor sweeps

The grid for N is chosen so that each technique is tested where it should matter.

| Exp | Factor levels | Crossed with | Models | Runs (1 repeat) |
|---|---|---|---|---|
| **E3** concurrency (`E3x` on the 5,000-task queue) | N ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256} | n/a | 8B, 14B, 3.5-9B | 24 (done with 3 repeats each: 72 runs, plus B0 at N = 1) |
| **E1** weight quant | FP8, AWQ, GPTQ | N ∈ {1, N\*, 4·N\*} | 8B, 14B | 18 (FP8 and AWQ done: 12 runs; GPTQ in Phase 3) |
| **E2** KV quant | FP8 KV | N ∈ {1, N\*, 4·N\*} | 8B, 14B | 6 (done) |
| **E4** speculative | draft (Qwen3-0.6B) k ∈ {3, 5, 7}; MTP k ∈ {1, 2, 3, 5, 7} (§13) | N ∈ {1, 8, 32}; extended to 64 (§13, 2026-12-07) | 8B (draft); 3.5-9B (MTP) | 18 (done on the extended grid: 32 runs, one more at N = 128 and 6 repeats, 39 in total) |
| **E5** offloading | X per §7.5 | N ∈ {1, N\*, 4·N\*}; extended to {1, 32, 64, 128, 256} (§13, 2026-12-07) | 8B, 14B | 6 (done on the extended grid: 10 runs and 6 repeats, 16 in total) |

N\* is the best N from E3, per model. E3 runs first.

After the sweep: **3 repeats** of the best 1–2 settings per experiment, plus B1.

### Stage 4: memory sensitivity checks (E7)

E7a (86 GB) and E7b (24 GB) from §7.6. Run them after Stage 5, because E7a needs the best E6 cell.

### Stage 5: joint configurations (E6)

The factorial grid from §8.2, 3 repeats per cell (done 2026-12-26).

### Stage 6: analysis and report

Plots and tables (§11), error analysis, final recommendations (deliverable D3).

### Budget overview

| Stage | Runs | ≈ GPU-hours |
|---|---|---|
| 1 Calibration | 3 + 3 short | ~6 |
| 2 Baselines | 9 | ~14 |
| 3 Sweeps (1 repeat) | ~64 | ~96 |
| 3 Repeats of best settings | ~20 | ~30 |
| 5 Joint | ~9 | ~14 |
| 4 Memory sensitivity (E7a: 2 configs × 2 models × 3 repeats; E7b: ~6 runs) | ~18 | ~27 |
| **Total** | | **~190** |

The `student` partition is shared. If the budget is too large, cut in this order: GPTQ (keep AWQ), k = 7, N = 2 and N = 128, E7b, and E7a repeats (keep 1). **Never cut repeats of reported key configurations at 48 GB.**

### Timeline (from the proposal, adjusted on 2026-12-09 as in the Phase 2 report)

| Period | Stage | Owner(s) |
|---|---|---|
| 26 Nov – 8 Dec (done) | Stage 0; B0 and the concurrency sweep (81 runs) | Bokhan |
| 26 Nov – 8 Dec (done) | E1 and E2 (18 runs) | Frydrysiak |
| 26 Nov – 8 Dec (done) | E4 and E5 on extended grids (55 runs) | Pergała |
| 26 Nov – 8 Dec (done) | scorer audit and re-scoring, exploratory and error analysis, Phase 2 report | Kukla |
| 14–18 Dec | E1 and E2: three repeats, extended grids; GPTQ checkpoint | Frydrysiak |
| 14–18 Dec | E4: Qwen3.5-0.8B draft test; EAGLE-3 head for Qwen3-8B | Pergała |
| 14–18 Dec | E3 at 86 GB for E7 | Bokhan |
| 14–23 Dec | analysis of E1–E5; choice of the joint configurations | Kukla |
| 19–26 Dec (done) | E6 factorial grid with 3 repeats per cell (94 new runs) | Bokhan |
| 3–9 Jan | E7 memory sensitivity (86 GB, 24 GB) | Pergała |
| 3–9 Jan | error analysis across all experiments | Kukla |
| 10–13 Jan | final report; presentation video; README and reproducibility | Kukla; Frydrysiak; Bokhan |

The team agreed on these owners; changes in Phase 3 are recorded in §13.

---

## 10. What every run must save

```
results/<experiment>/<run_id>/            # run_id = <date>_<model>_<config-hash>_r<repeat>
├── config.yaml          # full resolved config (model, revision, all flags, N, T, seeds)
├── meta.json            # git commit, vLLM/torch/CUDA/driver versions, GPU, node, Slurm job id, start time
├── tasks.jsonl          # one line per task: id, level, subject, status, start/first-token/end time,
│                        #   prompt/completion tokens, extracted answer, correct
├── timeseries.csv       # 1 s samples: KV usage, running, waiting, preemptions, GPU mem/util/power, PCIe, host RAM
├── server.log           # vLLM log (KV capacity, warnings)
└── summary.json         # all §6 metrics computed from the above
```

The raw model outputs (full reasoning text) are written to `OUTPUT_DIR` on Eden. For finished runs they are also committed, gzipped, as `outputs.jsonl.gz` in the run folder, so the team can read them (§13, 2026-11-28). `server.log` stays on Eden (large, contains personal paths); its key numbers (KV capacity, weight memory) are copied into `summary.json`. Everything else above is small and is committed.

### 10.1 Live monitoring with Weights & Biases

**Tool: Weights & Biases (W&B).** It was chosen over Prometheus + Grafana (too much self-hosting on a shared cluster without root), MLflow/Aim (self-hosted, weaker live view) and TensorBoard (poor for comparing many runs). W&B gives live charts, side-by-side run comparison, team sharing (one W&B team for the project) and automatic GPU system stats.

**Principle:** local files (§10) are the **source of truth**. W&B is a live mirror. A W&B failure must never stop or slow a run: wrap every W&B call so errors are logged and ignored.

**What the runner logs:**

| When | What | W&B key |
|---|---|---|
| Run start | full resolved `config.yaml` and `meta.json` | `wandb.config` |
| Every 5 s | correct so far (S(t)), finished, accuracy so far, counts per status | `score/*`, `status/*` |
| Every 5 s | output throughput (tok/s, sliding 30 s window) | `perf/throughput` |
| Every 5 s | scraped from vLLM `/metrics`: KV usage %, running, waiting, preemptions (delta), spec-decode accepted/drafted | `vllm/*` |
| Every 5 s | host RAM of vLLM (RSS), PCIe RX/TX (NVML) | `sys/*` |
| Automatic | GPU utilisation, memory, power, temperature | W&B system metrics |
| Run end | `summary.json` metrics as run summary; `tasks.jsonl` as a W&B Table (without full reasoning text); `server.log` as a file | `summary`, `tasks`, files |

The x-axis is **budget time in seconds since t = 0** (`wandb.define_metric("*", step_metric="t")`), so curves from different runs line up.

**Run organisation:**

| W&B field | Value | Purpose |
|---|---|---|
| project | `$WANDB_PROJECT` (one for the whole study) | |
| entity | `$WANDB_ENTITY` (team) | team sharing |
| job_type | experiment id: `calib`, `B0`, `E1` … `E7` | filter by stage |
| group | config hash, without the repeat id | the 3 repeats are shown together, as mean ± spread |
| name | `run_id` (§10) | same as the local results folder |
| tags | model, weight quant, KV dtype, N, spec, offload, budget GB | quick filters |

**Standard dashboard (one W&B report, shared by the team):**
1. S(t): correct answers over time
2. KV usage % and preemptions over time (where memory runs out)
3. Running / waiting requests vs. the target N
4. Throughput and GPU utilisation
5. Status breakdown (catches parse or prompt bugs in the first minutes)
6. Acceptance rate (E4 only)

**Connectivity.** Compute nodes may have no internet. Stage 0 checks this once from inside a job: `curl -sI https://api.wandb.ai`. *Checked 2026-11-26: the stud nodes have internet access.*
- Internet available: `WANDB_MODE=online`, live in the browser.
- No internet: `WANDB_MODE=offline`, with the W&B directory on scratch, and `wandb sync <dir>` from the login node after the run (or periodically during it, from the login node). Live viewing then falls back to the vLLM server log (`tail -f`) and `nvitop` on the node.

**Overhead rule.** The same monitoring configuration (5 s interval) is used for **every** run, including baselines, so any overhead is identical everywhere. Profilers (PyTorch profiler via `VLLM_TORCH_PROFILER_DIR`, Nsight Systems) run **only** in separate, short, unscored diagnostic runs.

**Secrets.** `WANDB_API_KEY` is set only in `.env` (gitignored) or by `wandb login` on each machine. It is never written in configs, code or Slurm scripts.

---

## 11. Analysis and statistics

- **Report** the mean ± standard deviation over 3 repeats, plus min–max.
- **Paired comparisons.** All configurations see the same tasks in the same order. For accuracy differences on the common prefix, use **McNemar's test** per repeat, or a paired bootstrap over tasks.
- **Main plots:**
  1. S(t) curves (correct answers vs. time) per configuration
  2. S(T) vs. N per technique (the H2 peak)
  3. TPOT vs. N with and without speculation (H3)
  4. Pareto frontier: S(T) vs. weight + KV memory
  5. KV usage and preemptions over time (explains the slowdowns)
  6. Accuracy by level per quantisation variant
  7. Failure-status breakdown per configuration
- **Do not compare across nodes or vLLM versions.** If one changes, re-run the affected baselines.

---

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Queue on `student` is slow | Submit early; use the S(t) curve to analyse shorter runs during development; prioritise per §9 cut order |
| KV cache not under pressure even at 48 GB (answers shorter than expected) | Stage 1 reveals it; then extend N to 128 or lower the budget (decide before Stage 2, never mid-study) |
| W&B unreachable or failing during a run | Local files are the source of truth; W&B calls never raise; offline mode plus `wandb sync` |
| Reviewers question the 48 GB cap | Justified in §7.6; the limitation is stated; E7a shows results at 86 GB |
| B0 at N = 1 finishes very few tasks, so it is noisy | 3 repeats; use the common-prefix accuracy; rely on B1 for technique comparisons |
| Answer parsing errors | `math-verify`, unit tests, check the parse-error rate in Stage 1 |
| Repetition loops reaching `max_tokens` | Qwen sampling settings; track the `truncated` rate per configuration |
| vLLM feature missing (draft spec in V1, FP8 KV on Blackwell, Qwen3.5 MTP) | all three worked in vLLM 0.33.0 (E2, E4); FP8 weights needed a CUDA compiler fix (`cluster/EDEN.md`). Fallbacks (n-gram, EAGLE, Transformers side experiment) were not needed |
| Software drift | Pin vLLM, models and dataset revisions; record versions in `meta.json` |
| Two nodes differ | Verify in Stage 0; otherwise fix one node for all comparisons |

---

## 13. Decision log

| Date | Decision | By |
|---|---|---|
| 2026-11-26 | Plan v1 drafted | team |
| | Thinking mode ON (§3.3) | adopted: every run |
| | All 500 tasks, stratified order seed 2026 (§4) | adopted; extended to 5,000 tasks on 2026-11-29 |
| | Add B1 strong baseline (§5.2) | adopted: the E3 runs at N\* |
| | KV quant: FP8 only vs. extra 2/4-bit side experiment (§7.3) | FP8 only in Phase 2; 2/4-bit as related work |
| | Main GPU memory budget 48 GB (`0.50`) for all main runs; calibration at `0.90`; sensitivity checks at 86 GB / 24 GB (§7.6) | adopted: every Phase-2 run at 48 GB; E7 in Phase 3 |
| | Extend concurrency grid to 64/128 (§7.1) | adopted; extended to 256 on 2026-12-04 |
| 2026-11-26 | Live monitoring with W&B; local files remain the source of truth (§10.1) | team |
| 2026-11-27 | FlashInfer sampler disabled (`VLLM_USE_FLASHINFER_SAMPLER=0`): its kernels are unavailable on Eden. Sampling parameters unchanged; same for all runs | Bokhan |
| 2026-11-27 | Ceiling found: 8B at N = 32 finishes all 500 tasks in ~42 min. Added an extended 5,000-task queue (`data/math5000_order.json`: MATH-500 order unchanged in positions 0–499, then the other 4,500 MATH test problems, stratified). Runs that never pass task 500 are identical on both queues; saturated configurations re-run as `E3x`. Until decided, compare fast configs also by S(1800) and time to finish | adopted 2026-11-29 |
| 2026-11-28 | Generated CoTs of finished runs are committed gzipped next to the results (`results/<exp>/<run_id>/outputs.jsonl.gz`) so the whole team can read them; `server.log` stays on Eden. E3x CoTs only while the repo is private (they restate the non-redistributed extra problems); this restriction was replaced on 2026-12-08 | Bokhan |
| 2026-11-28 | Stage 1 calibration not run as a separate stage (time). KV capacity, truncation and parse-error rates and the accuracy ceiling are taken from the B0/E3 runs instead (§7.6, §9 status) | team |
| 2026-11-28 | Nodes verified identical (GPU, driver 615.71.09, CUDA 13.4, PCIe Gen5); jobs may run on either stud-2 or stud-3 (§3.1) | Bokhan |
| 2026-11-28 | Saturated runs (no task left `not_started`) compared by S(1800) and time to finish all 500 until their E3x result exists (§6.1) | superseded 2026-11-29 (E3x results exist) |
| 2026-11-28 | Scorer version 2 (§3.6): adjacent `\boxed{}` form one list answer; math-verify without timeout on Windows. All 20 B0/E3 runs re-scored from their saved outputs with `scripts/rescore.py`: +34 correct answers in total (+0 to +4 per run), none lost, no other status changed. Queued runs are re-scored the same way after copying | team (Kukla) |
| 2026-11-29 | Scorer version 2 merged into `main`; every reported run (B0, E3, E3x) re-scored with `scripts/rescore.py`: +33 correct answers against version 1 (B0 +0 to +1 per repeat, E3x +0 to +5 per run), none lost. N\* unchanged (8B: 725 → 729 at N = 32; 14B: 519 → 522 at N = 64). `scripts/latex_tables.py` follows the run selection of `scripts/plot_results.py` | Bokhan |
| 2026-11-29 | The 5,000-task queue (`data/math5000_order.json`) is the queue for all scored runs from now on. All reported runs count as 5,000-task runs. The first 500 tasks of the 5,000-task queue are the 500-task queue with the same seeds, so a run on the 500-task queue that still had unstarted tasks when the hour ended is identical to a 5,000-task run. Reported: B0 (N = 1, never past ~60 tasks), E3x (N ≥ 2), and E3 where the 500-task queue was not used up within the hour and no E3x run exists at that N (8B N = 2, 4; 14B N = 2, 4, 8). E3 runs with an E3x run at the same model and N were removed from `results/`. Runs that used up the 500-task queue are never reported (`scripts/plot_results.py` drops them) | Bokhan |
| 2026-11-29 | Sampling settings per model, from each model's card (thinking mode, general tasks). Qwen3.5-9B: temperature 1.0, presence_penalty 1.5 (Qwen3 values unchanged). Reason: first Qwen3.5 B0 run with the Qwen3 values (0.6 / 0) looped endlessly (S = 5, 7 of 12 finished answers truncated at 32,768 tokens, mostly level 1–2). That run is kept as a diagnostic, not reported | team |
| 2026-11-29 | E4/E5 configs: each technique is one optional key under `server:` (`speculative`, `cpu_offload_gb`), translated to its vLLM flag in `server.py`; configs without the key and their hashes are unchanged (§7.4, §7.5). E4 draft: Qwen3-0.6B at a pinned revision; E4 MTP for Qwen3.5-9B on the 5,000-task queue with a 3,000 s start-up timeout | Pergała |
| 2026-11-29 | MTP k ∈ {1, 2, 3} instead of {3, 5, 7}: the pinned Qwen3.5-9B has one MTP layer and its model card uses k = 2 (§7.4); k = 5 and 7 added on 2026-12-07 | team (Pergała) |
| 2026-11-29 | E5 grid: N = 64 for 8B and N = 128 for 14B in addition to {1, N\*, 4·N\*}, because offloading enlarges the KV cache (8B about 1.4×, 14B about 2.1×) and can move the best N; 14B at N = 256 needs one E3x run as its reference (§7.5) | team (Pergała) |
| 2026-11-29 | E1 FP8/AWQ and E2 FP8 KV-cache configurations prepared for Qwen3-8B and Qwen3-14B. All inherit the existing E3x protocol. Added configuration and server-command unit tests. GPU validation and the FP8 KV-cache scale followed with the runs of 2026-11-30 to 2026-12-01 (entry of 2026-12-04; scale 1.0, §7.3); GPTQ moves to Phase 3. | Frydrysiak |
| 2026-11-30 | Qwen3.5-9B concurrency sweep (`configs/E3x_qwen3.5-9b.yaml`) uses `server.health_timeout_s: 3000` instead of 1,800 s: its vLLM start-up took 1,360–1,560 s in B0. Start-up is outside the 1-hour budget, so results stay comparable. Result: N\* = 64, S = 892 (1 repeat) | Bokhan |
| 2026-12-04 | Concurrency sweep extended to N ∈ {2, …, 256} with 3 repeats at every N for all three models, all on the 5,000-task queue (`E3x`). N = 256 is 4·N\* for 14B and the reference for E1, E2 and E5 at that N; for 8B and Qwen3.5-9B it shows what happens past the KV-cache limit. Repeats use the same config hash as repeat 0 (only `run.repeat` changes) | Bokhan |
| 2026-12-04 | E1/E2 configs aligned with the validated GPU runs of 2026-11-30 to 2026-12-01: FP8 weights with DeepGEMM (`VLLM_USE_DEEP_GEMM: 1`) and vLLM's default kernel and attention-backend selection, no extra flags; the CUDA compiler fix is in `cluster/EDEN.md`. Every E1/E2 run reproduces its config hash from these configs. GPTQ not run in Phase 2 | Frydrysiak |
| 2026-12-06 | Sweep done (72 runs). The last five E3 runs on the 500-task queue (8B N = 2, 4; 14B N = 2, 4, 8) were removed from `results/`, because every N now has 3 E3x runs; they remain in git history. Best N by mean S: 8B 32 (736 ± 19), 14B 128 (523 ± 29), Qwen3.5-9B 64 (898 ± 13). For 14B, N = 32–128 is a plateau (N = 64: 502 ± 20, within 1 SD of N = 128), so the E1/E5 runs at N\* = 64 and 4·N\* = 256 stay as they are | team (Bokhan) |
| 2026-12-07 | E4/E5 grids extended beyond §9 and filled completely: draft model k ∈ {3, 5, 7} × N ∈ {1, 8, 32, 64}; MTP k ∈ {1, 2, 3, 5, 7} × N ∈ {1, 8, 32, 64}, plus one earlier run at k = 3, N = 128; E5 N ∈ {1, 32, 64, 128, 256} for both models. Reasons: the Qwen3.5-9B N\* = 64 lies outside the §9 grid, so MTP had no comparison with B1 (§5.2), and several best settings lay on the last measured N or k. Rule: a full column (new N) or row (new k) is added when the best result at the edge of the grid exceeds its neighbour by more than 2 SD of the E3x repeats at that N; limits N ≤ 256 (no E3x reference above) and k ≤ 7 (§7.4); within noise, the N of B1 is preferred. Best settings, 3 repeats each: draft 8B N = 32, k = 5, S = 589 ± 7 (B1 736 ± 19); MTP N = 64, k = 3, S = 892 ± 9 (B1 898 ± 13); E5 8B N = 128, S = 85 ± 7; E5 14B N = 32, S = 34 ± 0. The settings that were best on the §9 grid before it was extended also have 3 repeats: MTP N = 32, k = 3 (868 ± 12) and E5 14B N = 64 (29.7 ± 1.5) | team (Pergała) |
| 2026-12-08 | The GitHub repository is public, so that anyone can reproduce the results from the repository alone (course requirement for Phase 2) and the course merge request can point to it. The generated answers (`results/<exp>/<run_id>/outputs.jsonl.gz`) of all runs stay committed, also those on the 5,000-task queue (E3x, E4, E5), although they often restate problems of the 4,500 extra MATH test problems: these problems are MIT-licensed and public in OpenAI PRM800K, from which `scripts/fetch_math_extra.py` downloads them, and the answers are needed by `scripts/rescore.py` and the error analysis. The problem files themselves (`data/math_extra/`) stay uncommitted. Replaces the rule of 2026-11-28 that E3x answers may be committed only while the repository is private | team (Kukla) |
| 2026-12-09 | The generated answers of the 18 E1/E2 runs are committed (`outputs.jsonl.gz`), so `scripts/rescore.py` re-scores all 154 runs; it changes no answer | Frydrysiak |
| 2026-12-09 | Plan for Phase 3, from the Phase-2 results (Phase 2 report, Section 7; §8.2 and the §9 timeline here): E1/E2 three repeats with extended grids, and GPTQ; E4 tests a Qwen3.5-0.8B draft model and an EAGLE-3 head for Qwen3-8B; E5 is complete; J2 uses MTP; J3 runs once per side | team (Kukla) |
| 2026-12-19 | E6 for Qwen3-8B and Qwen3-14B as a factorial grid (proposed, needs team confirmation): weights {BF16, FP8, AWQ} × KV cache {BF16, FP8} × speculation {off, Qwen3-0.6B draft, k = 3} at N ∈ {8, 64}, 3 repeats per cell. Reasons: no run so far combines two techniques; the effect of speculation changes sign between N = 8 and N = 32–64 (E4), and the grid shows whether freeing memory by quantisation moves that point (E4 lost partly because the drafter shrinks the KV cache to 55 %). k = 3 is the best k at N = 1 and N = 64 and within 2 % of the best at N = 8. Cells measured earlier with 3 repeats are reused, so the new configs (`configs/E6_*.yaml`, 15 files) use the backend settings of the final E1/E2 runs (FP8 weights: CUTLASS, DeepGEMM off; FP8 KV: Triton attention); `tests/test_e6.py` checks that each file changes only its own factors. The 8B BF16 + draft cell reuses E4 (k = 3, N = 8 and 64) with repeats 1 and 2 added; the config hashes match the existing r0 runs. New runs: 15 configs × 2 N × 3 repeats + 4 = 94. J2 (Qwen3.5-9B, MTP + FP8 KV) and J3 stay as planned | Bokhan |
| 2026-12-22 | Settings of the Phase 3 E4 and E7 runs (24 runs, `configs/E4_qwen3-8b_eagle3.yaml`, `configs/E4_qwen3.5-9b_draft.yaml`, `configs/E7_*.yaml`; each is checked in `tests/`). E4: both new drafters run at N ∈ {1, 8, 32, 64}, the E4 grid, so they compare with the Qwen3-0.6B draft model and with MTP; k = 3, the value of the EAGLE-3 model card and the best k of MTP on Qwen3.5-9B. The Qwen3.5-0.8B test has no separate smoke run: if vLLM rejects the drafter, the runs fail at start-up, which answers the question. E7b: the best N at 24 GB cannot be taken from the 48 GB runs, because the KV cache shrinks to about 80k tokens with AWQ and 55k with offloading (estimated from the 48 GB logs), so N ∈ {1, 8, 16, 32, 64} replaces {1, best}; 14 GB offloaded is the least of §7.6. E7a: J1 is AWQ weights + FP8 KV cache for both models, because AWQ beats FP8 weights at the best N in the three-repeat E1 runs (Qwen3-8B 938 ± 35 vs. 861 ± 11, Qwen3-14B 1,051 ± 10 vs. 848 ± 24; PR #19), so E7a does not wait for the E6 grid; N ∈ {64, 128, 256}, because N = 64 is also an E6 point at 48 GB and the larger cache can move the best N up. The best N of each configuration gets two more repeats | Pergała |
| 2026-12-26 | Additions to the E4 and E7 runs of 2026-12-22. E7a: Qwen3-8B also runs with FP8 weights + FP8 KV cache, its best E6 cell (1,105 ± 28 at N = 64, AWQ + FP8 KV 1,024 ± 42); for Qwen3-14B the best cell is AWQ + FP8 KV, as already planned. E7b: N = 128 for both variants, because offloading was best at the largest N tested (64). EAGLE-3: k = 2 and 5 at the best N (32), because k = 3 was the only value tested. Qwen3.5-0.8B as a draft model: vLLM 0.33.0 does not accept it; it loads the checkpoint as an MTP model although `method: draft_model` is set, and stops at start-up | Pergała |
| 2026-12-26 | E6 scope: E6 is the factorial grid of §8.2 only, and it is done (48 cells × 3 runs, 144 runs, 94 of them new; `figures/e6/`). J2 (Qwen3.5-9B, MTP + FP8 KV) and J3 (Qwen3-14B, INT4 vs. offloading) were not run and are removed from E6; if they are run later, they get their own experiment ID. E7a uses the best E6 cell in place of J1 | Bokhan |
| 2026-12-29 | E7a compares both budgets at the same N. At 86 GB the joint configurations with AWQ weights are best at N = 256, but E6 has their 48 GB runs only at N = 8 and 64. Their E6 configs therefore also run at 48 GB with N = 128 and 256, 3 repeats each: Qwen3-14B with AWQ weights, Qwen3-8B with FP8 weights, and Qwen3-8B with AWQ weights unless FP8 weights are better at 86 GB by more than 2 SD (all with FP8 KV cache and without a draft model). The runs are stored in `results/E6/` but do not belong to the E6 grid. After them E4 and E7 are closed | Pergała |
