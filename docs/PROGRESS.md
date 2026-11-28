# Progress report: baselines and concurrency sweep

Status as of **2026-11-28**. This page summarises what has been run so far, what it shows, and what is still in the queue. The design behind it is in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md); where things are in the repo is in [`REPO_GUIDE.md`](REPO_GUIDE.md).

## TL;DR

- The pipeline works end to end on Eden: one vLLM server per run, our own runner, a 1-hour budget, live scoring, and all metrics saved. **20 runs are finished and committed** in `results/`, with full CoTs.
- **B0** (N = 1, BF16, 48 GB) solves **54 ± 2** tasks per hour with Qwen3-8B and **30 ± 1** with Qwen3-14B (3 repeats each).
- **E3** (concurrency): S grows steeply with N up to N = 16 (8.6× for 8B, 12.6× for 14B). At **N = 32 both models finish all 500 tasks** before the hour ends (8B in 43 min, 14B in 57 min), so at N ≥ 32 the score is capped by the size of the benchmark, not by speed. That is the **ceiling problem**.
- To remove the ceiling we added a **5,000-task queue**: MATH-500 first, unchanged, followed by the other 4,500 MATH test problems. The `E3x` runs on it are queued.
- Accuracy on finished tasks is **95–98 %** in every run with N > 1; concurrency does not change the answers, only how fast they come.
- All numbers here use **scorer version 2** (plan §3.6): answers written as several adjacent boxes, e.g. `\boxed{-2}, \boxed{1}`, now count as one list answer. Version 1 scored only the last box and marked 34 correct answers in these 20 runs as wrong. All runs were re-scored from their saved outputs with `scripts/rescore.py` (section 4).

## 1. What has been run

| Exp | What | Models | Settings | Repeats | Status |
|---|---|---|---|---|---|
| B0 | naive baseline (plan §5.1) | Qwen3-8B, Qwen3-14B | BF16, N = 1, 48 GB | 3 | ✅ done |
| B0 | naive baseline | Qwen3.5-9B | same | 3 | ⏳ queued (the first attempt failed on a `/tmp` lock-file clash, which is now fixed) |
| E3 | concurrency sweep (plan §7.1) | Qwen3-8B, Qwen3-14B | N ∈ {2, 4, 8, 16, 32, 64, 128} | 1 | ✅ done (14 runs) |
| E3x | concurrency on the 5,000-task queue | 8B: N ∈ {8, 16, 32, 64, 128}; 14B: N ∈ {16, 32, 64, 128} | as E3 | 1 | ⏳ queued (4 jobs) |

All runs use the fixed protocol from §3 of the plan:
- thinking mode on;
- temperature 0.6, top-p 0.95, top-k 20;
- `max_tokens` 32,768 and context 40,960;
- the stratified task order with seed 2026;
- per-task seed `1000·repeat + index`;
- answer taken from the last `\boxed{}` after `</think>` and checked with math-verify.

## 2. Results

Numbers come from `figures/runs.csv`, which `scripts/plot_results.py` builds from `results/`.

S is the number of correct answers within 1 h. "All 500 started" means the run used up the whole 500-task queue (hollow markers in the charts).

### Qwen3-8B (KV cache at 48 GB: 220–225k tokens, 30.3–30.9 GiB)

| N | S | S(1800) | finished | all 500 started | accuracy on finished | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (B0, 3 rep.) | **54.0 ± 2.0** | 22 | 55 | no | 98 % | 82 | 43 | 2 % | 0 | 6.7 |
| 2 | 85 | 45 | 89 | no | 96 % | 152 | 48 | 6 % | 0 | 4.1 |
| 4 | 185 | 84 | 191 | no | 97 % | 294 | 49 | 9 % | 0 | 1.9 |
| 8 | 313 | 156 | 323 | no | 97 % | 506 | 61 | 18 % | 0 | 1.2 |
| 16 | 466 | 223 | 483 | no (1 task left) | 96 % | 776 | 76 | 40 % | 0 | 0.82 |
| 32 | 482 | 374 | 500 | **yes**, done in 43 min | 96 % | **1051** | 105 | 70 % | 59 | 0.59 |
| 64 | 482 | 348 | 500 | **yes**, 44 min | 96 % | 1021 | 254 | 89 % | 1,731 | 0.56 |
| 128 | 481 | 376 | 500 | **yes**, 46 min | 96 % | 992 | 560 | 87 % | 2,806 | 0.61 |

### Qwen3-14B (KV cache at 48 GB: 116–120k tokens, 17.7–18.3 GiB)

| N | S | S(1800) | finished | all 500 started | accuracy on finished | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (B0, 3 rep.) | **30.0 ± 1.0** | 15 | 30 | no | 99 % | 47 | 81 | 4 % | 0 | 13.3 |
| 2 | 58 | 25 | 60 | no | 97 % | 92 | 72 | 10 % | 0 | 6.3 |
| 4 | 132 | 59 | 135 | no | 98 % | 178 | 69 | 15 % | 0 | 2.9 |
| 8 | 222 | 110 | 228 | no | 97 % | 318 | 88 | 34 % | 0 | 1.8 |
| 16 | 378 | 203 | 387 | no | 98 % | 541 | 98 | 63 % | 43 | 1.07 |
| 32 | **487** | 268 | 500 | **yes**, done in 57 min | 97 % | **703** | 165 | 89 % | 985 | 0.82 |
| 64 | 484 | 250 | 498 | **yes** | 97 % | 672 | 410 | 96 % | 2,408 | 0.82 |
| 128 | 485 | 272 | 496 | **yes** | 98 % | 673 | 837 | 97 % | 2,568 | 0.83 |

### Charts

To make the charts, run `uv run --group plots python scripts/plot_results.py`, which writes them to `figures/`:

| File | Shows |
|---|---|
| `00_repeats_mean_sd.png` | every configuration with repeats (so far B0): mean, ±1 SD and each repeat for S, S(1800), tasks finished, accuracy, throughput, latency, output length, Wh per correct, each on its own scale |
| `00b_repeats_over_time.png` | S(t) of those configurations: mean line, ±1 SD band, thin line per repeat |
| `01_score_vs_N.png` | S and S(1800) vs N; error bars = ±1 SD over repeats (only B0 has repeats so far; its SD is smaller than the marker, see `00_*`) |
| `02_correct_over_time.png` | cumulative correct answers during the hour, one line per N |
| `03_throughput_vs_N.png` | generated tokens/s vs N |
| `04_latency_vs_N.png` | per-task latency, median and p95 |
| `05_kv_usage_over_time.png` | KV-cache usage over the hour, per model × N |
| `06_status_breakdown.png` | outcome of every task in every run |
| `07_accuracy_by_level.png` | accuracy by MATH level, each model at its best N |
| `08_energy_per_correct.png` | GPU energy per correct answer |
| `09_output_len_by_level.png` | reasoning length (generated tokens) by level |

## 3. What we learned so far

1. **Batching is by far the biggest lever.** From N = 1 to N = 16, S grows **8.6×** for 8B (54 → 466) and **12.6×** for 14B (30 → 378). Throughput grows about as much. Decoding is memory-bandwidth-bound, so one weight read serves N sequences (plan §2.2), exactly as expected.
2. **Throughput peaks at N = 32 for both models** (8B 1,051 tok/s, 14B 703 tok/s) and drops slightly beyond it:
   - At N ≥ 64 the KV cache is full (87–97 % on average), and vLLM preempts and recomputes requests: 1,700–2,800 preemptions per run.
   - The 48 GB budget is therefore binding for 14B from about N = 32 and for 8B from about N = 64. The plan's estimate was N ≈ 20 for 14B and N ≈ 40 for 8B.
3. **The ceiling problem.** At N ≥ 32 every task is started and S ≈ 485 is simply about 96–97 % × 500. Differences between those runs (481 vs 482 vs 487) say nothing about speed.
   - Before the extended runs, fast configurations can be compared by **S(1800)** and by **time to finish all 500**. For 8B, N = 32 wins on time to finish (43 min) and N = 128 has the highest S(1800) (376, against 374 at N = 32; a difference this small is within run-to-run noise).
   - The proper fix is the 5,000-task queue (section 5 below).
4. **Latency is the price.** Median per-task latency stays around 40–100 s up to N = 16, then grows to 9–14 min at N = 128, because each sequence gets a smaller share of the GPU and is preempted more.
5. **Quality does not depend on N.** Accuracy on finished tasks is 95–98 % at every N > 1 (98–99 % for B0, which finishes only the first 30–55 tasks of the order), and truncation (hitting `max_tokens`) is at most 3 of 500 tasks per run (≤ 0.6 %). No run had a parse error or a server error.
   - The error analysis ([`notebooks/error_analysis.ipynb`](../notebooks/error_analysis.ipynb)) confirms it: the error rate shows no trend with N, and 13 problems that fail in most of their answers give 64 % of the 154 errors. Problems with an Asymptote figure are 8 % of the answers but 41 % of the errors. 9 of the errors are not model errors (a `cot⁻¹` convention in one reference answer, and `12^{\text{th}}` for 12).
6. **Bigger is not better under a time budget.** 14B is 1.7× slower than 8B (47 vs 82 tok/s at N = 1) and at most about 1 point more accurate, so 8B solves more tasks at every unsaturated N.
7. **Energy.** Batching cuts GPU energy per correct answer about 12× for 8B (6.7 → 0.56 Wh) and 16× for 14B (13.3 → 0.82 Wh).
8. **Runs are reproducible.** Across the three B0 repeats, S varies by only ±2.0 for 8B and ±1.0 for 14B (SD).

## 4. Deviations from the plan and incidents

| What | Why | Effect |
|---|---|---|
| `VLLM_USE_FLASHINFER_SAMPLER=0` in every run (decision log, 2026-11-27) | FlashInfer has no ready kernels for this GPU on Eden, and vLLM crashed at start-up | same sampling parameters; vLLM's own sampler; identical for all runs |
| Per-job private `TMPDIR` | vLLM's lock files in `/tmp` clashed with another user's job on the same node, so the first Qwen3.5-9B B0 job failed | none on results; the job was resubmitted |
| Stage 1 calibration (untimed run at N = 64, 0.90 memory) not run as a separate stage | lack of time before the baseline deadline | its outputs came from the real runs: KV capacity at 48 GB from the server logs; truncation and parse-error rates from B0/E3; the per-model accuracy ceiling (plan §5.3) from the saturated E3 runs, which finished all 500 tasks: about 96 % for 8B and 97 % for 14B. Marked *proposed* in the decision log |
| 5,000-task queue (`E3x`) | ceiling problem (section 3 above) | **proposed, needs team confirmation** (decision log, 2026-11-27) |
| Scorer version 2; all 20 runs re-scored (`scripts/rescore.py`, decision log 2026-11-28) | version 1 scored only the last `\boxed{}`, so list answers written as `\boxed{-2}, \boxed{1}` counted as wrong (MATH-500 `intermediate_algebra/1102`, `/428`, `/1388`, `/662`). Separately, on Windows math-verify's timeout fails and every answer was scored wrong; version 2 verifies without a timeout there | +34 correct answers in total, +0 to +4 S per run, none lost. Timing, throughput, memory and energy unchanged. Re-checking all ~5,100 finished answers changed no other status. **Proposed, needs team confirmation** |

## 5. The 5,000-task queue (E3x)

- **What it is:** `data/math5000_order.json` contains the committed MATH-500 order in positions 0–499, unchanged, followed by the other 4,500 problems of the MATH test split. Those come from OpenAI PRM800K (MIT), are stratified the same way, and are listed by id only.
- **Why earlier results stay valid:** a run that never gets past task 500 sees exactly the same tasks, order and seeds on either queue. So B0 and every E3 run with unstarted tasks are unaffected, and only saturated configurations need re-running.
- **The problem texts are not committed.** Each machine downloads them with `scripts/fetch_math_extra.py`: the original MATH dataset was taken down from Hugging Face after a DMCA notice, so we don't redistribute it.
- **Queued runs:** 8B N ∈ {8, 16, 32, 64, 128} and 14B N ∈ {16, 32, 64, 128}, packed into 4 Slurm jobs with `--grid`. Two of them, 8B N = 8 and 14B N = 16, will reproduce the E3 result, because those runs never reached task 500.

## 6. Next steps

| Step | Who / when |
|---|---|
| Qwen3.5-9B B0 (3 repeats) | queued |
| E3x runs, then pick **N\*** per model (best S on the 5,000-task queue) | queued |
| Re-score the queued runs (Qwen3.5-9B B0, E3x) after copying them from Eden: `scripts/rescore.py --write` (jobs started before the fix use scorer version 1) | whoever copies the results |
| **B1** = B0 at N\*, 3 repeats (plan §5.2) | after E3x |
| E1 (weight quantisation), E2 (KV quantisation), E4 (speculative/MTP), E5 (offloading), crossed with N ∈ {1, N\*, 4·N\*} | per plan §9, Stage 3 |
| Team decisions: confirm the 5,000-task queue, S(1800) for saturated runs, skipping the separate Stage 1, committing E3x CoTs and scorer version 2 (all marked *proposed* in plan §13) | next team meeting |

## 7. How to look at the data yourself

```bash
git pull
uv sync --group plots
uv run --group plots python scripts/plot_results.py   # charts + figures/runs.csv
uv run python scripts/runtime_table.py                # runtime and memory -> figures/runtime_memory.csv
uv run python scripts/latex_tables.py                 # report tables -> figures/tables/*.tex
```

The data analysis and the error analysis are notebooks committed with their outputs: [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) and [`notebooks/error_analysis.ipynb`](../notebooks/error_analysis.ipynb); the README shows how to re-run them.

To read the generated chain of thought of a run:
```bash
gzip -dc results/E3/<run_id>/outputs.jsonl.gz | python3 -c "
import json,sys
for l in sys.stdin:
    d=json.loads(l); print('=====', d['pos'], d['unique_id'], d['finish_reason']); print(d['reasoning'] or d['content'])
" | less
```
The meaning of every file is in [`REPO_GUIDE.md`](REPO_GUIDE.md#run-outputs).
