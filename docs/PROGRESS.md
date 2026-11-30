# Progress report: baselines and concurrency sweep

Status as of **2026-11-30**. This page summarises what has been run so far, what it shows, and what is still in the queue. The design behind it is in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md); where things are in the repo is in [`REPO_GUIDE.md`](REPO_GUIDE.md).

## TL;DR

- The pipeline works end to end on Eden: one vLLM server per run, our own runner, a 1-hour budget, live scoring, and all metrics saved. All reported runs are committed in `results/`, with full CoTs.
- All results count as runs on the **5,000-task queue**: MATH-500 first, unchanged, followed by the other 4,500 MATH test problems. With only 500 tasks the fast configurations ran out of work before the hour ended (section 4).
- **B0** (N = 1, BF16, 48 GB) solves **54 ± 2** tasks per hour with Qwen3-8B and **30 ± 1** with Qwen3-14B (3 repeats each).
- **Concurrency is the biggest lever.** The best N so far is **N = 32 for 8B (S = 729, 13.5× B0)**, **N = 64 for 14B (S = 522, 17.4× B0)** and **N = 64 for Qwen3.5-9B (S = 892, 36.7× B0)**. Beyond that the KV cache is full and S drops again (hypothesis H2 holds).
- Accuracy on finished tasks is **95–99 %** in every run; concurrency changes how fast answers come, not the answers.
- All numbers use **scorer version 2** (plan §3.6, by Michał Kukla): answers written as several adjacent boxes, e.g. `\boxed{-2}, \boxed{1}`, count as one list answer. Version 1 scored only the last box; re-scoring all 20 runs gave +33 correct answers and lost none.
- **Qwen3.5-9B B0** solves **24.3 ± 1.5** tasks per hour. With the Qwen3 sampling settings it looped endlessly (S = 5); with its own model card's settings (temperature 1.0, presence penalty 1.5) it gives no wrong answer at all, but it thinks about twice as long as Qwen3 (10.8k vs 5.3–5.6k tokens per answer) and 2 answers per run hit the 32,768-token limit.
- **Qwen3.5-9B is the best model under the budget once batched.** Its KV cache per token is about 4× smaller, so it scales to N = 64 without preemptions and reaches **S = 892** (Qwen3-8B: 729), with 2,247 tok/s peak throughput and 0.45 Wh per correct answer.
- **E1 and E2 configurations are ready for GPU validation.**
  FP8 and AWQ weight quantisation and FP8 KV-cache quantisation
  are implemented for both Qwen3 target models. Full benchmark
  runs on Eden are pending.

## 1. What has been run

| Exp | What | Models | Settings | Repeats | Status |
|---|---|---|---|---|---|
| B0 | naive baseline (plan §5.1) | Qwen3-8B, Qwen3-14B | BF16, N = 1, 48 GB | 3 | ✅ done |
| B0 | naive baseline | Qwen3.5-9B | same, with Qwen3.5's own sampling (temperature 1.0, presence_penalty 1.5) | 3 | ✅ done (the first attempt with the Qwen3 settings looped and is not reported, section 5) |
| E3x | concurrency sweep on the 5,000-task queue (plan §7.1) | Qwen3-8B, Qwen3-14B | 8B: N ∈ {8, …, 128}; 14B: N ∈ {16, …, 128} | 1 | ✅ done (9 runs) |
| E3x | concurrency sweep on the 5,000-task queue | Qwen3.5-9B | N ∈ {2, …, 128}, own sampling, start-up timeout 3,000 s | 1 | ✅ done (7 runs) |
| E3 | the earlier sweep on the 500-task queue | Qwen3-8B, Qwen3-14B | only N where the 500 tasks were not used up: 8B N ∈ {2, 4}; 14B N ∈ {2, 4, 8} | 1 | ✅ kept (5 runs), identical to 5,000-task runs |
| E1 | Weight quantisation | Qwen3-8B, Qwen3-14B | FP8, AWQ; GPTQ planned | 1 initially | Configs ready; GPU runs pending |
| E2 | KV-cache quantisation | Qwen3-8B, Qwen3-14B | BF16 weights, FP8 KV | 1 initially | Configs ready; GPU runs pending |

All runs use the fixed protocol from §3 of the plan:
- thinking mode on;
- sampling as recommended by each model's card: Qwen3 temperature 0.6, top-p 0.95, top-k 20, presence penalty 0; Qwen3.5 temperature 1.0, presence penalty 1.5;
- `max_tokens` 32,768 and context 40,960;
- the stratified task order with seed 2026 (5,000-task queue, MATH-500 first);
- per-task seed `1000·repeat + index`;
- answer taken from the last `\boxed{}` after `</think>` and checked with math-verify.

## 2. Results

Numbers come from `figures/runs.csv`, which `scripts/plot_results.py` builds from `results/`. S is the number of correct answers within 1 h. "Source" says which experiment the point comes from (section 4 explains why the E3 points count).

### Qwen3-8B (KV cache at 48 GB: 220–225k tokens, 30.3–30.9 GiB)

| N | source | S | S(1800) | finished | accuracy on finished | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B0, 3 rep. | **54.0 ± 2.0** | 22 | 55 | 98 % | 82 | 43 | 2 % | 0 | 6.7 |
| 2 | E3 | 85 | 45 | 89 | 96 % | 152 | 48 | 6 % | 0 | 4.2 |
| 4 | E3 | 185 | 84 | 191 | 97 % | 294 | 49 | 9 % | 0 | 1.95 |
| 8 | E3x | 318 | 158 | 325 | 98 % | 508 | 59 | 18 % | 0 | 1.16 |
| 16 | E3x | 507 | 247 | 523 | 97 % | 808 | 74 | 37 % | 0 | 0.77 |
| **32** | E3x | **729** | **354** | 747 | 98 % | **1,154** | 105 | 70 % | 0 | **0.55** |
| 64 | E3x | 613 | 336 | 633 | 97 % | 1,012 | 284 | 97 % | 2,583 | 0.59 |
| 128 | E3x | 664 | 332 | 684 | 97 % | 1,068 | 624 | 99 % | 4,887 | 0.56 |

### Qwen3-14B (KV cache at 48 GB: 116–120k tokens, 17.7–18.3 GiB)

| N | source | S | S(1800) | finished | accuracy on finished | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B0, 3 rep. | **30.0 ± 1.0** | 15 | 30 | 99 % | 47 | 81 | 4 % | 0 | 13.3 |
| 2 | E3 | 58 | 25 | 60 | 97 % | 92 | 72 | 10 % | 0 | 6.3 |
| 4 | E3 | 132 | 59 | 135 | 98 % | 178 | 69 | 15 % | 0 | 2.9 |
| 8 | E3 | 222 | 110 | 228 | 97 % | 318 | 88 | 34 % | 0 | 1.8 |
| 16 | E3x | 390 | 199 | 400 | 98 % | 556 | 94 | 62 % | 21 | 1.02 |
| 32 | E3x | 462 | 230 | 473 | 98 % | 663 | 188 | 93 % | 1,065 | 0.88 |
| **64** | E3x | **522** | **273** | 531 | 98 % | **708** | 388 | 98 % | 2,972 | **0.76** |
| 128 | E3x | 495 | 271 | 510 | 97 % | 698 | 845 | 99 % | 3,201 | 0.81 |

Every point except N = 1 is a single repeat. A difference of a few percent between neighbouring N can be noise; the repeats in section 6 will tell.

### Qwen3.5-9B (KV cache at 48 GB: 785k tokens in 27.3 GiB)

| N | source | S | S(1800) | finished | accuracy on finished | wrong / truncated | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B0, 3 rep. | **24.3 ± 1.5** | 10 | 26 | 92 % | 0 / 2 | 80 | 82 | 1 % | 0 | 15.3 |
| 2 | E3x | 54 | 20 | 58 | 93 % | 0 / 4 | 152 | 78 | 2 % | 0 | 6.4 |
| 4 | E3x | 119 | 55 | 123 | 97 % | 0 / 4 | 297 | 80 | 5 % | 0 | 2.96 |
| 8 | E3x | 231 | 114 | 238 | 97 % | 0 / 7 | 576 | 75 | 9 % | 0 | 1.62 |
| 16 | E3x | 398 | 205 | 408 | 98 % | 0 / 10 | 986 | 89 | 18 % | 0 | 0.96 |
| 32 | E3x | 595 | 303 | 618 | 96 % | 5 / 18 | 1,564 | 115 | 37 % | 0 | 0.68 |
| **64** | E3x | **892** | **440** | 923 | 97 % | 4 / 27 | **2,247** | 152 | 71 % | 0 | **0.45** |
| 128 | E3x | 867 | 446 | 894 | 97 % | 4 / 23 | 2,182 | 369 | 98 % | 7,032 | 0.47 |

Mean answer length: 10.8k tokens in B0, 8.0k–9.2k in the sweep (Qwen3: 4.6k–5.8k). Almost every lost answer is a truncation at 32,768 tokens, not a wrong answer.

Qwen3.5-9B stores about 4× more tokens per GiB of KV cache than Qwen3-8B (≈ 36 vs 144 KiB per token). That fits a hybrid architecture in which only some layers keep a growing KV cache (plan §2.3).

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
| `06_status_breakdown.png` | outcomes of the started tasks, one panel per model, baseline apart from the sweep |
| `07_accuracy_by_level.png` | accuracy by MATH level, each model at its best N |
| `08_energy_per_correct.png` | GPU energy per correct answer |
| `09_output_len_by_level.png` | reasoning length (generated tokens) by level |

## 3. What we learned so far

1. **Batching is by far the biggest lever.** From N = 1 to the best N, S grows **13.5×** for 8B (54 → 729), **17.4×** for 14B (30 → 522) and **36.7×** for Qwen3.5-9B (24 → 892). Throughput grows about as much. Decoding is memory-bandwidth-bound, so one weight read serves N sequences (plan §2.2), exactly as expected.
2. **S peaks at an intermediate N (H2), right before the KV cache fills up.**
   - 8B: at N = 32 the KV cache is 70 % full on average and nothing is preempted; at N = 64 it is full (97 %) and vLLM preempts and recomputes requests 2,583 times, and S drops from 729 to 613.
   - 14B: the cache is already 93 % full at N = 32; the peak is at N = 64 (S = 522), and N = 128 is slightly worse.
   - Qwen3.5-9B: the cache is 71 % full at N = 64 with no preemption; at N = 128 it is full (98 %), vLLM preempts 7,032 times and S drops slightly (892 → 867).
   - So under the 48 GB budget memory becomes binding for 8B from about N = 64 and for 14B from about N = 32. The plan's estimate was N ≈ 40 for 8B and N ≈ 20 for 14B; real answers are shorter than the assumed 5k tokens.
3. **The 500-task queue was too short.** On it, N = 32 finished all 500 tasks before the hour ended (8B in 43 min, 14B in 57 min), so S was capped at about 96 % × 500 ≈ 480 and fast configurations looked the same. On the 5,000-task queue the same configurations reach S = 462–729.
4. **Latency is the price.** Median per-task latency stays around 40–110 s up to N = 32 for 8B, then grows to 10–14 min at N = 128, because each sequence gets a smaller share of the GPU and is preempted more.
5. **Quality does not depend on N.** Accuracy on finished tasks is 95–98 % at every N > 1 (98–99 % for B0, which finishes only the first 30–55 tasks of the order), and truncation (hitting `max_tokens`) is at most 5 tasks per run. No run had a parse error or a server error.
6. **Bigger is not better under a time budget.** 14B is 1.7× slower than 8B (47 vs 82 tok/s at N = 1) and at most about 1 point more accurate, so 8B solves more tasks at every N (729 vs 522 at each model's best N). What matters is KV memory per token: Qwen3.5-9B overtakes 8B from N = 64 on (892 vs 613), although it loses at N ≤ 32.
7. **Energy.** Batching cuts GPU energy per correct answer about 12× for 8B (6.7 → 0.55 Wh) and 17× for 14B (13.3 → 0.76 Wh).
8. **Qwen3.5-9B: same speed, twice the thinking.** It decodes as fast as Qwen3-8B (80 vs 82 tok/s at N = 1) but writes answers about twice as long, so it finishes half as many tasks (26 vs 55) and S is 24 instead of 54. It never answers wrongly: everything it loses is 2 answers per run that hit `max_tokens` (32,768, the card's recommendation; its 81,920 for hard math does not fit the 40,960 context). Because its KV cache per token is about 4× smaller, it gains more from concurrency than Qwen3: the sweep confirms this, with S = 892 at N = 64 (point 1). Its throughput at N = 64 (2,247 tok/s) is about twice the best of Qwen3-8B (1,154 tok/s), which more than makes up for the longer answers.
9. **Runs are reproducible.** Across the three B0 repeats, S varies by only ±2.0 for 8B, ±1.0 for 14B and ±1.5 for Qwen3.5-9B (SD).

## 4. Why every result counts as a 5,000-task run

- **The queue:** `data/math5000_order.json` contains the committed MATH-500 order in positions 0–499, unchanged, followed by the other 4,500 problems of the MATH test split. Those come from OpenAI PRM800K (MIT), are stratified the same way, and are listed by id only.
- **Why older runs still count:** a run that never gets past task 500 sees exactly the same tasks, order and seeds on either queue. So B0 (never past ~60 tasks) and the E3 runs that still had unstarted tasks after 1 h are identical to 5,000-task runs and are reported as such.
- **What was dropped:** E3 runs that used up all 500 tasks (capped S) are not reported. E3 runs at an N that now has an E3x run were removed from `results/`; they remain in git history (commit `0784915`).
- **The problem texts are not committed.** Each machine downloads them with `scripts/fetch_math_extra.py`: the original MATH dataset was taken down from Hugging Face after a DMCA notice, so we don't redistribute it. For the same reason E3x CoTs (`outputs.jsonl.gz`) may only be committed while the repo is private.

The rule is recorded in the plan's decision log (§13, 2026-11-29); `scripts/plot_results.py` applies it automatically.

## 5. Deviations from the plan and incidents

| What | Why | Effect |
|---|---|---|
| `VLLM_USE_FLASHINFER_SAMPLER=0` in every run (decision log, 2026-11-27) | FlashInfer has no ready kernels for this GPU on Eden, and vLLM crashed at start-up | same sampling parameters; vLLM's own sampler; identical for all runs |
| Per-job private `TMPDIR` | vLLM's lock files in `/tmp` clashed with another user's job on the same node, so the first Qwen3.5-9B B0 job failed | none on results; the job was resubmitted |
| Sampling settings per model (decision log, 2026-11-29) | Qwen3.5-9B with the Qwen3 settings (temperature 0.6, presence penalty 0) fell into endless repetition: 7 of 12 finished answers hit 32,768 tokens, mostly on level 1–2 problems, S = 5. Its model card recommends temperature 1.0 and presence penalty 1.5 for thinking mode | Qwen3 runs unchanged; Qwen3.5 rerun with its own settings. The looping run is kept on Eden as a diagnostic and not reported. **Proposed, needs team confirmation** |
| Scorer version 2; all 20 reported runs re-scored (`scripts/rescore.py`, decision log 2026-11-28 and 2026-11-29) | version 1 scored only the last `\boxed{}`, so list answers written as `\boxed{-2}, \boxed{1}` counted as wrong (e.g. MATH-500 `intermediate_algebra/1102`, `/428`, `/1388`, `/662`). Separately, on Windows math-verify's timeout fails and every answer was scored wrong; version 2 verifies without a timeout there | +33 correct answers in total, +0 to +5 S per run, none lost; N\* unchanged. Timing, throughput, memory and energy unchanged. **Proposed, needs team confirmation** |
| 5,000-task queue for every scored run (decision log, 2026-11-27 and 2026-11-29) | the 500-task queue capped fast configurations (section 3, point 3) | earlier non-saturated runs stay valid; saturated ones are not reported |
| Stage 1 calibration (untimed run at N = 64, 0.90 memory) not run as a separate stage | lack of time before the baseline deadline | its outputs came from the real runs: KV capacity at 48 GB from the server logs; truncation and parse-error rates from the scored runs; the per-model accuracy ceiling (plan §5.3) from the early E3 runs that finished all 500 tasks: about 96 % for 8B and 97 % for 14B. Marked *proposed* in the decision log |

## 6. Next steps

| Step | Who / when |
|---|---|
| Update the two notebooks for the 5,000-task runs: they were made for the earlier B0/E3 runs (section 7) and stop on the current `results/` | open |
| 2 more repeats (r1, r2) of E3x at N = 32 and 64 for both models, to confirm **N\*** (now 32 for 8B, 64 for 14B) | next |
| Concurrency sweep for Qwen3.5-9B (`configs/E3x_qwen3.5-9b.yaml`, N ∈ {2, …, 128}, 1 repeat) | ✅ done: N\* = 64, S = 892 |
| 2 more repeats of the Qwen3.5-9B sweep at N = 64 and 128, to confirm its N\* | next |
| Optional: E3x at the N still taken from E3 (8B N = 2, 4; 14B N = 2, 4, 8), only if a fully uniform sweep is wanted; the results would be identical | low priority |
| **B1** = B0 at N\*, 3 repeats (plan §5.2) | after the repeats |
| E1 (weight quantisation), E2 (KV quantisation), E4 (speculative/MTP), E5 (offloading), crossed with N ∈ {1, N\*, 4·N\*}, all on the 5,000-task queue | per plan §9, Stage 3 |
| E4/E5: configs, summary metrics and charts ready (`configs/E4_*.yaml`, `configs/E5_*.yaml`, `scripts/plot_speculative_offloading.py`; plan §7.4, §7.5). Next: GPU smoke test of each (draft model, MTP, offloading with 128 GB host RAM), then E4 at N ∈ {1, 8, 32} and E5 at N ∈ {1, N\*, 4·N\*} | Pergała |
| E3x run of Qwen3-14B at N = 256, as the reference for E5 at 4·N\* | to decide |
| GPU smoke tests for E1 and E2 | Configs ready; pending Eden validation |
| Verify FP8 KV-cache scales and attention backend | Before full E2 runs |
| E1: FP8 and AWQ weight quantisation | Configs ready; run on the 5,000-task queue |
| E1: GPTQ weight quantisation | Pending checkpoint selection |
| E2: FP8 KV-cache quantisation | Configs ready; run on the 5,000-task queue |
| E4 (speculative/MTP), E5 (offloading) | Per plan §9, Stage 3 |
| Quantisation results analysis | After E1/E2 runs |
| Team decisions: per-model sampling settings, scorer version 2, skipping the separate Stage 1, committing E3x CoTs (marked *proposed* in plan §13) | next team meeting |

## 7. How to look at the data yourself

```bash
git pull
uv sync --group plots
uv run python scripts/rescore.py                      # must print "would change 0 task(s)"
uv run --group plots python scripts/plot_results.py   # charts + figures/runs.csv
uv run python scripts/runtime_table.py                # runtime and memory -> figures/runtime_memory.csv
uv run python scripts/latex_tables.py                 # report tables -> figures/tables/*.tex
```

The data analysis and the error analysis are notebooks committed with their outputs: [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) and [`notebooks/error_analysis.ipynb`](../notebooks/error_analysis.ipynb). **Their outputs describe the earlier runs** (B0 and the E3 sweep on the 500-task queue, commit `07b05ce`, scorer version 2) and they do not yet run on the current `results/`; to re-run them, check out that commit.

To read the generated chain of thought of a run:
```bash
gzip -dc results/E3x/<run_id>/outputs.jsonl.gz | python3 -c "
import json,sys
for l in sys.stdin:
    d=json.loads(l); print('=====', d['pos'], d['unique_id'], d['finish_reason']); print(d['reasoning'] or d['content'])
" | less
```
The meaning of every file is in [`REPO_GUIDE.md`](REPO_GUIDE.md#run-outputs).
