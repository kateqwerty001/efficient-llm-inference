# Progress report: baselines, concurrency sweep and techniques

Status as of **2027-01-02**. This page summarises what has been run, what it shows, and what follows in Phase 3. The design behind it is in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md); where things are in the repo is in [`REPO_GUIDE.md`](REPO_GUIDE.md).

## Summary

- The pipeline works end to end on Eden: one vLLM server per run, our own runner, a 1-hour budget, live scoring, and all metrics saved. All 307 reported runs are committed in `results/`, with full CoTs.
- All results count as runs on the **5,000-task queue**: MATH-500 first, unchanged, followed by the other 4,500 MATH test problems. With only 500 tasks the fast configurations ran out of work before the hour ended (section 4).
- **B0** (N = 1, BF16, 48 GB) solves **54 ± 2** tasks per hour with Qwen3-8B and **30 ± 1** with Qwen3-14B (3 repeats each).
- **Concurrency is the biggest lever.** The sweep covers N = 2–256 with 3 repeats at every point. The best N by mean S is **N = 32 for 8B (S = 736 ± 19, 13.6× B0)**, **N = 128 for 14B (S = 523 ± 29, 17.4× B0)** and **N = 64 for Qwen3.5-9B (S = 898 ± 13, 36.9× B0)**. Once the KV cache is full, S stops growing: it drops for 8B and stays on a plateau for 14B (N = 32–128) and Qwen3.5-9B (N = 64–256), where neighbouring N differ by less than 1 SD (hypothesis H2 holds).
- Accuracy on finished tasks is **95–99 %** for Qwen3 and 92–97 % for Qwen3.5-9B at every N (means over the repeats), so concurrency changes the speed and leaves the accuracy unchanged.
- All numbers use **scorer version 2** (plan §3.6, by Michał Kukla): answers written as several adjacent boxes, e.g. `\boxed{-2}, \boxed{1}`, count as one list answer. Version 1 scored only the last box; in the first 20 runs it had marked 34 correct answers as wrong, and none was lost by the change (section 5).
- **Qwen3.5-9B B0** solves **24.3 ± 1.5** tasks per hour. With the Qwen3 sampling settings it looped endlessly (S = 5); with its own model card's settings (temperature 1.0, presence penalty 1.5) it gives no wrong answer at all, but it thinks about twice as long as Qwen3 (10.8k vs 5.3–5.6k tokens per answer) and 2 answers per run hit the 32,768-token limit.
- **Qwen3.5-9B is the best model under the budget once batched.** Its KV cache per token is about 4× smaller, so it scales to N = 64 without preemptions and reaches **S = 898 ± 13** (Qwen3-8B: 736 ± 19), with the highest throughput of the sweep (2,236 tok/s) and 0.44 Wh per correct answer.
- **Quantisation (E1, E2) gives the largest gains among the techniques** (one run per setting; section 2, *Quantisation*). At the middle N of each grid (32 for 8B, 64 for 14B), every technique raises S: Qwen3-8B at N = 32 from 736 ± 19 to 827 (FP8 weights), 925 (AWQ) and 848 (FP8 KV cache); Qwen3-14B at N = 64 from 502 ± 20 to 715, 806 and 864. FP8 KV cache doubles the KV capacity of Qwen3-8B, which reaches **S = 1,293 at N = 128**, the highest S of E1 and E2.
- **Speculative decoding (E4) helps only at low concurrency** (section 2, *Speculative decoding and CPU offloading*). The Qwen3-0.6B draft model raises S of Qwen3-8B at N = 1 (82 vs 54) but loses at N = 32 (589 ± 7 vs 736 ± 19). MTP raises S of Qwen3.5-9B at N = 8 (386 vs 223), but at N = 64 it is on a par with BF16 (892 ± 9 vs 898 ± 13).
- **The exception is an EAGLE-3 head (E4, Phase 3):** it raises S of Qwen3-8B at every N tested, at N = 32 to **927 ± 8** (736 ± 19 without speculation).
- **CPU offloading (E5) costs about 90 % of S** (same section): at best 85 ± 7 for Qwen3-8B (12 GB offloaded) and 34 for Qwen3-14B (22 GB), against 736 and 523 without offloading.
- **Memory budget (E7):** at 24 GB, where the BF16 weights of Qwen3-14B do not fit, AWQ weights reach S = 735 ± 33 and CPU offloading 25 ± 2. At 86 GB, AWQ weights + FP8 KV cache reach 1,636 ± 16 (8B) and 1,863 ± 106 (14B), both at N = 256. From 48 GB to 86 GB the best S goes from 1,230 ± 6 to 1,636 ± 16 (8B, AWQ weights), from 1,454 ± 40 to 2,016 ± 80 (8B, FP8 weights) and from 1,385 ± 72 to 1,863 ± 106 (14B, AWQ weights).

## 1. What has been run

| Exp | What | Models | Settings | Repeats | Status |
|---|---|---|---|---|---|
| B0 | naive baseline (plan §5.1) | Qwen3-8B, Qwen3-14B | BF16, N = 1, 48 GB | 3 | done |
| B0 | naive baseline | Qwen3.5-9B | same, with Qwen3.5's own sampling (temperature 1.0, presence_penalty 1.5) | 3 | done (the first attempt with the Qwen3 settings looped and is not reported, section 5) |
| E3 | concurrency sweep on the 5,000-task queue (plan §7.1) | Qwen3-8B, Qwen3-14B | N ∈ {2, 4, …, 256} | 3 | done (48 runs) |
| E3 | concurrency sweep on the 5,000-task queue | Qwen3.5-9B | N ∈ {2, 4, …, 256}, own sampling, start-up timeout 3,000 s | 3 | done (24 runs) |
| E1 | weight quantisation (plan §7.2) | Qwen3-8B, Qwen3-14B | FP8, AWQ; N ∈ {1, 32, 128} for 8B, {1, 64, 256} for 14B; GPTQ in Phase 3 | 1 | done (12 runs) |
| E2 | KV-cache quantisation (plan §7.3) | Qwen3-8B, Qwen3-14B | BF16 weights, FP8 KV cache; same N as E1 | 1 | done (6 runs) |
| E4 | speculative decoding (plan §7.4) | Qwen3-8B with the Qwen3-0.6B draft model; Qwen3.5-9B with MTP | draft k ∈ {3, 5, 7}, MTP k ∈ {1, 2, 3, 5, 7}; N ∈ {1, 8, 32, 64}, and MTP k = 3 also at N = 128 | 1; 3 for the best setting and for MTP N = 32, k = 3 | done (best: 8B N = 32, k = 5, S = 589 ± 7; Qwen3.5-9B N = 64, k = 3, S = 892 ± 9) |
| E5 | CPU offloading (plan §7.5) | Qwen3-8B (12 GB offloaded), Qwen3-14B (22 GB) | N ∈ {1, 32, 64, 128, 256} | 1; 3 for the best setting and for 14B N = 64 | done (best: 8B N = 128, S = 85 ± 7; 14B N = 32, S = 34 ± 0) |
| E4 | speculative decoding with an EAGLE-3 head | Qwen3-8B | k = 3, N ∈ {1, 8, 32, 64}; k = 2 and 5 at N = 32 | 1; 3 for the best setting | done (8 runs; best: N = 32, k = 3, S = 927 ± 8) |
| E7 | memory sensitivity (plan §7.6) | Qwen3-8B, Qwen3-14B | 86 GB, N ∈ {64, 128, 256}: AWQ weights + FP8 KV cache, 8B also FP8 weights + FP8 KV cache; 24 GB, N ∈ {1, 8, 16, 32, 64, 128}: 14B with AWQ weights or 14 GB offloaded | 1; 3 for the best N of each configuration | done (33 runs) |

**Naming:** E3 is the concurrency sweep. Its runs on the 5,000-task queue are stored as `E3x` (`configs/E3x_*.yaml`, `results/E3x/`), because the experiment name is part of each run's config hash; the charts and this page call them E3.

All runs use the fixed protocol from §3 of the plan:
- thinking mode on;
- sampling as recommended by each model's card: Qwen3 temperature 0.6, top-p 0.95, top-k 20, presence penalty 0; Qwen3.5 temperature 1.0, presence penalty 1.5;
- `max_tokens` 32,768 and context 40,960;
- the stratified task order with seed 2026 (5,000-task queue, MATH-500 first);
- per-task seed `1000·repeat + index`;
- answer taken from the last `\boxed{}` after `</think>`, together with the boxes directly before it that form one list (scorer version 2), and checked with math-verify.

## 2. Results

Numbers come from `figures/concurrency/runs.csv`, which `scripts/plot_results.py` builds from `results/`. S is the number of correct answers within 1 h. Every row is the mean of 3 one-hour runs; S is given as mean ± SD, the other columns as means.

### Qwen3-8B (KV cache at 48 GB: 220–225k tokens, 30.3–30.9 GiB)

| N | source | S | S(1800) | finished | accuracy on finished | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B0 | **54.0 ± 2.0** | 22 | 55 | 98 % | 82 | 43 | 2 % | 0 | 6.7 |
| 2 | E3 | 85.3 ± 3.8 | 46 | 89 | 96 % | 151 | 48 | 6 % | 0 | 4.1 |
| 4 | E3 | 183.7 ± 2.5 | 86 | 189 | 97 % | 295 | 51 | 10 % | 0 | 1.95 |
| 8 | E3 | 310.7 ± 12.7 | 159 | 320 | 97 % | 503 | 59 | 19 % | 0 | 1.19 |
| 16 | E3 | 521.7 ± 13.1 | 261 | 538 | 97 % | 823 | 73 | 35 % | 0 | 0.75 |
| **32** | E3 | **735.7 ± 18.9** | **365** | 755 | 97 % | **1,157** | 104 | 70 % | 4 | **0.55** |
| 64 | E3 | 655.0 ± 55.6 | 344 | 675 | 97 % | 1,059 | 273 | 97 % | 2,827 | 0.56 |
| 128 | E3 | 700.3 ± 31.6 | 350 | 721 | 97 % | 1,113 | 583 | 99 % | 4,947 | 0.54 |
| 256 | E3 | 678.0 ± 62.2 | 359 | 698 | 97 % | 1,093 | 1,243 | 99 % | 4,663 | 0.57 |

### Qwen3-14B (KV cache at 48 GB: 116–120k tokens, 17.7–18.3 GiB)

| N | source | S | S(1800) | finished | accuracy on finished | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B0 | **30.0 ± 1.0** | 15 | 30 | 99 % | 47 | 81 | 4 % | 0 | 13.3 |
| 2 | E3 | 58.3 ± 0.6 | 25 | 61 | 95 % | 93 | 70 | 9 % | 0 | 6.5 |
| 4 | E3 | 124.0 ± 8.9 | 59 | 128 | 97 % | 177 | 72 | 18 % | 0 | 3.1 |
| 8 | E3 | 224.7 ± 20.7 | 109 | 232 | 97 % | 322 | 85 | 31 % | 0 | 1.7 |
| 16 | E3 | 391.0 ± 6.6 | 195 | 401 | 97 % | 554 | 94 | 62 % | 18 | 1.00 |
| 32 | E3 | 489.3 ± 33.0 | 252 | 502 | 98 % | 697 | 174 | 94 % | 1,256 | 0.85 |
| 64 | E3 | 501.7 ± 19.6 | 269 | 513 | 98 % | 696 | 400 | 98 % | 2,919 | 0.79 |
| **128** | E3 | **522.7 ± 28.5** | **276** | 534 | 98 % | **728** | 797 | 99 % | 3,399 | **0.77** |
| 256 | E3 | 483.7 ± 37.0 | 258 | 495 | 98 % | 683 | 1,616 | 99 % | 2,838 | 0.84 |

From N = 32 to N = 128 the means (489–523) lie within about 1 SD (20–33) of each other, so for 14B the sweep shows a plateau with no single best N.

### Qwen3.5-9B (KV cache at 48 GB: 785k tokens in 27.3 GiB)

| N | source | S | S(1800) | finished | accuracy on finished | wrong / truncated | tok/s | median latency, s | mean KV use | preemptions | Wh / correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B0 | **24.3 ± 1.5** | 10 | 26 | 92 % | 0 / 2 | 80 | 82 | 1 % | 0 | 15.3 |
| 2 | E3 | 54.3 ± 0.6 | 22 | 58 | 94 % | 0 / 3 | 152 | 78 | 2 % | 0 | 6.3 |
| 4 | E3 | 116.0 ± 2.6 | 55 | 121 | 96 % | 0 / 5 | 296 | 76 | 5 % | 0 | 3.0 |
| 8 | E3 | 223.0 ± 8.5 | 112 | 231 | 97 % | 0 / 7 | 575 | 79 | 9 % | 0 | 1.66 |
| 16 | E3 | 389.7 ± 7.2 | 201 | 402 | 97 % | 0 / 12 | 984 | 88 | 18 % | 0 | 0.98 |
| 32 | E3 | 604.3 ± 12.9 | 303 | 628 | 96 % | 4 / 20 | 1,569 | 113 | 36 % | 0 | 0.66 |
| **64** | E3 | **897.7 ± 13.4** | 437 | 927 | 97 % | 4 / 25 | **2,236** | 152 | 70 % | 0 | **0.44** |
| 128 | E3 | 886.0 ± 31.2 | 453 | 913 | 97 % | 4 / 23 | 2,198 | 366 | 98 % | 7,228 | 0.47 |
| 256 | E3 | 882.0 ± 16.6 | **460** | 909 | 97 % | 5 / 21 | 2,181 | 874 | 99 % | 6,860 | 0.46 |

Mean answer length: 10.8k tokens in B0, 7.9k–9.3k in the sweep (Qwen3: 4.7k–5.9k; means over the repeats at each N). Most lost answers are truncations at 32,768 tokens; wrong answers are at most 5 per run on average (table above).

Qwen3.5-9B stores about 4× more tokens per GiB of KV cache than Qwen3-8B (≈ 36 vs 144 KiB per token). That fits a hybrid architecture in which only some layers keep a growing KV cache (plan §2.3).

### Quantisation (E1, E2)

One one-hour run per setting on the 5,000-task queue, 48 GB, at N = 1, a middle N (32 for 8B, 64 for 14B) and 4× that N. The BF16 column is the B0/E3 mean ± SD from the tables above. The answers of these 18 runs were committed on 2026-12-09; re-scoring them with scorer version 2 changes no answer. GPTQ follows in Phase 3. Charts: `uv run --group plots python scripts/plot_quantisation.py` → `figures/quantisation/`.

| Model | N | BF16 | FP8 weights (E1) | AWQ weights (E1) | FP8 KV cache (E2) |
|---|---|---|---|---|---|
| Qwen3-8B | 1 | 54.0 ± 2.0 | 67 | **106** | 56 |
| Qwen3-8B | 32 | 735.7 ± 18.9 | 827 | **925** | 848 |
| Qwen3-8B | 128 | 700.3 ± 31.6 | 863 | 825 | **1,293** |
| Qwen3-14B | 1 | 30.0 ± 1.0 | 54 | **86** | 28 |
| Qwen3-14B | 64 | 501.7 ± 19.6 | 715 | 806 | **864** |
| Qwen3-14B | 256 | 483.7 ± 37.0 | 810 | **893** | 626 |

| | Qwen3-8B | Qwen3-14B |
|---|---|---|
| weights, GiB: BF16 / FP8 / AWQ | 15.27 / 8.85 / 5.71 | 27.52 / 15.43 / 9.44 |
| KV cache, tokens: BF16 / FP8 / AWQ / FP8 KV | 220–225k / 268–271k / 290–294k / 444k | 116–120k / 195–198k / 234–238k / 227–234k |
| tok/s at N = 1: BF16 / FP8 / AWQ / FP8 KV | 82 / 128 / 182 / 84 | 47 / 81 / 123 / 48 |

Accuracy on finished tasks is 91–98 % in these runs. Smaller weights help in two ways: at N = 1 decoding reads fewer bytes per token (AWQ is 2.2–2.6× faster), and at high N the freed memory goes to the KV cache. FP8 KV cache does not speed up N = 1 but doubles the KV capacity of 8B, which pays off at N = 128 (S = 1,293, 1.8× the best BF16 mean).

### Speculative decoding and CPU offloading (E4, E5)

One run per setting; 3 repeats (mean ± SD) of the best setting and of the settings that were best before the grids were extended (MTP N = 32, k = 3; 14B offloading at N = 64). The draft model with k = 3 also has 3 repeats at N = 8 and 64, two of them from E6. The reference is the B0/E3 mean at the same N. Charts: `uv run --group plots python scripts/plot_speculative_offloading.py` → `figures/speculative_offloading/`.

E4, Qwen3-8B with the Qwen3-0.6B draft model or an EAGLE-3 head (k = tokens proposed per step):

| N | BF16 | draft model, k = 3 | draft model, k = 5 | draft model, k = 7 | EAGLE-3, k = 3 |
|---|---|---|---|---|---|
| 1 | 54.0 | **82** | 61 | 59 | 71 |
| 8 | 310.7 | 339.3 ± 20.4 | 349 | 350 | **418** |
| 32 | 735.7 | 574 | 589.3 ± 7.2 | 543 | **927.0 ± 7.5** |
| 64 | 655.0 | 598.0 ± 19.5 | 589 | 575 | **866** |

EAGLE-3 at N = 32 with other k, one run each: 925 with k = 2, 837 with k = 5.

E4, Qwen3.5-9B with its built-in MTP head:

| N | BF16 | k = 1 | k = 2 | k = 3 | k = 5 | k = 7 |
|---|---|---|---|---|---|---|
| 1 | 24.3 | 36 | 46 | 56 | **57** | 50 |
| 8 | 223.0 | 275 | 318 | 350 | **386** | 368 |
| 32 | 604.3 | 653 | 813 | 868 ± 12 | **869** | 839 |
| 64 | **897.7** | 708 | 812 | 892 ± 9 | 882 | 831 |
| 128 | 886.0 | – | – | **891** | – | – |

E5, CPU offloading (12 GB of Qwen3-8B, 22 GB of Qwen3-14B):

| N | 8B offload | 8B BF16 | 14B offload | 14B BF16 |
|---|---|---|---|---|
| 1 | 2 | 54 | 2 | 30 |
| 32 | 37 | 736 | **34 ± 0** | 489 |
| 64 | 63 | 655 | 29.7 ± 1.5 | 502 |
| 128 | **84.7 ± 7.2** | 700 | 25 | 523 |
| 256 | 5 | 678 | 6 | 484 |

Speculative decoding spends spare compute: it pays off while the GPU is memory-bandwidth-bound at low N and stops paying once batching already fills the GPU. The draft model also takes KV memory from the main model, so with Qwen3-8B it loses from N = 32 on. The EAGLE-3 head is the exception (section 3, point 12). MTP on Qwen3.5-9B needs no extra model and stays on a par with BF16 at N = 64–128. CPU offloading streams the offloaded weights over PCIe at every step, so S drops by 88–99 % at every N.

### Memory sensitivity (E7)

Each configuration at 86 GB (Qwen3-8B, Qwen3-14B) or 24 GB (Qwen3-14B) is compared with its own runs at 48 GB, where they exist. `uv run --group plots python scripts/plot_e7.py` writes the table [`figures/e7/table.md`](../figures/e7/table.md) and two charts of S and KV-cache use against N, `score_86gb.png` and `score_24gb.png`.

### Charts

To make the charts, run `uv run --group plots python scripts/plot_results.py`, which writes them to `figures/concurrency/`:

| File | Shows |
|---|---|
| `00_repeats_mean_sd.png` | every configuration (all have 3 repeats): mean, ±1 SD and each repeat for S, S(1800), tasks finished, accuracy, throughput, latency, output length, Wh per correct, each on its own scale |
| `00b_repeats_over_time.png` | S(t) of those configurations: mean line, ±1 SD band, thin line per repeat |
| `01_score_vs_N.png` | S and S(1800) vs N; points = mean, error bars = ±1 SD over the 3 repeats |
| `02_correct_over_time.png` | cumulative correct answers during the hour, one line per N: mean of the 3 repeats, band ±1 SD |
| `03_throughput_vs_N.png` | generated tokens/s vs N (mean, ±1 SD) |
| `04_latency_vs_N.png` | per-task latency, median and p95 (mean over repeats, ±1 SD) |
| `05_kv_usage_over_time.png` | KV-cache usage over the hour in 30 s bins, per model × N: mean of the 3 repeats, band ±1 SD |
| `06_status_breakdown.png` | outcomes of the started tasks, one panel per model, baseline apart from the sweep |
| `07_accuracy_by_level.png` | accuracy by MATH level, each model at its best N by mean S: mean of the 3 repeats, ±1 SD |
| `08_energy_per_correct.png` | GPU energy per correct answer (mean, ±1 SD) |
| `09_output_len_by_level.png` | reasoning length by level: median generated tokens per run, mean over all runs of the model (every N and repeat), ±1 SD over those runs |

## 3. What we learned

1. **Batching is by far the biggest lever.** From N = 1 to the best N, S grows **13.6×** for 8B (54 → 736), **17.4×** for 14B (30 → 523) and **36.9×** for Qwen3.5-9B (24 → 898). Throughput grows 14× for 8B, 15× for 14B and 28× for Qwen3.5-9B, whose answers are also shorter in the sweep than in B0. Decoding is memory-bandwidth-bound, so one weight read serves N sequences (plan §2.2).
2. **S stops growing once the KV cache is full (H2).** All points have 3 repeats.
   - 8B: at N = 32 the KV cache is 70 % full on average and almost nothing is preempted (4 per run); S = 736 ± 19. At N = 64 the cache is full (97 %), vLLM preempts and recomputes requests about 2,800 times, and S drops to 655 ± 56. N = 128 and 256 (700 ± 32, 678 ± 62) stay below N = 32. N\* = 32 is clear.
   - 14B: the cache is already 94 % full at N = 32. From N = 32 to 128, S is a plateau (489–523, SD 20–33); the highest mean is at N = 128 (523 ± 29), but N = 64 (502 ± 20) is within 1 SD. N = 256 drops to 484 ± 37.
   - Qwen3.5-9B: the cache is 70 % full at N = 64 with no preemption (S = 898 ± 13). At N = 128 and 256 it is full (98–99 %), vLLM preempts about 7,000 times per run, and S stays on a plateau: 886 ± 31 and 882 ± 17.
   - So under the 48 GB budget the KV cache is full for 8B from N = 64, for 14B from N = 32 and for Qwen3.5-9B from N = 128. This agrees with the plan's estimate of N ≈ 40 for 8B and N ≈ 20 for 14B (plan §7.1), which assumed 5k tokens per sequence: at N = 32 an 8B sequence holds about 4.9k tokens of KV cache on average (70 % of 220–225k tokens over 32 sequences).
   - Past the memory limit the runs also vary more: for 8B the SD of S is 2–19 up to N = 32 and 32–62 above it.
3. **The 500-task queue was too short.** On it, N = 32 finished all 500 tasks before the hour ended (8B in 43 min, 14B in 57 min), so S was capped at about 96 % × 500 ≈ 480 and fast configurations looked the same. On the 5,000-task queue the same configurations reach S = 489 ± 33 (14B) and 736 ± 19 (8B).
4. **Higher N raises latency.** Median per-task latency stays around 40–110 s up to N = 32 for 8B, then grows to about 10 min at N = 128 and 21 min at N = 256, because each sequence gets a smaller share of the GPU and is preempted more.
5. **Quality does not depend on N.** For Qwen3, accuracy on finished tasks is 95–98 % at every N > 1 (98–99 % for B0, which finishes only the first 30–55 tasks of the order), truncation (hitting `max_tokens`) is at most 5 tasks per run, and no run had a parse error. Qwen3.5-9B stays at 94–97 % for N > 1 (92 % in B0); it loses up to 27 answers per run to truncation and had one parse error in its 27 runs. No run had a server error.
6. **Under the time budget 14B solves fewer tasks than 8B.** 14B is 1.7× slower than 8B (47 vs 82 tok/s at N = 1) and at most about 1 point more accurate, so 8B solves more tasks at every N (736 vs 523 at each model's best N). Qwen3.5-9B, which needs about 4× less KV cache per token, overtakes 8B from N = 64 on (898 vs 655), although it loses at N ≤ 32.
7. **Energy.** Batching cuts GPU energy per correct answer about 12× for 8B (6.7 → 0.55 Wh), 17× for 14B (13.3 → 0.77 Wh) and 35× for Qwen3.5-9B (15.3 → 0.44 Wh).
8. **Qwen3.5-9B writes answers about twice as long as Qwen3.** It decodes as fast as Qwen3-8B (80 vs 82 tok/s at N = 1), so it finishes half as many tasks (26 vs 55) and S is 24 instead of 54. In B0 it never answers wrongly: everything it loses is 2 answers per run that hit `max_tokens` (32,768, the card's recommendation; its 81,920 for hard math does not fit the 40,960 context). Because its KV cache per token is about 4× smaller, it gains more from concurrency than Qwen3: the sweep confirms this, with S = 898 at N = 64 (point 1). Its throughput at N = 64 (2,236 tok/s) is about twice the best of Qwen3-8B (1,157 tok/s), which more than makes up for the longer answers.
9. **Runs are reproducible.** Across the three B0 repeats, S varies by only ±2.0 for 8B, ±1.0 for 14B and ±1.5 for Qwen3.5-9B (SD). In the sweep the SD of S is at most about 9 % of the mean at any N (8B at N = 256: 678 ± 62; 14B at N = 8: 225 ± 21).
10. **Quantisation frees memory for the KV cache.** Every technique that frees GPU memory (FP8 or AWQ weights, FP8 KV cache) raises S at high N, because the freed memory becomes KV cache and pushes the point where preemption starts to a higher N. Weight quantisation also speeds up N = 1, because decoding reads fewer bytes per token. These are single runs, so differences below about 2 SD of the BF16 runs at the same N (2–4 tasks at N = 1, 38–74 at the higher N) are not conclusive.
11. **Techniques that add work help only where the GPU idles.** Speculative decoding (E4) gains at N = 1–8 and loses or breaks even once batching fills the GPU. CPU offloading (E5) makes every step wait for PCIe and is never worth it under this budget: memory saved this way costs far more speed than the extra KV cache gains.
12. **An EAGLE-3 head is the exception to point 11 (E4):** it pays off at every N tested. It is a single layer that reads the hidden states of Qwen3-8B, so it leaves more KV cache than a separate draft model (200k instead of 121k tokens). At N = 32 vLLM preempts about 300 times per run instead of 1,600, and S is 927 ± 8 instead of 574 (both k = 3).
13. **When the model does not fit, quantise it (E7).** At 24 GB the best AWQ setting of Qwen3-14B (N = 16, S = 735 ± 33) solves 29 times as many tasks as the best offloading setting (N = 64, S = 25 ± 2), and more than BF16 with twice the memory (523 ± 29 at 48 GB).

## 4. Why every result counts as a 5,000-task run

- **The queue:** `data/math5000_order.json` contains the committed MATH-500 order in positions 0–499, unchanged, followed by the other 4,500 problems of the MATH test split. Those come from OpenAI PRM800K (MIT), are stratified the same way, and are listed by id only.
- **Why B0 still counts:** a run that never gets past task 500 sees exactly the same tasks, order and seeds on either queue. So B0 (never past ~60 tasks), which ran on the 500-task queue, is identical to a 5,000-task run and is reported as such.
- **What was dropped:** E3 runs that used up all 500 tasks (capped S) are not reported. E3 runs at an N that has an E3x run were removed from `results/`; they remain in git history (commit `0784915`). Since 2026-12-06 every N has 3 E3x runs, so the last five E3 runs (8B N = 2, 4; 14B N = 2, 4, 8) were removed too (plan §13); the sweep now consists only of runs stored as `E3x`.
- **The problem texts are not committed.** Each machine downloads them with `scripts/fetch_math_extra.py`: the original MATH dataset was taken down from Hugging Face after a DMCA notice, so we don't redistribute it. The generated answers (`outputs.jsonl.gz`), which often restate the problem, are committed in the public repository (decision log, 2026-12-08).

The rule is recorded in the plan's decision log (§13, 2026-11-29); `scripts/plot_results.py` applies it automatically.

## 5. Deviations from the plan and incidents

| What | Why | Effect |
|---|---|---|
| `VLLM_USE_FLASHINFER_SAMPLER=0` in every run (decision log, 2026-11-27) | FlashInfer has no ready kernels for this GPU on Eden, and vLLM crashed at start-up | same sampling parameters; vLLM's own sampler; identical for all runs |
| Per-job private `TMPDIR` | vLLM's lock files in `/tmp` clashed with another user's job on the same node, so the first Qwen3.5-9B B0 job failed | none on results; the job was resubmitted |
| Sampling settings per model (decision log, 2026-11-29) | Qwen3.5-9B with the Qwen3 settings (temperature 0.6, presence penalty 0) fell into endless repetition: 7 of 12 finished answers hit 32,768 tokens, mostly on level 1–2 problems, S = 5. Its model card recommends temperature 1.0 and presence penalty 1.5 for thinking mode | Qwen3 runs unchanged; Qwen3.5 rerun with its own settings. The looping run is kept on Eden as a diagnostic and not reported. |
| Scorer version 2; every run existing at the time re-scored (`scripts/rescore.py`, decision log 2026-11-28 and 2026-11-29); all later runs were scored with version 2 by the runner | version 1 scored only the last `\boxed{}`, so list answers written as `\boxed{-2}, \boxed{1}` counted as wrong (e.g. MATH-500 `intermediate_algebra/1102`, `/428`, `/1388`, `/662`). Separately, on Windows math-verify's timeout fails and every answer was scored wrong; version 2 verifies without a timeout there | first 20 runs: +34 correct answers (+0 to +4 per run); runs reported on 2026-11-29: +33 (+0 to +5 per run); none lost; N\* unchanged. Timing, throughput, memory and energy unchanged. |
| 5,000-task queue for every scored run (decision log, 2026-11-27 and 2026-11-29) | the 500-task queue capped fast configurations (section 3, point 3) | earlier non-saturated runs stay valid; saturated ones are not reported |
| E1/E2 answers committed late | the `outputs.jsonl.gz` of the 18 quantisation runs reached the repository on 2026-12-09, after the analysis | re-scoring all 18 changes no answer, so no number changes |
| Stage 1 calibration (untimed run at N = 64, 0.90 memory) not run as a separate stage (decision log, 2026-11-28) | lack of time before the baseline deadline | its outputs came from the real runs: KV capacity at 48 GB from the server logs; truncation and parse-error rates from the scored runs; the per-model accuracy ceiling (plan §5.3) from the early E3 runs that finished all 500 tasks: about 96 % for 8B and 97 % for 14B. |

## 6. Next steps

| Step | Who / when |
|---|---|
| Update the two notebooks for the 5,000-task runs (B0 + E3 of Qwen3-8B/14B, MATH-500 answers) | done 2026-12-08; all 49 problems with wrong answers are read and described |
| Concurrency sweep with 3 repeats at every N ∈ {2, …, 256} for all three models (E3, stored as `E3x`) | done 2026-12-06 |
| N\* for 14B in the technique sweeps: N = 64 (used by E1, E2 and E5), within 1 SD of the best mean at N = 128 on the plateau N = 32–128 (plan §13, 2026-12-06) | decided 2026-12-06 |
| **B1** = B0 at N\*, 3 repeats (plan §5.2) | covered by the 3 E3 runs at each model's N\* |
| E4/E5 on the extended grids, with 3 repeats of the best setting (plan §13, 2026-12-07; charts in `figures/speculative_offloading/`) | done 2026-12-07 |
| E3 run of Qwen3-14B at N = 256, as the reference for E5 at 4·N\* | done (3 repeats, S = 484 ± 37) |
| E1: FP8 and AWQ weight quantisation; E2: FP8 KV cache (1 run per setting) | done 2026-12-01 |
| E1: GPTQ weight quantisation | Phase 3 |
| E1/E2: repeats | Phase 3 |
| E6 joint configurations: factorial grid weights × KV cache × draft model for Qwen3-8B/14B, N ∈ {8, 64}, 3 repeats (plan §8.2; charts in `figures/e6/`) | done 2026-12-26 |
| J2 (Qwen3.5-9B, MTP + FP8 KV) and J3 (Qwen3-14B, INT4 vs. offloading) | out of scope of E6 (plan §13, 2026-12-26) |
| E7 memory sensitivity checks (plan §7.6) | done 2027-01-02 |

## 7. How to look at the data yourself

```bash
git pull
uv sync --group plots
uv run python scripts/rescore.py                      # must print "would change 0 task(s)"
uv run --group plots python scripts/plot_results.py   # charts + runs.csv -> figures/concurrency/
uv run --group plots python scripts/plot_quantisation.py              # E1/E2 -> figures/quantisation/
uv run --group plots python scripts/plot_speculative_offloading.py    # E4/E5 -> figures/speculative_offloading/
uv run --group plots python scripts/plot_e7.py                        # E7 -> figures/e7/
uv run python scripts/runtime_table.py                # runtime and memory -> figures/runtime_memory.csv
uv run python scripts/latex_tables.py                 # report tables -> figures/tables/*.tex
```

The data analysis and the error analysis are notebooks committed with their outputs: [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) and [`notebooks/error_analysis.ipynb`](../notebooks/error_analysis.ipynb). They analyse B0 and the E3 sweep of Qwen3-8B and Qwen3-14B (54 runs; the EDA also reads the three B0 runs of Qwen3.5-9B), restricted to the MATH-500 answers, and run on the current `results/`.

To read the generated chain of thought of a run:
```bash
gzip -dc results/E3x/<run_id>/outputs.jsonl.gz | python3 -c "
import json,sys
for l in sys.stdin:
    d=json.loads(l); print('=====', d['pos'], d['unique_id'], d['finish_reason']); print(d['reasoning'] or d['content'])
" | less
```
The meaning of every file is in [`REPO_GUIDE.md`](REPO_GUIDE.md#run-outputs).
