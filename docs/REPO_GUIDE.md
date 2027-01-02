# Repository guide

What is where in this repo, how to set everything up from scratch, how a run works, and what every output file contains. The research design is in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md); the current results are in [`PROGRESS.md`](PROGRESS.md).

**Contents:**
[Setup from scratch](#setup-from-scratch) ·
[Layout](#layout) ·
[Where things run](#where-things-run) ·
[How one run works](#how-one-run-works) ·
[Run outputs](#run-outputs) ·
[Copying results](#copying-new-results-from-eden-and-committing-them-laptop) ·
[Development](#development)

## Setup from scratch

Follow this once per person. You end up with the repo on your laptop and on Eden, and can submit your own runs. Details on the cluster are in [`cluster/EDEN.md`](../cluster/EDEN.md).

### 0. What you need first

- **Accounts.** An Eden account and a faculty bastion account (`ssh.mini.pw.edu.pl`), from the admin's welcome email. The two usernames can differ.
- **Slurm account.** The name of our course Slurm account, also in the welcome email. Ask a teammate if unsure.
- **GitHub access.** Ask the repo owner to add your GitHub account as a collaborator.
- **On your laptop:** `git`, an SSH key (`~/.ssh/id_ed25519`), and [uv](https://docs.astral.sh/uv/):
  `curl -LsSf https://astral.sh/uv/install.sh | sh`.

### 1. Laptop: get the code

```bash
git clone git@github.com:kateqwerty001/efficient-llm-inference.git
cd efficient-llm-inference
uv sync                    # Python 3.12 environment in .venv (on macOS vLLM is skipped by design)
uv run pytest -q           # all tests must pass
```

### 2. Laptop: SSH access to Eden

Add the two hosts to your **own** `~/.ssh/config`, with your own usernames. The full block is in [`cluster/EDEN.md` §1](../cluster/EDEN.md#1-ssh-config-local-machine-never-committed): a host `mini-bastion` for `ssh.mini.pw.edu.pl`, and a host `eden` with `ProxyJump mini-bastion`. Then set up passwordless login:

```bash
ssh-copy-id mini-bastion   # bastion password, once
ssh-copy-id eden           # Eden password, once
ssh eden 'hostname'        # must work without a password
```

All our scripts refer to the cluster only by the alias `eden`.

### 3. Eden: GitHub key, uv and the repo

```bash
ssh eden
ssh-keygen -t ed25519 -C "eden-github"     # a separate key for Eden; don't forward your laptop's key
cat ~/.ssh/id_ed25519.pub                  # add it on GitHub: Settings -> SSH and GPG keys
ssh -T git@github.com                      # must greet you by your GitHub name

curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv into ~/.local/bin
exec bash                                          # reload PATH

mkdir -p ~/projects && cd ~/projects
git clone git@github.com:kateqwerty001/efficient-llm-inference.git
cd efficient-llm-inference
```

Keep `~/.bashrc` on Eden minimal: no conda "initialize" block and nothing interactive. Otherwise Slurm jobs fail with `user env retrieval failed`.

### 4. Eden: personal settings (`.env`)

```bash
cp .env.example .env && chmod 600 .env
nano .env
```

| Setting | What to do |
|---|---|
| `SBATCH_ACCOUNT`, `SLURM_ACCOUNT`, `SALLOC_ACCOUNT` | **required**: our course Slurm account, the same value in all three. `sacctmgr show assoc user=$USER format=account` lists the accounts you have. |
| `MAIL_USER` | optional: your e-mail for job start / end / fail notifications |
| `WANDB_*` | optional: live monitoring. Leave `WANDB_MODE=disabled` if you don't use W&B. |
| `HF_TOKEN` | leave empty: our models are public, and the cluster has no privacy |

`.env` is gitignored, so never commit it. A missing account is the usual reason for `AssocMaxSubmitJobLimit` when submitting.

### 5. Eden: environment, data and models

Run these on the login node, without a GPU. They download several GB, so expect 20–40 minutes in total.

```bash
cd ~/projects/efficient-llm-inference && source cluster/env.sh    # must print account=<our account>
uv sync                                         # vLLM + PyTorch into .venv (slow on Lustre; be patient)
uv run --no-sync pytest -q                      # all tests must pass

uv run --no-sync python scripts/fetch_math_extra.py      # 4,500 extra MATH problems (queue of every run but B0)
uv run --no-sync python scripts/make_order_5000.py --check   # must print "order file matches"

# models at the exact pinned revisions (from configs/B0_*.yaml), into ~/.cache/huggingface
uv run --no-sync hf download Qwen/Qwen3-8B    --revision b968826d9c46dd6066d109eabc6255188de91218
uv run --no-sync hf download Qwen/Qwen3-14B   --revision 40c069824f4251a91eefaf281ebe4c544efd3e18
uv run --no-sync hf download Qwen/Qwen3.5-9B  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a
# draft model for E4 (configs/E4_qwen3-8b_draft.yaml)
uv run --no-sync hf download Qwen/Qwen3-0.6B  --revision c1899de289a04d12100db370d81485cdf75e47ca
# drafters for E4 in Phase 3 (configs/E4_qwen3.5-9b_draft.yaml, configs/E4_qwen3-8b_eagle3.yaml)
uv run --no-sync hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17
uv run --no-sync hf download RedHatAI/Qwen3-8B-speculator.eagle3 --revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4
# quantised checkpoints for E1 (configs/E1_*.yaml)
uv run --no-sync hf download Qwen/Qwen3-8B-FP8   --revision 220b46e3b2180893580a4454f21f22d3ebb187d3
uv run --no-sync hf download Qwen/Qwen3-8B-AWQ   --revision 4da05a8edb55c6046cce958586c33b61da07bb79
uv run --no-sync hf download Qwen/Qwen3-14B-FP8  --revision 9a283b4a5efbc09ce247e0ae5b02b744739e525a
uv run --no-sync hf download Qwen/Qwen3-14B-AWQ  --revision 31c69efc29464b6bb0aee1398b5a7b50a99340c3
```

The first four models take about 16, 30, 20 and 1.5 GB, the two Phase 3 drafters about 4 GB and the four E1 checkpoints about 42 GB together. Check your quota with `lfs quota -hp $(id -u) /mnt/evafs`; the limit is 200 GiB.

### 6. Eden: first test run

A short run with only 20 tasks and a 15-minute budget, to check that everything works before using full hours:

```bash
cluster/submit.sh 01:15:00 configs/B0_qwen3-8b.yaml --set experiment=smoke \
    --set run.limit_tasks=20 --set run.budget_s=900 --set run.concurrency=4
squeue --me                          # PD = waiting, R = running
tail -f logs/slurm-<jobid>-*.log     # Ctrl+C to stop watching (the job keeps running)
```

What to expect:
- **Start-up.** The first start of a model on a node takes up to ~30 min: vLLM compiles and caches kernels in `~/.cache/vllm`. In our runs the server start-up took 2–30 min (median about 6 min, under 20 min in 94 % of the runs), and 11–26 min with CPU offloading (E5).
- **Success.** The log ends with `== done ...: S=... finished=...`, and `results/smoke/<run_id>/` contains `summary.json`.
- **Clean up.** Delete smoke results afterwards; they are not part of the study:
  `rm -rf results/smoke ~/runs/efficient-llm-inference/outputs/smoke`.

### 7. Running real experiments

Every run is defined by a config plus command-line overrides; see [How one run works](#how-one-run-works) below. Before submitting:
- **Coordinate with the team.** Check what's already done in [`PROGRESS.md`](PROGRESS.md) and agree who runs what, so nobody duplicates a run.
- **Set the time limit.** Allow about 100 min per run (the 1-hour budget, the server start-up and a margin), plus 30 min if the model has not been started on that node before (cold compile cache). Jobs cannot be extended once submitted; a job that hits its limit is killed and its last run is lost.
- **Count your jobs.** The limit is 20 submitted jobs per person; `--grid` and `--repeats` pack several runs into one job.
- **Don't edit code on Eden.** Change it on your laptop, push, then `git pull` on Eden. The protocol settings in `configs/base.yaml` and the order files are fixed (plan §3); changes go through the team and the decision log (plan §13).

## Layout

```
efficient-llm-inference/
├── README.md                 project summary, research questions, licence
├── LICENSE                   MIT (our code and docs)
├── pyproject.toml, uv.lock   Python environment (uv); vLLM 0.33.0 pinned, Linux only
├── .env.example              template for the personal, gitignored .env (Slurm account, e-mail, ...)
│
├── docs/
│   ├── EXPERIMENT_PLAN.md    the protocol: fixed settings (§3), task order (§4), baselines (§5),
│   │                         metrics (§6), techniques (§7), run matrix (§9), decision log (§13)
│   ├── PROGRESS.md           what has been run and what it shows
│   └── REPO_GUIDE.md         this file
│
├── src/llm_inference/        the benchmark code (installed as package `llm_inference`)
│   ├── runner.py             entry point: one run = start vLLM, run the 1-hour budget, save everything
│   ├── server.py             starts / stops the local vLLM OpenAI-compatible server
│   ├── scoring.py            answer extraction (last \boxed{} after </think>, or a list of
│   │                         adjacent ones) + math-verify equivalence; SCORER_VERSION
│   ├── metrics.py            1-second sampler: vLLM /metrics, GPU (NVML), host RAM -> timeseries.csv
│   └── config.py             YAML configs with inheritance (base:), --set overrides, config hash
│
├── configs/                  one YAML file per experiment family
│   ├── base.yaml             the fixed protocol: server, generation and run settings shared by all runs
│   ├── B0_qwen3-8b.yaml      model id + pinned revision, N = 1 (baseline B0)
│   ├── B0_qwen3-14b.yaml
│   ├── B0_qwen3.5-9b.yaml    also sets Qwen3.5's own sampling (temperature 1.0, presence_penalty 1.5)
│   ├── E3x_qwen3-8b.yaml     concurrency sweep on the 5,000-task queue (set N with --set / --grid)
│   ├── E3x_qwen3-14b.yaml
│   ├── E3x_qwen3.5-9b.yaml   the same for Qwen3.5-9B (its own sampling; longer start-up timeout)
│   ├── E1_qwen3-8b_fp8.yaml  FP8 weights, BF16 KV cache
│   ├── E1_qwen3-8b_awq.yaml  AWQ INT4 weights, BF16 KV cache
│   ├── E1_qwen3-14b_fp8.yaml
│   ├── E1_qwen3-14b_awq.yaml
│   ├── E2_qwen3-8b_fp8.yaml  BF16 weights, FP8 KV cache
│   ├── E2_qwen3-14b_fp8.yaml
│   ├── E4_qwen3-8b_draft.yaml    speculative decoding, Qwen3-0.6B draft model (server.speculative)
│   ├── E4_qwen3-8b_eagle3.yaml   speculative decoding with an EAGLE-3 head
│   ├── E4_qwen3.5-9b_mtp.yaml    speculative decoding with Qwen3.5's own MTP layer (5,000-task queue)
│   ├── E4_qwen3.5-9b_draft.yaml  speculative decoding, Qwen3.5-0.8B draft model (not run, plan §7.4)
│   ├── E5_qwen3-8b.yaml      CPU offloading, 12 GB of weights in host RAM (server.cpu_offload_gb)
│   ├── E5_qwen3-14b.yaml     CPU offloading, 22 GB
│   ├── E6_qwen3-<size>_<weights>_<kv>[_draft].yaml   joint configurations: weights × KV cache × draft model (15 files)
│   └── E7_qwen3-<size>_<budget>_<technique>.yaml     other memory budgets: 24 GB (AWQ, offloading), 86 GB (AWQ or FP8 weights + FP8 KV cache) (5 files)
│
├── data/
│   ├── math500/              MATH-500 problems + gold answers (MIT, LICENSE next to them)
│   ├── math500_order.json    fixed stratified task order of the 500 tasks (seed 2026)
│   ├── math5000_order.json   extended order: the same 500 first, then 4,500 more MATH test problems
│   └── math_extra/           (gitignored) the 4,500 extra problems, downloaded per machine
│
├── scripts/
│   ├── fetch_math500.py      downloads MATH-500 (already committed in data/math500/)
│   ├── make_order.py         builds / checks data/math500_order.json, prints the balance table
│   ├── fetch_math_extra.py   downloads the 4,500 extra problems (PRM800K, SHA-256 checked)
│   ├── make_order_5000.py    builds / checks data/math5000_order.json
│   ├── rescore.py            re-scores finished runs from their saved outputs (no GPU; dry run
│   │                         by default, --write to apply; runs without saved outputs are skipped)
│   ├── runtime_table.py      runtime and memory of every run -> figures/runtime_memory.csv; prints
│   │                         the baseline per model and the runs with a technique per setting
│   ├── latex_tables.py       LaTeX tables for the report (B0, concurrency sweep, runtime) -> figures/tables/
│   ├── plot_results.py       B0 and concurrency-sweep charts + runs.csv -> figures/concurrency/
│   │                         (needs `--group plots`; which runs: plan §13)
│   ├── plot_speculative_offloading.py   E4/E5 vs the runs without the technique at the same N
│   │                         -> figures/speculative_offloading/ (one figure per experiment and model)
│   ├── plot_quantisation.py  E1/E2 vs BF16 (B0 and E3x) at the same N -> figures/quantisation/
│   ├── plot_e6.py            E6 factorial grid (with the E1/E2/E3x/E4 cells it reuses): table,
│   │                         runs.csv, cells.csv and charts -> figures/e6/
│   └── plot_e7.py            E7 at 86 GB and 24 GB against 48 GB: table and charts -> figures/e7/
│
├── notebooks/                committed with outputs; both use B0 and E3x of Qwen3-8B and Qwen3-14B
│   │                         (the EDA also the three B0 runs of Qwen3.5-9B)
│   ├── eda.ipynb             exploratory data analysis: MATH-500 composition and lengths,
│   │                         duplicates and leakage, comparison with the rest of the MATH test
│   │                         split, task order, the baseline B0 (problems and time per hour,
│   │                         all three models), generated length and KV-cache demand
│   └── error_analysis.ipynb  wrong and truncated answers to MATH-500 problems: error types with
│                             counts, every failed problem with what went wrong, cost of the errors
│
├── cluster/
│   ├── EDEN.md               how to connect to and use the Eden cluster
│   ├── env.sh                per-shell environment (reads .env; storage paths; per-job TMPDIR)
│   ├── submit.sh             submit a run to Slurm (partition student, only nodes stud-2/stud-3)
│   └── slurm/run.sbatch      the Slurm job script (1 GPU, 8 CPUs, 64 GB RAM)
│
├── tests/                    pytest: scorer edge cases, task order, end-to-end runner with a fake server,
│                             vLLM command line and shutdown, technique configs (each differs from its
│                             reference only in the technique), re-scoring, runtime table
│
├── results/                  committed run results, one folder per run (see "Run outputs")
├── figures/                  charts and tables made by scripts/, one folder per experiment group
│   ├── concurrency/          B0 and the concurrency sweep (E3, E3x): scripts/plot_results.py
│   ├── quantisation/         E1 and E2: scripts/plot_quantisation.py
│   ├── speculative_offloading/  E4 and E5: scripts/plot_speculative_offloading.py
│   ├── e6/                   E6, weights × KV cache × draft model: scripts/plot_e6.py
│   ├── e7/                   E7, memory sensitivity: scripts/plot_e7.py
│   ├── tables/               LaTeX tables for the report: scripts/latex_tables.py
│   └── runtime_memory.csv    runtime and memory of every run: scripts/runtime_table.py
├── logs/                     (gitignored) Slurm job logs
└── outputs/                  (gitignored) local copies of raw outputs
```

## Where things run

| Where | What you do there |
|---|---|
| **Laptop** | edit code, run tests, commit and push; copy results from Eden; make charts |
| **Eden** (Slurm cluster, 1× NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB per job) | `git pull`, then submit jobs. Never edit code there. Models live in the Hugging Face cache in your home; raw outputs in `~/runs/efficient-llm-inference/` |

Setup and SSH: [`cluster/EDEN.md`](../cluster/EDEN.md). Personal settings (Slurm account, e-mail) go in `.env`, which is never committed.

## How one run works

```
cluster/submit.sh 05:00:00 configs/B0_qwen3-8b.yaml --repeats 0,1,2
        │  sbatch on stud-2/stud-3, 1 GPU
        ▼
cluster/slurm/run.sbatch ──► python -m llm_inference.runner CONFIG [args]
        │
        ├─ load config (base.yaml + model file + --set/--grid overrides), compute config hash
        ├─ start vLLM server (48 GB = gpu_memory_utilization 0.50), wait until healthy
        ├─ start metrics sampler (1 sample/s)
        ├─ 1-hour budget: N workers take tasks in the fixed order, stream answers, score them live
        │    task finished after 1 h -> timeout; never sent -> not_started
        ├─ stop server, write tasks.jsonl + summary.json
        └─ next repeat / next grid value (fresh server each time)
```

Runner options:

| Option | Example | Meaning |
|---|---|---|
| `--repeats` | `--repeats 0,1,2` | repeat ids; the per-task seed is `1000·repeat + index` |
| `--set` | `--set run.concurrency=16` | override any config value |
| `--grid` | `--grid run.concurrency=16,32,64` | several values in one job, one after another |
| `--base-url` | `--base-url http://127.0.0.1:8000` | use an already running server (for debugging) |

On Eden:
```bash
cd ~/projects/efficient-llm-inference && git pull && source cluster/env.sh
cluster/submit.sh 05:00:00 configs/B0_qwen3-8b.yaml --repeats 0,1,2                        # B0, 3 runs
cluster/submit.sh 01:45:00 configs/E3x_qwen3-8b.yaml --set run.concurrency=16              # one concurrency point
cluster/submit.sh 05:00:00 configs/E3x_qwen3-8b.yaml --grid run.concurrency=32,64,128      # 3 points in one job
cluster/submit.sh 05:00:00 configs/E3x_qwen3-8b.yaml --set run.concurrency=32 --repeats 1,2  # 2 more repeats
squeue --me                                    # your jobs
tail -f logs/slurm-<jobid>-*.log               # live log of a job
```
**Techniques as config keys.** Each inference technique is one optional key under `server:`, turned into its vLLM flag by `technique_args` in `server.py`. A missing or `null` key leaves the technique off, so configs that do not use it (and their config hashes) are unchanged, and a joint configuration (E6) simply sets several keys.

| Key | vLLM flag | Example override |
|---|---|---|
| `server.speculative` (dict) | `--speculative-config <json>` | `--grid server.speculative.num_speculative_tokens=3,5,7` |
| `server.cpu_offload_gb` | `--cpu-offload-gb` | `--set server.cpu_offload_gb=12` |

For these runs `summary.json` gets a `speculative` block (acceptance rate, mean acceptance length) or an `offload` block (peak server RAM, mean PCIe traffic). Offloading runs need more host RAM than the default 64 GB job: `SBATCH_MEM_PER_NODE=128G cluster/submit.sh ...`. Charts of E4/E5 against the runs without the technique at the same model and N (B0 at N = 1, E3x above): `uv run --group plots python scripts/plot_speculative_offloading.py`, which writes `figures/speculative_offloading/` (`runs.csv`, `e4_<model>.png`, `e5_<model>.png`).

Allow about 100 min per run in the time limit: the 1-hour budget plus the server start-up (median about 6 min in our runs, up to 30 min for the first start of a model on a node, 11–26 min with CPU offloading). Limits: 20 submitted jobs per person.

### Quantisation experiments (E1 and E2)

The quantisation configs inherit the E3x protocol: the 5,000-task queue, the 1-hour budget and the 48 GB memory budget. E1 replaces the BF16 weights by the official FP8 or AWQ (INT4) checkpoint of the same model; E2 keeps the BF16 weights and stores the KV cache in FP8 (E4M3). `tests/test_quantisation.py` checks that nothing else differs from E3x. FP8 weights need the CUDA compiler set-up in [`cluster/EDEN.md`](../cluster/EDEN.md#10-cuda-toolchain-compatibility-for-fp8-quantisation).

The 18 runs (2026-11-30 to 2026-12-01, one repeat each) used N = 1, the best N known at the time (N\* = 32 for Qwen3-8B, 64 for Qwen3-14B) and 4·N\*:

```bash
cluster/submit.sh 05:00:00 configs/E1_qwen3-8b_fp8.yaml  --grid run.concurrency=1,32,128
cluster/submit.sh 05:00:00 configs/E1_qwen3-8b_awq.yaml  --grid run.concurrency=1,32,128
cluster/submit.sh 05:00:00 configs/E2_qwen3-8b_fp8.yaml  --grid run.concurrency=1,32,128
cluster/submit.sh 05:00:00 configs/E1_qwen3-14b_fp8.yaml --grid run.concurrency=1,64,256
cluster/submit.sh 05:00:00 configs/E1_qwen3-14b_awq.yaml --grid run.concurrency=1,64,256
cluster/submit.sh 05:00:00 configs/E2_qwen3-14b_fp8.yaml --grid run.concurrency=1,64,256
```

They are committed in `results/E1/` and `results/E2/` with their `outputs.jsonl.gz` (added 2026-12-09). Before a new quantised configuration, a smoke run as in step 6 (with its E1/E2 config) shows in the server log which quantisation method, attention backend and KV-cache dtype vLLM actually uses. Charts: `uv run --group plots python scripts/plot_quantisation.py` writes `figures/quantisation/`. GPTQ and repeats of E1/E2 are planned for Phase 3.

### New drafters (E4) and other memory budgets (E7)

Phase 3 tests an EAGLE-3 head at 48 GB and repeats key configurations at 24 GB and 86 GB (plan §7.4, §7.6; choice of N and k: §13). An E7 config inherits the 48 GB config of the same technique and changes `server.gpu_memory_utilization` (0.25 or 0.90); the offloading config also keeps less in host RAM (14 GB instead of 22 GB). `tests/test_server.py` and `tests/test_e7.py` check that nothing else differs.

```bash
cluster/submit.sh 07:00:00 configs/E4_qwen3-8b_eagle3.yaml --grid run.concurrency=1,8,32,64
cluster/submit.sh 03:30:00 configs/E4_qwen3-8b_eagle3.yaml --set run.concurrency=32 --grid server.speculative.num_speculative_tokens=2,5
cluster/submit.sh 10:00:00 configs/E7_qwen3-14b_24gb_awq.yaml --grid run.concurrency=1,8,16,32,64,128
SBATCH_MEM_PER_NODE=128G cluster/submit.sh 10:00:00 configs/E7_qwen3-14b_24gb_offload.yaml --grid run.concurrency=1,8,16,32,64,128
cluster/submit.sh 05:00:00 configs/E7_qwen3-8b_86gb_awq_fp8kv.yaml  --grid run.concurrency=64,128,256
cluster/submit.sh 05:00:00 configs/E7_qwen3-8b_86gb_fp8_fp8kv.yaml  --grid run.concurrency=64,128,256
cluster/submit.sh 05:00:00 configs/E7_qwen3-14b_86gb_awq_fp8kv.yaml --grid run.concurrency=64,128,256
```

The best N of each configuration then gets repeats 1 and 2: the same command with `--set run.concurrency=<N> --repeats 1,2` instead of `--grid`. For the 48 GB references at N = 128 and 256, submit the E6 configs that the 86 GB configs inherit, with `--set run.concurrency=<N> --repeats 0,1,2`; the runs go to `results/E6/` (plan §13, 2026-12-29). Table and charts: `uv run --group plots python scripts/plot_e7.py` writes `figures/e7/`.

## Run outputs

Every run has an id `<date-time>_<model>_<config hash>_r<repeat>`, e.g. `20261129-110242_qwen3-8b_44a86afb_r0`. The config hash covers all settings except the repeat, so repeats of the same configuration share it.

### `results/<experiment>/<run_id>/` (committed)

Experiments in `results/` (307 runs, all on the 5,000-task queue or identical to such runs, plan §13 2026-11-29):

| Folder | Experiment | Runs |
|---|---|---|
| `B0/` | baseline, N = 1, BF16, three models | 9 |
| `E1/` | weight quantisation (FP8, AWQ), Qwen3-8B and Qwen3-14B | 12 |
| `E2/` | FP8 KV cache, Qwen3-8B and Qwen3-14B | 6 |
| `E3x/` | concurrency sweep (E3), N = 2–256, three models, 3 repeats | 72 |
| `E4/` | speculative decoding: Qwen3-8B with the Qwen3-0.6B draft model or an EAGLE-3 head, Qwen3.5-9B with MTP | 51 |
| `E5/` | CPU offloading, Qwen3-8B (12 GB) and Qwen3-14B (22 GB) | 16 |
| `E6/` | joint configurations: weights × KV cache × draft model, Qwen3-8B and Qwen3-14B | 108 |
| `E7/` | memory sensitivity: Qwen3-8B and Qwen3-14B at 86 GB, Qwen3-14B at 24 GB | 33 |

The earlier sweep on the 500-task queue (`E3`) was removed on 2026-12-06 (plan §13); it remains in git history.

| File | Content |
|---|---|
| `config.yaml` | the full resolved config of the run |
| `meta.json` | git commit, package versions (vLLM, torch, ...), GPU info, node, Slurm job id, server start-up time, vLLM command |
| `summary.json` | all metrics: `S`, `S(900)`, `S(1800)`, `S(3600)`, `tasks_finished`, `accuracy_finished`, `status_counts`, `throughput_tok_s`, latency / TTFT / TPOT (median, p95), output length, KV usage, preemptions, energy (Wh, Wh per correct), KV capacity from the server log, breakdowns `by.level` and `by.subject`, `scorer_version` (plan §3.6; missing = version 1) |
| `tasks.jsonl` | one line per task: position, id, level, subject, seed, `t_start`/`t_first`/`t_end` (s since start), tokens, `finish_reason`, `status`, predicted and gold answer |
| `timeseries.csv` | one row per second: KV usage, running / waiting requests, preemptions, generated tokens, GPU memory / utilisation / power / temperature, PCIe, host RAM |
| `outputs.jsonl.gz` | the full generated text per task: `reasoning` (thinking) and `content` (final answer) |

Statuses (plan §3.7): `correct`, `incorrect`, `parse_error` (no `\boxed{}` answer), `truncated` (hit `max_tokens` or never closed `</think>`), `error` (server error), `timeout` (started, not finished in 1 h), `not_started`.

### Only on Eden (not committed)

| Path | Content |
|---|---|
| `~/runs/efficient-llm-inference/outputs/<exp>/<run_id>/outputs.jsonl` | raw outputs (the source of `outputs.jsonl.gz`) |
| `results/<exp>/<run_id>/server.log` | full vLLM log (large, contains personal paths) |
| `logs/slurm-<jobid>-<name>.log` | Slurm job log |

## Copying new results from Eden and committing them (laptop)

```bash
cd <repo on laptop>
git switch main && git pull && git switch -c <branch>
rsync -av --ignore-existing --exclude server.log eden:projects/efficient-llm-inference/results/ results/
rsync -avz --ignore-existing eden:runs/efficient-llm-inference/outputs/ outputs/
for d in results/*/*/; do [ -f "$d/summary.json" ] || rm -rf "$d"; done
grep -rl "<your Eden username>" results/ | xargs sed -i '' -E 's#/[A-Za-z0-9_./-]*/<your Eden username>#~#g'
for d in results/*/*/; do rel=${d#results/}; src="outputs/${rel%/}/outputs.jsonl"
  [ -f "$src" ] && [ ! -f "${d}outputs.jsonl.gz" ] && gzip -9 -c "$src" > "${d}outputs.jsonl.gz"; done
uv run python scripts/rescore.py --write
uv run --group plots python scripts/plot_results.py
uv run python scripts/runtime_table.py
uv run python scripts/latex_tables.py
git add results/ figures/ docs/ README.md
git commit -m "Results: ..."
git push -u origin <branch>
```
- Work on a new branch and open a pull request; nobody pushes to `main` directly.
- No comments after the commands: zsh (macOS) does not treat `#` as a comment when commands are pasted.
- `--ignore-existing` copies only new files, so committed (re-scored) results are never overwritten by older copies on Eden. If `TEAM_STORAGE` is set, outputs are in `$TEAM_STORAGE/runs/<user>/outputs/`.
- The loop after `rsync` drops unfinished runs and the `gzip` loop packs the CoTs of new runs; `rescore.py --write` brings new runs to the current scorer version (a no-op for up-to-date runs).
- Runs removed from the repo (plan §13) still exist on Eden. `git status` lists them as new (`??`) after copying; delete them again, or move them out of `results/` on Eden once.
- The `sed` line replaces personal home paths in `meta.json` with `~`. Check with `grep -r "<your Eden username>" results/`, which must print nothing.
- Runs that should not be reported (diagnostics, a broken configuration) are left out with `--exclude '*<config hash>*'` in both `rsync` lines.
- `outputs.jsonl.gz` of runs on the 5,000-task queue (E3x, E4, E5, ...) often restate problems from `data/math_extra/`. The repository is public and they are committed anyway: the problems are MIT-licensed and public in OpenAI PRM800K, and the answers are needed for re-scoring (plan §13, 2026-12-08). The problem files in `data/math_extra/` themselves are never committed.

## Development

```bash
uv sync                                  # environment (on macOS vLLM is skipped by design)
uv run pytest                            # tests
uv run ruff check . && uv run ruff format .
```

**Windows.** `uv sync` refuses to run there, because the lockfile covers only Linux x86_64 and macOS arm64. The tests, every CPU-only script and both notebooks still run with the versions pinned in `uv.lock`, in a throw-away environment (Git Bash, from the repository root):

```bash
PYTHONPATH=src uv run --no-project --with pytest==9.2.0 --with pyyaml==6.0.4 --with openai==3.60.0 \
    --with psutil==7.2.2 --with "math-verify[antlr4-13-2]==0.9.0" python -m pytest -q
uv run --no-project --with pyyaml==6.0.4 --with "math-verify[antlr4-13-2]==0.9.0" \
    python scripts/rescore.py
uv run --no-project --with matplotlib==3.11.2 --with pyyaml==6.0.4 python scripts/plot_results.py
uv run --no-project --with matplotlib==3.11.2 --with pyyaml==6.0.4 python scripts/plot_quantisation.py
uv run --no-project --with matplotlib==3.11.2 --with pyyaml==6.0.4 python scripts/plot_e6.py
uv run --no-project --with matplotlib==3.11.2 --with pyyaml==6.0.4 python scripts/plot_e7.py
uv run --no-project --with matplotlib==3.11.2 --with pyyaml==6.0.4 \
    python scripts/plot_speculative_offloading.py
uv run --no-project --with pyyaml==6.0.4 python scripts/runtime_table.py
uv run --no-project --with pyyaml==6.0.4 python scripts/latex_tables.py
uv run --no-project python scripts/fetch_math_extra.py
uv run --no-project --with jupyter --with matplotlib==3.11.2 --with pyyaml==6.0.4 \
    jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
uv run --no-project --with jupyter --with matplotlib==3.11.2 --with pyyaml==6.0.4 \
    --with "math-verify[antlr4-13-2]==0.9.0" \
    jupyter nbconvert --to notebook --execute --inplace notebooks/error_analysis.ipynb
```

`fetch_math_extra.py` downloads the 4,500 extra MATH problems, which only the EDA notebook needs on a laptop.

Rules for changes:
- **Configs:** every run is defined by a config, so there are no hard-coded hyperparameters.
- **Protocol:** don't change `configs/base.yaml` or the order files. If the protocol must change, record it in the decision log (plan §13).
- **Secrets:** no secrets, usernames or personal paths in the repo.
- **Licences:** record every new dataset, model or library in `THIRD_PARTY_LICENSES.md`, and start our source files with `# SPDX-License-Identifier: MIT`.
