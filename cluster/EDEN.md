# Eden cluster: connection and usage

Eden is the Slurm cluster of the Faculty of Mathematics and Information Science (MiNI), WUT.
The access host is `eden.mini.pw.edu.pl`. It is reachable over SSH **only from the faculty network**; from outside, go **through the faculty bastion** `ssh.mini.pw.edu.pl`.

Help: the admin prefers questions on the MS Teams team "eden.mini" (join code is in the welcome email). Knowledge base: https://hpc.mini.pw.edu.pl/dokuwiki/doku.php. Live load: https://edenstatus.mini.pw.edu.pl/. Rules: https://hpc.mini.pw.edu.pl/rules/.

Note: the bastion and Eden may use **different usernames**. Check yours.

No usernames, hostnames of personal machines, passwords or tokens go into this repo.
Personal connection details live only in your own `~/.ssh/config`; secrets (e.g. `HF_TOKEN`) live in `.env` (gitignored, see `.env.example`).
Scripts refer to the cluster only by the SSH alias `eden`.

## 1. SSH config (local machine, never committed)

Add to `~/.ssh/config` (replace usernames with your own):

```
Host mini-bastion
    HostName ssh.mini.pw.edu.pl
    User <bastion-username>
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 60
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 4h

Host eden
    HostName eden
    User <eden-username>
    ProxyJump mini-bastion
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 60
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 4h
```

`ControlMaster`/`ControlPersist` reuse one connection, so repeated `ssh`/`scp`/`rsync` don't re-authenticate.

## 2. Passwordless login (one-time)

```bash
ssh-keygen -t ed25519 -C "eden"      # skip if ~/.ssh/id_ed25519 exists
ssh-copy-id mini-bastion             # asks for the bastion password
ssh-copy-id eden                     # asks for the Eden password
ssh eden 'hostname; whoami'          # must work without any password
```

## 3. GitHub access from Eden (one-time)

Use a separate key on Eden (do not forward your local agent to a shared machine):

```bash
ssh eden
ssh-keygen -t ed25519 -C "eden-github"
cat ~/.ssh/id_ed25519.pub            # add to GitHub → Settings → SSH keys (or as a repo deploy key)
ssh -T git@github.com                # should greet you by GitHub username
git clone git@github.com:kateqwerty001/efficient-llm-inference.git
```

## 4. Nodes we may use

| Node | GPUs | CPU cores | RAM | Slurm GRES name |
|---|---|---|---|---|
| `stud-2` | 2× NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB) | 48 | ~755 GB | `gpu:rtx6000` |
| `stud-3` | 2× NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB) | 48 | ~755 GB | `gpu:rtx6000` |

Checked on stud-2 (2026-11-26): NVIDIA driver 615.71.09 (supports CUDA up to 13.4), PCIe Gen5, Ubuntu 24.04.4, glibc 2.39. **Internet access from compute nodes works** (W&B online mode possible). No `/scratch` on stud nodes; local `/` has about 320 GB free and `/dev/shm` (RAM-backed) about 378 GB. stud-3 was checked on 2026-11-28 and is identical (GPU, driver, CUDA, PCIe; decision log in `docs/EXPERIMENT_PLAN.md` §13); every run records its node, GPU and driver in `meta.json`.

(from `scontrol show node`, the faculty HPC site https://hpc.mini.pw.edu.pl/description/ and the admin's welcome email, 2026-11-26.) Our course group has access for this semester. Each job uses **1 of the 2 GPUs** on a node. A fair share per GPU is about 24 cores and about 375 GB of RAM; our jobs request far less (8 cores, 64–128 GB). Another user's job can take a whole node (all GPUs, CPUs and RAM), so check before submitting:

```bash
scontrol show node stud-2,stud-3 | grep -E "NodeName|CfgTRES|AllocTRES"   # empty AllocTRES = node is free
```

## 5. Slurm rules for this project

- **Account: our course group account is required on every job** (`-A <account>`). It is in the admin's welcome email. Put it in `.env` as `SBATCH_ACCOUNT`/`SLURM_ACCOUNT`/`SALLOC_ACCOUNT`; Slurm reads these automatically after `source cluster/env.sh`. Without an account, submission fails with `AssocMaxSubmitJobLimit`.
- Partition: **`student`**. Maximum job time is **24 h**. It has nodes `stud-1` (no GPU), `stud-2` and `stud-3`.
- Nodes: **only `stud-2` or `stud-3`**. Pin exactly one per job. `--nodelist=stud-2,stud-3` requests *both* nodes.
- Always a single GPU (`--gres=gpu:1`).
- **Per-person limits:** 72 CPUs, 2 GPUs (`gres/gpu:rtx6000=2`), 1 TB RAM, at most **20 jobs** submitted at once. Higher limits or reservations can be requested from the admin in justified cases.

```bash
source cluster/env.sh    # sets the account (and paths) for this shell

# interactive session
srun -p student --nodelist=stud-2 --gres=gpu:1 --time=01:00:00 --pty bash

# batch job
sbatch -p student --nodelist=stud-3 job.sbatch

# before submitting
sfree                    # which resources are free
sbatch --test-only ...   # estimate when a job would start

# monitoring
squeue -p student        # partition queue
squeue --me              # your jobs
sinfo -N -l | grep stud  # node state
scancel <jobid>
```

The `student` partition is shared and often busy, so jobs may wait in the queue (`Priority`, `Resources`). Submit early and do not keep interactive sessions idle.

Keep `~/.bashrc` on Eden minimal and non-interactive. A slow or interactive shell startup makes jobs fail with `user env retrieval failed requeued held`.

The login node is only for editing, git and submitting jobs. Never run vLLM or GPU work there (this includes VS Code Remote-SSH terminals).

## 6. Several projects on Eden (environment isolation)

Every project is fully self-contained. Nothing project-specific goes into `~/.bashrc`; it only contains the uv PATH line added by the uv installer. If conda adds an "initialize" block, remove it on Eden.

```
~/projects/<project>/            code (git clone), .env, .venv/ (its own Python environment)
~/.cache/uv/                     uv package cache, shared by your projects
~/.cache/huggingface/            downloaded models, shared by your projects
~/runs/<project>/                raw outputs, logs, W&B files
                                 (all in your home: personal 200 GB / 200k-file quota)
```

- Each project has its own Python environment, built by uv from **its own** `pyproject.toml` and `uv.lock`, so projects can use different vLLM or PyTorch versions.
- Everything stays in your own home by default, because only you use that quota.
- Optional: set `TEAM_STORAGE` in `.env` to put models and outputs in a shared group folder. Environments always stay in the home: they have tens of thousands of files.

Setup for this project (once):

```bash
mkdir -p ~/projects && cd ~/projects
git clone git@github.com:kateqwerty001/efficient-llm-inference.git && cd efficient-llm-inference
cp .env.example .env && chmod 600 .env && nano .env    # set the Slurm account (TEAM_STORAGE optional)
source cluster/env.sh
uv sync
```

Every session or job afterwards:

```bash
cd ~/projects/efficient-llm-inference && source cluster/env.sh
uv run <command>                       # always through uv run; no "activate" needed
```

Slurm scripts of this project start with `source cluster/env.sh`.

## 7. Useful tricks

```bash
# reach a vLLM server running on a compute node from your laptop
ssh -L 8000:stud-2:8000 eden          # then open http://localhost:8000

# copy results back
rsync -av eden:~/projects/efficient-llm-inference/results/ results/
```

## 8. Storage and data safety

| Location | Limit | Use |
|---|---|---|
| Home `/home2/faculty/<user>` (Lustre, shared by the access host and all nodes) | **200 GiB soft / 220 GiB hard**, 200k / 220k files, 1-week grace period | **default for everything**: code, `.env`, `.venv`, uv and Hugging Face caches, run outputs |
| Course folder `/mnt/evafs/students/<course-group>/` (owner root, group = course group, mode `drwxrws---`) | 512 GB, 120k files, **shared by the whole course (~26 students)**; every course member can write | optional `TEAM_STORAGE` (use a team subfolder, only by team agreement) |
| `/mnt/evafs/vllm/` (provided by the admins, read-only) | n/a | `images/vllm-openai.sif`: an Apptainer image of vLLM (a fallback if our own install fails; never needed, every run used our own environment). `hf_cache/` holds other models (Gemma 4 31B, Qwen2.5-7B), none of which this project uses. |
| Group directory `/mnt/evafs/groups/students` (from the welcome email) | not found on 2026-11-26 | not used |
| `/scratch` | not mounted on stud nodes | not used |

Check quotas (instant, unlike `du`, which is very slow on Lustre):

```bash
lfs quota -hp $(id -u) /mnt/evafs                          # your home
lfs quota -hp $(getent group <course-group> | cut -d: -f3) /mnt/evafs   # team storage
```

Large deletions (`rm -rf` of many files) are also slow on Lustre. Run them in the background if needed.

**There is no backup and no privacy protection. Treat everything on the cluster as public.** Consequences:
- Keep code and small results in git; anything important must also exist off the cluster.
- No Hugging Face token on the cluster (none is needed for our public models).
- Prefer not to store the W&B API key on the cluster. Use W&B offline mode, copy the run folders to your laptop and `wandb sync` there. If the key must be on Eden, run `chmod 600 .env`.

## 9. Set-up checklist

- [x] Storage layout decided (§6, §8): everything in personal home by default
- [x] Course folder found: `/mnt/evafs/students/<course-group>/` (§8)
- [x] vLLM version inside the admins' `vllm-openai.sif` image: not needed, every run used our own `uv` environment (vLLM 0.33.0)
- [x] Node specs, driver, CUDA, PCIe, internet (§4)
- [x] Slurm account, partition, max time (24 h) and limits (§5)

## 10. CUDA toolchain compatibility for FP8 quantisation

During E1 and E2 experiments, the default CUDA toolchain installed through Python dependencies caused JIT compilation and linking failures in DeepGEMM and FlashInfer.

The following procedure was used successfully on Eden with vLLM 0.33.0 and PyTorch 2.14.0.

### Align CUDA compiler dependencies

After creating the Python environment with `uv sync`, install compatible CUDA compiler components:

```bash
uv pip install --no-cache \
    nvidia-cuda-nvcc==13.0.88 \
    nvidia-cuda-crt==13.0.88 \
    nvidia-nvvm==13.0.88 \
    nvidia-cuda-cccl==13.0.85
```

### Configure the CUDA environment

Add the following entries to your local `.env` file:

```bash
CUDA_HOME="$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13"
CUDA_PATH="$CUDA_HOME"
PATH="$CUDA_HOME/bin:$PATH"
LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
```

From the repository root, load the environment:

```bash
source cluster/env.sh
nvcc --version
```

The expected compiler version is CUDA 13.0 (V13.0.88).

### Fix CUDA library linking

FlashInfer requires CUDA libraries to be discoverable by the linker. Create the following symbolic links if they are missing:

```bash
[ -e "$CUDA_HOME/lib64" ] || \
    ln -s lib "$CUDA_HOME/lib64"

[ -e "$CUDA_HOME/lib/libcudart.so" ] || \
    ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
```

Verify library discovery:

```bash
gcc -print-file-name=libcudart.so
uv pip check
```

### Experimental configuration

All reported E1 and E2 runs used automatic vLLM backend selection:

- E1 FP8: DeepGEMM enabled, no explicit linear backend.
- E1 AWQ: default backend selection.
- E2 FP8 KV-cache: no explicit attention backend. FlashInfer with FP8 E4M3 was confirmed in the Qwen3-8B server log.

This procedure was validated by the full E1/E2 sweep (18 runs).

**Important:** Until the CUDA dependency versions are incorporated into the project lockfile, subsequent runs of `uv sync` may restore incompatible compiler versions. Do not modify the environment while GPU jobs are running.

## 11. Slow vLLM start-up: run from a local copy of the environment

Importing vLLM opens tens of thousands of small files. When Lustre is slow with small files (measured on 2026-12-19: about 10 ms per file, in home and in group folders alike), a cold vLLM start can spend more than the 30-minute start-up limit on imports alone, and the run fails with `vLLM not healthy after 1800 s`; the server log then ends in Python imports, before the vLLM banner. Precompiling with `compileall` does not help enough.

The fix: pack `.venv` into one tar file on the login node; each job unpacks it into its private local temp dir (`/tmp/$USER-$SLURM_JOB_ID`, removed when the job ends) and runs from there (`cluster/slurm/run.sbatch`). A single large file reads fast from Lustre, and the many small files are then read from the node's local disk. The run configs and their hashes do not change.

```bash
source cluster/env.sh
tar -C .venv/ -cf <storage>/venv-efficient-llm-inference.tar .
echo "VENV_TARBALL=<storage>/venv-efficient-llm-inference.tar" >> .env
```

`<storage>` is any folder outside home with space for about 10 GB (§8). The job log then shows `== local venv in ...` with its size and unpacking time. **Rebuild the tar after every change to the environment** (`uv sync`, the CUDA packages of §10), and never while jobs are waiting or running, because they would unpack a half-written file. To stop using it, remove `VENV_TARBALL` from `.env`.
