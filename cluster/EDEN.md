# Eden cluster: connection and usage

Eden is the Slurm cluster of the Faculty of Mathematics and Information Science (MiNI), WUT.
It is reached over SSH **through the faculty bastion** `ssh.mini.pw.edu.pl`.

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
git clone git@github.com:<org>/efficient-llm-inference.git
```

## 4. Nodes we may use

| Node | GPUs | CPU cores | RAM | Slurm GRES name |
|---|---|---|---|---|
| `stud-2` | 2× RTX 6000 | 48 | ~755 GB | `gpu:rtx6000` |
| `stud-3` | 2× RTX 6000 | 48 | ~755 GB | `gpu:rtx6000` |

(from `scontrol show node`, 2026-11-26.) Each job uses **1 of the 2 GPUs** on a node. A fair share per GPU is about 24 cores and about 375 GB of RAM; our jobs request far less (8 cores, 64–128 GB). Another user's job can take a whole node (all GPUs, CPUs and RAM), so check before submitting:

```bash
scontrol show node stud-2,stud-3 | grep -E "NodeName|CfgTRES|AllocTRES"   # empty AllocTRES = node is free
```

## 5. Slurm rules for this project

- Partition: **`student`**
- Nodes: **only `stud-2` or `stud-3`**. Pin exactly one per job. `--nodelist=stud-2,stud-3` requests *both* nodes.
- Always a single GPU (`--gres=gpu:1`).

```bash
# interactive session
srun -p student --nodelist=stud-2 --gres=gpu:1 --time=01:00:00 --pty bash

# batch job
sbatch -p student --nodelist=stud-3 job.sbatch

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
~/projects/<project>/        code (git clone) + its own .env      ← home: small files only
<scratch>/shared/            uv_cache/, hf_cache/                  ← shared caches (deduplicated)
<scratch>/<project>/         venv/, outputs/, logs/, wandb/        ← this project's environment and outputs
```

- Each project has its own Python environment, built by uv from **its own** `pyproject.toml` and `uv.lock`, so projects can use different vLLM or PyTorch versions.
- Environments live on scratch (`UV_PROJECT_ENVIRONMENT`), because vLLM plus PyTorch is about 10 GB.
- Caches are shared. That is safe because they are only download caches.

Setup for this project (once):

```bash
mkdir -p ~/projects && cd ~/projects
git clone git@github.com:<owner>/efficient-llm-inference.git && cd efficient-llm-inference
cp .env.example .env && nano .env      # set PROJECT_SCRATCH and SHARED_SCRATCH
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

## 8. To fill in

- [ ] Storage: path of scratch/project space and quotas (for `HF_HOME`, `UV_CACHE_DIR`, data, outputs)
- [x] Node specs (§4). Still to confirm with `nvidia-smi` on the node: GPU model (Blackwell, 96 GB?), driver, CUDA version
- [ ] Max job time on `student` (`sinfo -p student -o "%P %l"`)
