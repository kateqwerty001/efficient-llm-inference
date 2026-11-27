# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
#
# Per-project environment for Eden. Load it in every interactive session and Slurm job:
#     source cluster/env.sh
# It only affects the current shell, so different projects never interfere.
# Personal paths come from .env (gitignored); nothing personal is stored here.
#
# Storage layout (see cluster/EDEN.md §8). Default: everything in your own home (personal quota).
#   - Python environment: <repo>/.venv                (uv default)
#   - uv package cache:   ~/.cache/uv                 (uv default)
#   - Models (HF cache):  ~/.cache/huggingface        (Hugging Face default)
#   - Run outputs, logs:  ~/runs/efficient-llm-inference/
# Optional: set TEAM_STORAGE in .env to put models and outputs into a shared group folder.

_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -f "$_repo_root/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$_repo_root/.env"
    set +a
else
    echo "cluster/env.sh: no .env found; copy .env.example to .env and fill it in" >&2
    return 1 2>/dev/null || exit 1
fi

if [ -n "${TEAM_STORAGE:-}" ]; then
    umask 0002                                   # files group-writable, so teammates can share
    export HF_HOME="${HF_HOME:-$TEAM_STORAGE/hf_cache}"
    _runs="$TEAM_STORAGE/runs/$USER"
else
    _runs="$HOME/runs/efficient-llm-inference"   # HF_HOME stays at the Hugging Face default
fi

# uv on Lustre: large wheels (PyTorch, CUDA libs) extract slowly, so allow longer
# timeouts and fewer parallel downloads than uv's defaults (30 s, 50).
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"

# Inside a Slurm job: a private temp dir per job. vLLM puts model lock files in the temp dir
# with names derived from the model name, so on a shared node another user's job using the
# same model owns the file in /tmp and ours fails with PermissionError.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"
    mkdir -p "$TMPDIR" && chmod 700 "$TMPDIR"
fi

export OUTPUT_DIR="${OUTPUT_DIR:-$_runs/outputs}"
export LOG_DIR="${LOG_DIR:-$_runs/logs}"
export WANDB_DIR="${WANDB_DIR:-$_runs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR" ${HF_HOME:+"$HF_HOME"}

cd "$_repo_root" || return 1
unset _repo_root _runs

echo "env: project=$(basename "$PWD") account=${SBATCH_ACCOUNT:-<unset>} hf=${HF_HOME:-~/.cache/huggingface} out=$OUTPUT_DIR"
