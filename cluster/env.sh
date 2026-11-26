# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
#
# Per-project environment for Eden. Load it in every interactive session and Slurm job:
#     source cluster/env.sh
# It only affects the current shell, so different projects never interfere.
# Personal paths come from .env (gitignored); nothing personal is stored here.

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

: "${PROJECT_SCRATCH:?set PROJECT_SCRATCH in .env (the folder of this project on scratch)}"
SHARED_SCRATCH="${SHARED_SCRATCH:-$PROJECT_SCRATCH}"

# Python environment of THIS project (outside the home quota)
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PROJECT_SCRATCH/venv}"
# Caches shared by all projects (safe: every project still has its own environment)
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SHARED_SCRATCH/uv_cache}"
export HF_HOME="${HF_HOME:-$SHARED_SCRATCH/hf_cache}"
# Outputs of this project
export OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_SCRATCH/outputs}"
export LOG_DIR="${LOG_DIR:-$PROJECT_SCRATCH/logs}"
export WANDB_DIR="${WANDB_DIR:-$PROJECT_SCRATCH}"

mkdir -p "$UV_PROJECT_ENVIRONMENT" "$UV_CACHE_DIR" "$HF_HOME" "$OUTPUT_DIR" "$LOG_DIR"

cd "$_repo_root" || return 1
unset _repo_root

echo "env: project=$(basename "$PWD") venv=$UV_PROJECT_ENVIRONMENT hf=$HF_HOME"
