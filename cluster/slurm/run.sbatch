#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
#
# One Slurm job = one config, one or more repeats run back to back (docs/EXPERIMENT_PLAN.md §9).
# Submit with cluster/submit.sh (it sets partition, account, allowed nodes and e-mail), e.g.
#   cluster/submit.sh 05:00:00 configs/B0_qwen3-8b.yaml --repeats 0,1,2
# Everything after the config is passed to the runner unchanged.
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/slurm-%j-%x.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
trap 'rm -rf "${TMPDIR:?}"' EXIT   # private per-job temp dir (set in env.sh)
echo "== job $SLURM_JOB_ID on $(hostname), $(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader

# Optional: run from a copy of .venv on the node's local disk (cluster/EDEN.md §11). Importing
# vLLM opens tens of thousands of small files, which can take more than the 30-min start-up
# limit on Lustre. VENV_TARBALL (in .env) is a tar of .venv made on the login node; the job
# unpacks it into its private TMPDIR (removed at exit). The config and its hash are unchanged.
if [ -n "${VENV_TARBALL:-}" ]; then
    [ -f "$VENV_TARBALL" ] || { echo "VENV_TARBALL not found: $VENV_TARBALL" >&2; exit 1; }
    t0=$(date +%s)
    local_venv="$TMPDIR/venv"
    mkdir -p "$local_venv"
    tar -xf "$VENV_TARBALL" -C "$local_venv"
    # console scripts (bin/vllm, ...) start with the interpreter path of the original .venv
    orig=$(sed -n '1s|^#!\(.*\)/bin/python[0-9.]*$|\1|p' "$local_venv/bin/vllm")
    [ -n "$orig" ] || { echo "cannot read the interpreter path of bin/vllm" >&2; exit 1; }
    find "$local_venv/bin" -maxdepth 1 -type f -exec sed -i "1,3s|$orig/bin/|$local_venv/bin/|" {} +
    export UV_PROJECT_ENVIRONMENT="$local_venv"
    # CUDA paths from .env point into the original .venv (cluster/EDEN.md §10)
    for v in CUDA_HOME CUDA_PATH PATH LIBRARY_PATH; do
        [ -n "${!v:-}" ] && export "$v=${!v//$PWD\/.venv\//$local_venv/}"
    done
    echo "== local venv in $local_venv ($(du -sh "$local_venv" | cut -f1), $(($(date +%s) - t0)) s)"
fi
# --no-sync: never install during a job; run `uv sync` on the login node first.
uv run --no-sync python -m llm_inference.runner "$@"
echo "== job $SLURM_JOB_ID finished $(date -Is)"
