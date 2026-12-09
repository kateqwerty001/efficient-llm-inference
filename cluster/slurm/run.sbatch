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
# --no-sync: never install during a job; run `uv sync` on the login node first.
uv run --no-sync python -m llm_inference.runner "$@"
echo "== job $SLURM_JOB_ID finished $(date -Is)"
