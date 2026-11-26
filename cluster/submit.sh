#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The efficient-llm-inference authors
#
# Submit a benchmark job that may only run on stud-2 or stud-3, whichever has a free GPU first.
# Usage (on the Eden login node, in the repo):
#   cluster/submit.sh TIME CONFIG [runner args...]
#   cluster/submit.sh 04:00:00 configs/B0_qwen3-8b.yaml --repeats 0,1,2
#   cluster/submit.sh 02:45:00 configs/B0_qwen3-8b.yaml --repeats 0 --set experiment=E3 --set run.concurrency=16
# Account and optional e-mail (MAIL_USER) come from .env via cluster/env.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh >/dev/null
[ -n "${SBATCH_ACCOUNT:-}" ] || { echo "SBATCH_ACCOUNT not set in .env" >&2; exit 1; }
time_limit=$1; config=$2; shift 2
[ -f "$config" ] || { echo "no such config: $config" >&2; exit 1; }
allowed='stud-2|stud-3'
excl=$(scontrol show hostnames "$(sinfo -p student -h -o %N)" | grep -vxE "$allowed" | paste -sd, - || true)
name=$(basename "$config" .yaml)
args=(--time="$time_limit" -J "$name" ${excl:+--exclude="$excl"})
[ -n "${MAIL_USER:-}" ] && args+=(--mail-type=BEGIN,END,FAIL --mail-user="$MAIL_USER")
mkdir -p logs
sbatch "${args[@]}" cluster/slurm/run.sbatch "$config" "$@"
