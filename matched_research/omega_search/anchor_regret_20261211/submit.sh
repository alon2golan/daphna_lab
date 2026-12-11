#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
pilot=$(sbatch "${opts[@]}" -c 3 --mem=22G --gres=gg:g0:1,vmem:8g --array=0-19%2 -t 03:00:00 -J anchor50 -o screen-%A_%a.log --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
export_id=$(sbatch "${opts[@]}" --dependency="afterok:$pilot" -c 1 --mem=6G -t 00:30:00 -J anchor50-out -o collect-%j.log --wrap='bash job.sh collect')
echo "screen=$pilot export=$export_id"
