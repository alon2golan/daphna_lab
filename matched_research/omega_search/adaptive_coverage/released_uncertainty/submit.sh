#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/vol/slurm/phoenix/bindir/bin:$PATH"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
prep=$(sbatch "${common[@]}" --mem=10G -c 1 -t 00:30:00 -J cov-prep -o 'prep-%j.log' --wrap='for i in 0 10 20; do bash job.sh prepare "$i" || exit 1; done')
fit=$(sbatch "${common[@]}" --dependency="afterok:$prep" --array=0-29%3 --gres=gpu:a5000:1 --mem=48G -c 3 -t 08:00:00 -J cov-U -o 'fit-%A_%a.log' --wrap='bash job.sh train "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${common[@]}" --dependency="afterok:$fit" --mem=10G -c 2 -t 01:00:00 -J cov-export -o 'export-%j.log' --wrap='for i in 0 10 20; do bash job.sh collect "$i" || exit 1; done')
echo "prepare=$prep trajectories=$fit export=$out"
