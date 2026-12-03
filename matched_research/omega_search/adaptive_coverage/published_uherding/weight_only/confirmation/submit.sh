#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
opts=(--parsable -p short --exclude='creek-01,dumfries-[004-010],binky-[01-05],firth-02' --kill-on-invalid-dep=yes)
prep=$(sbatch "${opts[@]}" --mem=14G -c 2 -t 00:30:00 -J uw-fold-check -o 'prep-%j.log' --wrap='bash job.sh prepare')
orders=$(sbatch "${opts[@]}" --dependency="afterok:$prep" --nice=420 --gres=gpu:a5000:1 --mem=48G -c 3 -t 03:00:00 --array=0-4%2 -J uw-fold-orders -o 'order-%A_%a.log' --wrap='bash job.sh certify "$SLURM_ARRAY_TASK_ID"')
nn=$(sbatch "${opts[@]}" --dependency="afterok:$orders" --mem=12G -c 2 -t 00:55:00 --array=0-15%4 -J uw-fold-nn -o 'nn-%A_%a.log' --wrap='bash job.sh replay "$SLURM_ARRAY_TASK_ID"')
fit=$(sbatch "${opts[@]}" --dependency="afterok:$orders" --nice=500 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 -t 02:00:00 --array=0-15%3 -J uw-fold-mlp -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${opts[@]}" --dependency="afterok:$nn:$fit" --mem=9G -c 2 -t 01:00:00 -J uw-fold-export -o 'export-%j.log' --wrap='bash job.sh collect-nn && bash job.sh collect')
echo "prepare=$prep acquisitions=$orders 1nn=$nn native=$fit export=$out"
