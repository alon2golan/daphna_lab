#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-01,binky-05,firth-02')
check=$(sbatch "${common[@]}" --mem=14G -c 2 -t 00:25:00 -J true-u-check -o 'check-%j.log' --wrap='bash job.sh prepare')
order=$(sbatch "${common[@]}" --dependency="afterok:$check" --nice=325 --gres=gg:g0:1,gpu:a5000:1 --array=0-1%2 --mem=48G -c 4 -t 03:00:00 -J true-u-draw -o 'draw-%A_%a.log' --wrap='bash job.sh acquire "$SLURM_ARRAY_TASK_ID"')
heads=(--nice=425 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 -t 01:15:00)
fixed=$(sbatch "${common[@]}" "${heads[@]}" --dependency="afterok:$check" --array=2,3,5,6%2 -J true-u-fixed -o 'fixed-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID" && bash job.sh replay "$SLURM_ARRAY_TASK_ID"')
fresh=$(sbatch "${common[@]}" "${heads[@]}" --dependency="afterok:$order" --array=0,1,4,7%2 -J true-u-new -o 'new-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID" && bash job.sh replay "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${common[@]}" --dependency="afterok:$fixed:$fresh" --mem=6G -c 2 -t 00:25:00 -J true-u-export -o 'export-%j.log' --wrap='bash job.sh collect && bash job.sh collect-nn')
echo "check=$check acquisition=$order fixed=$fixed fresh=$fresh export=$out"
