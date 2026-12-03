#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010],firth-02,binky-05' --kill-on-invalid-dep=yes)
order=$(sbatch "${common[@]}" --mem=22G -c 3 -t 01:30:00 -J int-H-order -o 'order-%j.log' --wrap='bash job.sh prepare && bash job.sh acquire')
nn=$(sbatch "${common[@]}" --dependency="afterok:$order" --mem=9G -c 2 -t 00:40:00 -J int-H-nn -o 'nn-%j.log' --wrap='bash job.sh nn')
fit=$(sbatch "${common[@]}" --dependency="afterok:$order" --nice=550 --array=0-9%2 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 -t 01:30:00 -J int-H-fit -o 'fit-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${common[@]}" --dependency="afterok:$fit" --mem=8G -c 2 -t 00:30:00 -J int-H-export -o 'export-%j.log' --wrap='bash job.sh collect')
echo "order=$order nearest=$nn native=$fit export=$out"
