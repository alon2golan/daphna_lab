#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010],firth-02,binky-05' --kill-on-invalid-dep=yes)
history=$(sbatch "${common[@]}" --mem=20G -c 3 --time=01:15:00 -J shared-H -o 'history-%j.log' --wrap='bash job.sh prepare && bash job.sh acquire')
nn=$(sbatch "${common[@]}" --dependency="afterok:$history" --mem=9G -c 2 --time=00:40:00 -J shared-H-nn -o 'nn-%j.log' --wrap='bash job.sh nn')
head=$(sbatch "${common[@]}" --dependency="afterok:$history" --nice=700 --array=0-9%2 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=01:30:00 -J shared-H-fit -o 'fit-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${common[@]}" --dependency="afterany:$head" --mem=8G -c 2 --time=00:30:00 -J shared-H-export -o 'export-%j.log' --wrap='bash job.sh collect')
echo "history=$history nearest=$nn neural=$head export=$out"
