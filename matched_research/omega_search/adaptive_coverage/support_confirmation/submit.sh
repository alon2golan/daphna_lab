#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]')
nn=$(sbatch "${common[@]}" --array=0-21%6 --mem=9G -c 3 --time=00:50:00 -J hard-confirm-nn -o 'replay-%A_%a.log' --wrap='bash job.sh replay "$SLURM_ARRAY_TASK_ID"')
exported=$(sbatch "${common[@]}" --dependency="afterok:$nn" --kill-on-invalid-dep=yes --mem=4G -c 1 --time=00:15:00 -J hard-confirm-export -o 'export-%j.log' --wrap='bash job.sh collect-nn')
fits=$(sbatch "${common[@]}" --array=0-21%5 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=02:30:00 -J hard-confirm-mlp -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
echo "nearest=$nn export=$exported fits=$fits"
