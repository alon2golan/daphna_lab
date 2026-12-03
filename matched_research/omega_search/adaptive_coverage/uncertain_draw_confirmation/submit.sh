#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]')
select=$(sbatch "${common[@]}" --array=0-19%6 --mem=24G -c 3 --time=02:00:00 -J h-u-fresh -o 'select-%A_%a.log' --wrap='bash job.sh acquire "$SLURM_ARRAY_TASK_ID"')
ready=(--dependency="afterok:$select" --kill-on-invalid-dep=yes)
nn=$(sbatch "${common[@]}" "${ready[@]}" --array=0-21%6 --mem=9G -c 3 --time=00:50:00 -J h-u-fresh-nn -o 'replay-%A_%a.log' --wrap='bash job.sh replay "$SLURM_ARRAY_TASK_ID"')
exported=$(sbatch "${common[@]}" --dependency="afterok:$nn" --kill-on-invalid-dep=yes --mem=4G -c 1 --time=00:20:00 -J h-u-fresh-out -o 'export-%j.log' --wrap='bash job.sh collect-nn')
fits=$(sbatch "${common[@]}" "${ready[@]}" --array=0-21%5 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=02:30:00 -J h-u-fresh-mlp -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
echo "select=$select nearest=$nn export=$exported fits=$fits"
