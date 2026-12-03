#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]')
select=$(sbatch "${common[@]}" --array=0-10%5 -c 3 --mem=24G --time=01:30:00 -J slope-select -o 'select-%A_%a.log' --wrap='bash job.sh acquire "$SLURM_ARRAY_TASK_ID"')
ready=(--dependency="afterok:$select" --kill-on-invalid-dep=yes)
nearest=$(sbatch "${common[@]}" "${ready[@]}" --array=0-10%5 -c 3 --mem=8G --time=00:40:00 -J slope-1nn -o 'nearest-%A_%a.log' --wrap='bash job.sh nearest "$SLURM_ARRAY_TASK_ID"')
exported=$(sbatch "${common[@]}" --dependency="afterok:$nearest" --kill-on-invalid-dep=yes --mem=4G -c 1 --time=00:15:00 -J slope-export -o 'export-%j.log' --wrap='bash job.sh nearest')
fits=$(sbatch "${common[@]}" "${ready[@]}" --array=0-19%4 --gres=gg:g0:1,vmem:8g -c 2 --mem=20G --time=02:00:00 -J slope-screen -o 'screen-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
echo "selection=$select nearest=$nearest export=$exported fits=$fits"
