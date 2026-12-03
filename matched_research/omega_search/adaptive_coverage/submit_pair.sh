#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
last_history=${1:?Pass the final zero-based history index for this pair}
case "$last_history" in 1|10|19) ;; *) echo "Expected 1, 10 or 19" >&2; exit 2;; esac
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]')
selected=$(sbatch "${common[@]}" --array="0-$last_history%6" --mem=24G -c 3 --time=02:00:00 -J weight-select -o 'selection-%A_%a.log' --wrap='bash job.sh acquire "$SLURM_ARRAY_TASK_ID"')
depends=(--dependency="afterok:$selected" --kill-on-invalid-dep=yes)
nearest=$(sbatch "${common[@]}" "${depends[@]}" --array="0-$last_history%6" --mem=8G -c 3 --time=01:00:00 -J weight-1nn -o 'nearest-%A_%a.log' --wrap='bash job.sh nearest "$SLURM_ARRAY_TASK_ID"')
exported=$(sbatch "${common[@]}" --dependency="afterok:$nearest" --kill-on-invalid-dep=yes --mem=3G -c 1 --time=00:20:00 -J gate-export -o 'nn-export-%j.log' --wrap='bash job.sh nearest')
fits=$(sbatch "${common[@]}" "${depends[@]}" --array=0-19%6 --gres=gg:g0:1,vmem:8g --mem=24G -c 2 --time=04:00:00 -J gate-mlp -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
echo "selection=$selected nearest=$nearest export=$exported fits=$fits"
