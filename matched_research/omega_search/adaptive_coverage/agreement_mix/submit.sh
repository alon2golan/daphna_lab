#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]')
sel=$(sbatch "${common[@]}" --array=0-9%5 --mem=16G -c 3 --time=01:00:00 -J agree-fork -o 'select-%A_%a.log' --wrap='bash job.sh select "$SLURM_ARRAY_TASK_ID"')
fit=$(sbatch "${common[@]}" --dependency="afterok:$sel" --kill-on-invalid-dep=yes --array=0-29%4 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=01:30:00 -J agree-fork-fit -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
echo "selection=$sel fits=$fit"
