#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010],wadi-01,firth-02,binky-05' --kill-on-invalid-dep=yes)
check=$(sbatch "${common[@]}" --mem=8G -c 2 --time=00:30:00 -J fresh-pc-check -o 'check-%j.log' --wrap='bash job.sh prepare')
nn=$(sbatch "${common[@]}" --dependency="afterok:$check" --array=0-21%4 --mem=8G -c 2 --time=00:35:00 -J fresh-pc-nn -o 'nn-%A_%a.log' --wrap='bash job.sh replay "$SLURM_ARRAY_TASK_ID"')
fit=$(sbatch "${common[@]}" --dependency="afterok:$check" --nice=180 --array=0-21%3 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=02:00:00 -J fresh-pc-fit -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
for entry in "$nn:collect-nn" "$fit:collect"; do
    sbatch "${common[@]}" --dependency="afterany:${entry%:*}" --mem=8G -c 1 --time=00:45:00 -J fresh-pc-export -o 'export-%j.log' --wrap="bash job.sh ${entry#*:}"
done
echo "preflight=$check 1nn=$nn neural=$fit"
