#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=(--parsable -p short --exclude='creek-01,firth-02,binky-05' --kill-on-invalid-dep=yes)
gpu=(--gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=01:30:00)
pre=$(sbatch "${common[@]}" --mem=8G -c 2 --time=00:30:00 -J cls-gate -o 'gate-%j.log' --wrap='bash job.sh prepare')
select=$(sbatch "${common[@]}" "${gpu[@]}" --nice=650 --dependency="afterok:$pre" --array=0-9%2 -J cls-fork -o 'select-%A_%a.log' --wrap='bash job.sh select "$SLURM_ARRAY_TASK_ID"')
fit=$(sbatch "${common[@]}" "${gpu[@]}" --nice=700 --dependency="afterok:$select" --array=0-19%2 -J cls-fork-fit -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${common[@]}" --dependency="afterany:$fit" --mem=8G -c 1 --time=00:30:00 -J cls-export -o 'export-%j.log' --wrap='bash job.sh collect')
echo "preflight=$pre selection=$select native=$fit export=$out"
