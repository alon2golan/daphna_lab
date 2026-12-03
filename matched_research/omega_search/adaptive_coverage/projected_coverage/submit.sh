#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]')
acq=$(sbatch "${common[@]}" --mem=22G -c 3 --time=01:00:00 -J pc-projection -o 'select-%j.log' --wrap='bash job.sh acquire')
dep=(--dependency="afterok:$acq" --kill-on-invalid-dep=yes)
nn=$(sbatch "${common[@]}" "${dep[@]}" --mem=8G -c 3 --time=00:40:00 -J proj-1nn -o 'nn-%j.log' --wrap='bash job.sh nn')
mlp=$(sbatch "${common[@]}" "${dep[@]}" --nice=250 --array=0-9%4 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=01:30:00 -J proj-mlp -o 'mlp-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
echo "selection=$acq nearest=$nn neural=$mlp"
