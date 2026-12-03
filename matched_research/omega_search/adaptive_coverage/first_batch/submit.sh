#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]' --kill-on-invalid-dep=yes)
first=$(sbatch "${common[@]}" --mem=24G -c 4 --time=01:30:00 -J first-support -o 'first-%j.log' --wrap='bash job.sh initialize')
acq=$(sbatch "${common[@]}" --dependency="afterok:$first" --array=0-1 --mem=20G -c 3 --time=01:00:00 -J first-history -o 'select-%A_%a.log' --wrap='bash job.sh select "$SLURM_ARRAY_TASK_ID"')
nn=$(sbatch "${common[@]}" --dependency="afterok:$acq" --mem=8G -c 3 --time=00:40:00 -J first-1nn -o 'nn-%j.log' --wrap='bash job.sh nn')
fits=$(sbatch "${common[@]}" --dependency="afterok:$acq" --nice=240 --array=0-19%3 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=01:30:00 -J first-mlp -o 'fit-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
echo "first=$first history=$acq nearest=$nn neural=$fits"
