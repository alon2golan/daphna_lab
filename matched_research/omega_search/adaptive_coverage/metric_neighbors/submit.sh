#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010],wadi-01,firth-02,binky-05' --kill-on-invalid-dep=yes)
prep=$(sbatch "${common[@]}" --mem=8G -c 2 --time=00:30:00 -J metric-check -o 'prep-%j.log' --wrap='bash job.sh prepare')
geom=$(sbatch "${common[@]}" --dependency="afterok:$prep" --array=0-1 --mem=24G -c 8 --time=02:30:00 -J metric-graph -o 'geo-%A_%a.log' --wrap='bash job.sh geometry "$SLURM_ARRAY_TASK_ID"')
sel=$(sbatch "${common[@]}" --dependency="afterok:$geom" --array=0-3%3 --mem=18G -c 3 --time=01:30:00 -J metric-omega -o 'select-%A_%a.log' --wrap='bash job.sh select "$SLURM_ARRAY_TASK_ID"')
nn=$(sbatch "${common[@]}" --dependency="afterok:$sel" --mem=10G -c 3 --time=00:50:00 -J metric-nn -o 'nn-%j.log' --wrap='bash job.sh nn')
mlp=$(sbatch "${common[@]}" --dependency="afterok:$sel" --nice=280 --array=0-39%4 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=01:30:00 -J metric-mlp -o 'fit-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
echo "preflight=$prep geometry=$geom selection=$sel nearest=$nn neural=$mlp"
