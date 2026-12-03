#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010],binky-[01-05],firth-02' --kill-on-invalid-dep=yes)
order=$(sbatch "${common[@]}" --mem=30G -c 3 -t 01:30:00 -J mass-H -o 'select-%j.log' --wrap='bash job.sh prepare && bash job.sh select')
nn=$(sbatch "${common[@]}" --dependency="afterok:$order" --mem=10G -c 3 -t 00:45:00 -J mass-H-nn -o 'nn-%j.log' --wrap='bash job.sh nn')
heads=$(sbatch "${common[@]}" --dependency="afterok:$order" --array=0-19%3 --nice=650 --gres=gg:g0:1,vmem:8g --mem=20G -c 3 -t 01:30:00 -J mass-H-mlp -o 'fit-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${common[@]}" --dependency="afterok:$heads" --mem=8G -c 2 -t 00:30:00 -J mass-H-exp -o 'export-%j.log' --wrap='bash job.sh collect')
echo "acquisition=$order nearest=$nn native=$heads export=$out"
