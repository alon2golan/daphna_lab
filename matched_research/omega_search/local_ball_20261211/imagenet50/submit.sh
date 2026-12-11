#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02')
select=$(sbatch "${opts[@]}" -J lb50-sel --mem=48G -c 4 -t 08:00:00 -o select-%j.log --wrap='bash job.sh select')
fit=$(sbatch "${opts[@]}" -J lb50-fit --dependency="afterok:$select" --array=0-8%4 --gres=gg:g0:1,vmem:8g --mem=18G -c 3 -t 10:00:00 -o fit-%A_%a.log --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
collect=$(sbatch "${opts[@]}" -J lb50-out --dependency="afterok:$fit" --mem=6G -c 1 -t 00:30:00 -o export-%j.log --wrap='bash job.sh collect')
echo "select=$select fit=$fit export=$collect"
