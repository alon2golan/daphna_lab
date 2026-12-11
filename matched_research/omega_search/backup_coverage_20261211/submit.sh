#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
exec 9>submission.lock
flock -n 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    last=5
    if [[ $bank == imagenet50 ]]; then last=4; fi
    if [[ -s $bank/scheduled.csv ]]; then cat "$bank/scheduled.csv"; continue; fi
    order=$(sbatch "${opts[@]}" -J backup-order -c 2 --mem=32G -t 04:00:00 -o "$bank/order-%j.log" --wrap="bash job.sh $bank order && bash job.sh $bank prepare")
    fit=$(sbatch "${opts[@]}" --dependency="afterok:$order" --array="0-$last%1" --gres=gg:g0:1,vmem:8g -J backup-fit -c 3 --mem=18G -t 02:30:00 -o "$bank/fit-%A_%a.log" --wrap="bash job.sh $bank fit \$SLURM_ARRAY_TASK_ID")
    export_id=$(sbatch "${opts[@]}" --dependency="afterok:$fit" -J backup-export -c 1 --mem=6G -t 00:45:00 -o "$bank/export-%j.log" --wrap="bash job.sh $bank export")
    echo "$bank,$order,$fit,$export_id" | tee "$bank/scheduled.csv"
done
