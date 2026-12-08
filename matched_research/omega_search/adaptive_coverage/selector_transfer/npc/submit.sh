#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/vol/slurm/phoenix/bindir/bin:$PATH" SLURM_CONF=/vol/slurm/phoenix/slurm.conf
args=(--parsable -p short --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
for bank in barlow moco; do
    prep=$(sbatch "${args[@]}" --mem=8G -c 1 -t 00:30:00 -J npc-prep -o "$bank-prep-%j.log" --wrap="bash job.sh $bank prepare")
    train=$(sbatch "${args[@]}" --array=0-19%2 --dependency="afterok:$prep" --gres=gg:g0:1,vmem:8g --mem=24G -c 2 -t 05:00:00 -J cov-npc -o "$bank-fit-%A_%a.log" --wrap="bash job.sh $bank run \"\$SLURM_ARRAY_TASK_ID\"")
    echo "$bank prep=$prep acquisition=$train"
done
