#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
bank=$1
selection=$2
paired_export=$3
case "$bank" in
    byol|simclr) last=6 ;;
    imagenet50) last=5 ;;
    *) exit 2 ;;
esac
cd "$root/$bank"
export EVALUATION_DRIVER=evaluation_gaussian.py
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
prep=$(sbatch "${opts[@]}" --dependency="afterok:$selection" -J gbal-verify -c 2 --mem=6G -t 01:00:00 -o gaussian-check-%j.log --wrap="bash ../evaluation_job.sh $bank prepare")
fit=$(sbatch "${opts[@]}" --dependency="afterok:$prep" --array="0-$last%4" --gres=gg:g0:1,vmem:8g -J gbal-fit -c 3 --mem=18G -t 05:00:00 -o gaussian-fit-%A_%a.log --wrap="bash ../evaluation_job.sh $bank fit \$SLURM_ARRAY_TASK_ID")
collect=$(sbatch "${opts[@]}" --dependency="afterok:$fit:$paired_export" -J gbal-paired -c 1 --mem=6G -t 00:45:00 -o gaussian-export-%j.log --wrap="bash ../evaluation_job.sh $bank collect")
echo "bank=$bank select=$selection verify=$prep fit=$fit export=$collect"
