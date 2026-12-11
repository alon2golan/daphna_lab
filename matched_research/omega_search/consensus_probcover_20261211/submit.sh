#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    last=5
    if [[ "$bank" == imagenet50 ]]; then last=4; fi
    if [[ ! -s "$bank/order.id" ]]; then
        sbatch "${opts[@]}" -J pc-cons-order -c 5 --mem=32G -t 03:00:00 -o "$bank/order-%j.log" --wrap="bash job.sh $bank order && bash job.sh $bank prepare" > "$bank/order.id"
    fi
    order=$(cat "$bank/order.id")
    if [[ ! -s "$bank/nearest.id" ]]; then
        sbatch "${opts[@]}" --dependency="afterok:$order" -J pc-cons-1nn -c 3 --mem=10G -t 01:00:00 -o "$bank/nearest-%j.log" --wrap="bash job.sh $bank nearest" > "$bank/nearest.id"
    fi
    if [[ ! -s "$bank/fit.id" ]]; then
        sbatch "${opts[@]}" --dependency="afterok:$order" --array="0-$last%2" --gres=gg:g0:1,vmem:8g -J pc-cons-fit -c 3 --mem=18G -t 02:30:00 -o "$bank/fit-%A_%a.log" --wrap="bash job.sh $bank fit \$SLURM_ARRAY_TASK_ID" > "$bank/fit.id"
    fi
    if [[ ! -s "$bank/export.id" ]]; then
        sbatch "${opts[@]}" --dependency="afterok:$(cat "$bank/fit.id")" -J pc-cons-exp -c 1 --mem=6G -t 00:35:00 -o "$bank/export-%j.log" --wrap="bash job.sh $bank export" > "$bank/export.id"
    fi
    echo "$bank,$order,$(cat "$bank/nearest.id"),$(cat "$bank/fit.id"),$(cat "$bank/export.id")"
done
