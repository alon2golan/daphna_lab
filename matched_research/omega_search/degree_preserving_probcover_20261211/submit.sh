#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ${1:-screen} == screen ]]; then
        if [[ ! -s "$bank/order.id" ]]; then
            sbatch "${opts[@]}" -J pcdeg-order -c 5 --mem=32G -t 03:00:00 -o "$bank/order-%j.log" --wrap="bash job.sh $bank order && bash job.sh $bank prepare" > "$bank/order.id"
        fi
        if [[ ! -s "$bank/nearest.id" ]]; then
            sbatch "${opts[@]}" --dependency="afterok:$(cat "$bank/order.id")" -J pcdeg-1nn -c 3 --mem=10G -t 01:00:00 -o "$bank/nearest-%j.log" --wrap="bash job.sh $bank nearest" > "$bank/nearest.id"
        fi
        echo "$bank,order,$(cat "$bank/order.id")"
        echo "$bank,nearest,$(cat "$bank/nearest.id")"
    elif [[ $1 == native ]]; then
        n=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["native_conditions"]))' "$bank/gate.json")
        if (( n == 0 )); then continue; fi
        if [[ ! -s "$bank/fit.id" ]]; then
            sbatch "${opts[@]}" --array="0-$((n-1))%1" --gres=gg:g0:1,vmem:8g -J pcdeg-fit -c 3 --mem=18G -t 02:30:00 -o "$bank/fit-%A_%a.log" --wrap="bash job.sh $bank fit \$SLURM_ARRAY_TASK_ID" > "$bank/fit.id"
        fi
        if [[ ! -s "$bank/export.id" ]]; then
            sbatch "${opts[@]}" --dependency="afterok:$(cat "$bank/fit.id")" -J pcdeg-export -c 1 --mem=6G -t 00:35:00 -o "$bank/export-%j.log" --wrap="bash job.sh $bank export" > "$bank/export.id"
        fi
        echo "$bank,fit,$(cat "$bank/fit.id")"
        echo "$bank,export,$(cat "$bank/export.id")"
    else
        exit 2
    fi
done
