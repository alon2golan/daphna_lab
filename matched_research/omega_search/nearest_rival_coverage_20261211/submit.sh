#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
opt=(--parsable -p short --kill-on-invalid-dep=yes --exclude='ampere-01,gringolet-02,creek-[01-02],dumfries-[004-010],binky-[01-05]')
for bank in byol imagenet50 simclr; do
    mkdir -p "$bank"
    basic='0,5%2'; [[ $bank != imagenet50 ]] || basic=0
    [[ -s $bank/order.id ]] || sbatch "${opt[@]}" -c 3 --mem=36G -t 03:00:00 -J rival-order -o "$bank/order-%j.log" --wrap="bash job.sh $bank order && bash job.sh $bank prepare" >"$bank/order.id"
    [[ -s $bank/nn.id ]] || sbatch "${opt[@]}" --dependency="afterok:$(cat "$bank/order.id")" -c 3 --mem=10G -t 00:50:00 -J rival-nn -o "$bank/nn-%j.log" --wrap="bash job.sh $bank nearest" >"$bank/nn.id"
    [[ -s $bank/basic.id ]] || sbatch "${opt[@]}" --dependency="afterok:$(cat "$bank/order.id")" --array="$basic" --gres=gg:g0:1,vmem:8g -c 3 --mem=18G -t 02:30:00 -J rival-base -o "$bank/base-%A_%a.log" --wrap="bash job.sh $bank fit \$SLURM_ARRAY_TASK_ID" >"$bank/basic.id"
    echo "$bank $(paste "$bank/order.id" "$bank/nn.id" "$bank/basic.id")"
done
