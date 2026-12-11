#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
exec 9>submit.lock
flock -x 9
opt=(--parsable -p short --kill-on-invalid-dep=yes --exclude='ampere-01,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]')
for bank in simclr imagenet50; do
    mkdir -p "$bank"
    end=4
    if [[ "$bank" == simclr ]]; then end=5; fi
    [[ -s $bank/select.id ]] || sbatch "${opt[@]}" -J ct-select -c 6 --mem=36G -t 08:00:00 -o "$bank/select-%j.log" --wrap="bash job.sh $bank select" > "$bank/select.id"
    [[ -s $bank/fit.id ]] || sbatch "${opt[@]}" --dependency="afterok:$(cat "$bank/select.id")" --array="0-$end%1" --gres=gg:g0:1,vmem:8g -J ct-fit -c 3 --mem=18G -t 03:00:00 -o "$bank/fit-%A_%a.log" --wrap="bash job.sh $bank fit \"\$SLURM_ARRAY_TASK_ID\"" > "$bank/fit.id"
    [[ -s $bank/export.id ]] || sbatch "${opt[@]}" --dependency="afterok:$(cat "$bank/fit.id")" -J ct-export -c 1 --mem=6G -t 00:30:00 -o "$bank/export-%j.log" --wrap="bash job.sh $bank collect" > "$bank/export.id"
    echo "$bank $(paste "$bank/select.id" "$bank/fit.id" "$bank/export.id")"
done
