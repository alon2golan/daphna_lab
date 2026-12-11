#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02')
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    if [[ ! -s "prep-$bank.id" ]]; then
        sbatch "${opts[@]}" -J max-fresh-pre -c 5 --mem=18G -t 01:20:00 -o "$PWD/prep-$bank-%j.log" --wrap="bash job.sh prepare $bank" > "prep-$bank.id"
    fi
    echo "$bank,prepare,$(cat "prep-$bank.id")"
done
if [[ ! -s fits.id ]]; then
    deps="afterok:$(cat prep-byol.id):$(cat prep-simclr.id):$(cat prep-imagenet50.id)"
    sbatch "${opts[@]}" --dependency="$deps" --array=0-63%6 --nice=120 -J max-fresh-fit --gres=gg:g0:1,vmem:8g -c 3 --mem=16G -t 02:30:00 -o "$PWD/fit-%A_%a.log" --wrap='bash job.sh fit $SLURM_ARRAY_TASK_ID' > fits.id
fi
echo "all,native_fits,$(cat fits.id)"
