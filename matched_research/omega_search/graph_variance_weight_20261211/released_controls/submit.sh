#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3)
gpu=(--gres=gg:g0:1,vmem:12g --mem=28G)
exec 9>submit.lock
flock -x 9
for bank in simclr imagenet50; do
 mkdir -p "$bank"
 [[ -s $bank/acquire.id ]] || sbatch "${opts[@]}" "${gpu[@]}" --array=0-3%2 -t 10:00:00 -J rel-u-asym -o "$bank/acq-%A_%a.log" --wrap="bash job.sh acquire $bank \$SLURM_ARRAY_TASK_ID" > "$bank/acquire.id"
 [[ -s $bank/native.id ]] || sbatch "${opts[@]}" "${gpu[@]}" --array=0-3%2 -t 06:00:00 --dependency="aftercorr:$(cat "$bank/acquire.id")" -J rel-u-head -o "$bank/fit-%A_%a.log" --wrap="bash job.sh fit $bank \$SLURM_ARRAY_TASK_ID" > "$bank/native.id"
 [[ -s $bank/prior.id ]] || sbatch "${opts[@]}" --mem=12G -t 01:00:00 -J rel-u-prior -o "$bank/prior-%j.log" --wrap="bash job.sh reused $bank" > "$bank/prior.id"
 echo "$bank $(paste "$bank/acquire.id" "$bank/native.id" "$bank/prior.id")"
done
