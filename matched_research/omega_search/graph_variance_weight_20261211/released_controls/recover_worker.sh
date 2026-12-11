#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
# The old reads were recovered from their stored checkpoint metrics. Only asymmetric jobs need repeating.
bash job.sh check simclr
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3 --nodelist=arion-02 --gres=gpu:a10:1 --mem=28G)
for bank in simclr imagenet50; do
 old=$(cat "$bank/acquire.retry.id"); oldhead=$(cat "$bank/native.retry.id")
 [[ -z $(squeue -h -j "$old,$oldhead" -o %i) ]] || { echo "Old array still active for $bank" >&2; exit 1; }
 if [[ ! -s $bank/acquire.a10.id ]]; then
   sbatch "${opts[@]}" --array=0-3%2 -t 10:00:00 -J rel-u-a10 --chdir=/tmp -o "$PWD/$bank/a10-acq-%A_%a.log" --wrap="cd '$PWD' && bash job.sh acquire $bank \$SLURM_ARRAY_TASK_ID" > "$bank/acquire.a10.id"
 fi
 if [[ ! -s $bank/native.a10.id ]]; then
   sbatch "${opts[@]}" --array=0-3%2 -t 06:00:00 --dependency="aftercorr:$(cat "$bank/acquire.a10.id")" -J rel-u-a10-fit --chdir=/tmp -o "$PWD/$bank/a10-fit-%A_%a.log" --wrap="cd '$PWD' && bash job.sh fit $bank \$SLURM_ARRAY_TASK_ID" > "$bank/native.a10.id"
 fi
 echo "$bank $(paste "$bank/acquire.a10.id" "$bank/native.a10.id")"
done
