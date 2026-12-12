#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>byol/order-repair.lock
flock -x 9
old=$(cat byol/order.id)
indices=$(sacct -X -n -P -j "$old" --format=JobID,State |
    awk -F'|' '$1 ~ /_[0-9]+$/ && $2 ~ /^(FAILED|NODE_FAIL|OUT_OF_MEMORY|CANCELLED|TIMEOUT)/ {split($1,a,"_"); print a[2]}' |
    sort -un | paste -sd, -)
[[ -n "$indices" ]] || exit 0
flags=(--parsable --chdir=/tmp -p short --nice=120 --kill-on-invalid-dep=yes -c 3 --exclude=wadi-04)
if [[ ! -s byol/order-repair.id ]]; then
    sbatch "${flags[@]}" --array="$indices%3" --mem=19G -t 02:30:00 -J direction-repair \
        -o "$PWD/byol/order-repair-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' acquire byol \$SLURM_ARRAY_TASK_ID" > byol/order-repair.id
fi
if [[ ! -s byol/fit-repair.id ]]; then
    sbatch "${flags[@]}" --array="$indices%2" --mem=18G --gres=gpu:a10:1 -t 02:00:00 \
        --dependency="aftercorr:$(cat byol/order-repair.id)" -J direction-fit \
        -o "$PWD/byol/fit-repair-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' fit byol \$SLURM_ARRAY_TASK_ID" > byol/fit-repair.id
fi
echo "BYOL indices $indices, order $(cat byol/order-repair.id), native classifier $(cat byol/fit-repair.id)"
