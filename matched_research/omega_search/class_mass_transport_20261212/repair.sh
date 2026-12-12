#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/repair.lock;flock -x 9
for bank in simclr imagenet50 byol; do
    original=$(cat "logs/$bank-acquire.id")
    failed=$(sacct -X -n -j "$original" -o jobid,state -P | awk -F'[|_]' '$3 ~ /^(FAILED|OUT_OF_MEMORY|NODE_FAIL|TIMEOUT)/ && $2 ~ /^[0-9]+$/ {print $2}' | sort -nu | paste -sd, -)
    if [[ -z $failed ]]; then continue; fi
    tag=logs/repair-$bank-$original
    if [[ ! -s $tag.id ]]; then
        sbatch --parsable -p short --gres=gg:g0:1,vmem:8g -c 3 --mem=24G -t 08:00:00 --array="$failed%4" \
          --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02' \
          -J "mass-repair-$bank" -o "$PWD/logs/repair-$bank-%A_%a.log" \
          --wrap="bash job.sh acquire $bank \$SLURM_ARRAY_TASK_ID && bash job.sh fit $bank \$SLURM_ARRAY_TASK_ID" > "$tag.id.tmp"
        mv "$tag.id.tmp" "$tag.id"; echo "$failed" > "$tag.indices"
    fi
    echo "$bank $failed $(cat "$tag.id")"
done
