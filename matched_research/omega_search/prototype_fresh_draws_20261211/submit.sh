#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='gringolet-[02-03],creek-[01-02],dumfries-[004-010],binky-[01-05]')
if [[ ! -s prepare.id ]]; then
    sbatch "${opts[@]}" -c 2 --mem=7G -t 00:30:00 -J proto-fresh-init -o 'prepare-%j.log' --wrap='bash job.sh prepare' >prepare.id
fi
if [[ ! -s acquire.id ]]; then
    sbatch "${opts[@]}" --dependency="afterok:$(cat prepare.id)" -c 3 --mem=16G --gres=gg:g0:1,vmem:8g \
        --array=0-31%4 -t 04:00:00 -J proto-fresh-npc -o 'acquire-%A_%a.log' --wrap='bash job.sh acquire "$SLURM_ARRAY_TASK_ID"' >acquire.id
fi
paste -d, prepare.id acquire.id
