#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
opts=(--parsable -p short --exclude='gringolet-[02-03],creek-[01-02],dumfries-[004-010],binky-[01-05],wadi-04,incitatus-02' -c 3 --mem=28G)
if [[ ! -s prepare.id ]]; then sbatch "${opts[@]}" -J inpc-check -t 00:15:00 -o prepare-%j.log --wrap='bash job.sh prepare' > prepare.id; fi
if [[ ! -s array.id ]]; then sbatch "${opts[@]}" -J inpc-fresh --gres=gg:g0:1,vmem:12g --array=0-15%4 -t 02:30:00 -o fit-%A_%a.log --dependency="afterok:$(cat prepare.id)" --kill-on-invalid-dep=yes --wrap='bash job.sh "$SLURM_ARRAY_TASK_ID"' > array.id; fi
cat prepare.id array.id
