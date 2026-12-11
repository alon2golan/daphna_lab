#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
if [[ ! -s array.id ]]; then
    sbatch --parsable -p short --array=0-16%4 --gres=gg:g0:1,vmem:8g --exclude='gringolet-[02-03],creek-[01-02],dumfries-[004-010],binky-[01-05],incitatus-02,wadi-04' -c 4 --mem=32G -t 02:00:00 -J boundary-weight -o 'select-%A_%a.log' --wrap='bash job.sh "$SLURM_ARRAY_TASK_ID"' > array.id
fi
cat array.id
