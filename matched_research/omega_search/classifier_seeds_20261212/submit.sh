#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/lock; flock -x 9
if [[ ! -s primary.id ]]; then
    sbatch --parsable -p short --nice=2300 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=20G -t 01:15:00 \
        --array="0-4%2" -J "eval-repeats" -o "$PWD/logs/repeats-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' \$SLURM_ARRAY_TASK_ID primary" > primary.id.pending
    mv primary.id.pending primary.id
fi
cat primary.id
