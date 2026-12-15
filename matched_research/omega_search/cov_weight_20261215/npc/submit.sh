#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
test ! -s pairs.id
test "$(wc -l < tasks.txt)" -eq 38
mkdir -p logs
bash pair.sh verify
sbatch --parsable -p short --mem=32G --nice=100 --gres=gpu:a10:1 -c 3 -t 05:30:00 --array="0-37%4" \
    -J cov-npc-pair -o "$PWD/logs/pair-%A_%a.log" --chdir=/tmp \
    --wrap="bash '$PWD/pair.sh' \$SLURM_ARRAY_TASK_ID" |tee pairs.id
