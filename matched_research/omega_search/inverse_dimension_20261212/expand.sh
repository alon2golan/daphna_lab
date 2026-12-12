#!/usr/bin/env bash
# Three passing screens. driver uses PC then Max for each case, ordered
# clean, human, sym20/30/40/50, asym20/30/40/50. Refit missing budgets only.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in simclr byol; do
    list=2,16
    [[ $bank != simclr ]] || list=2,3,16,17
    if [[ ! -s "$bank/extend.id" ]]; then
        sbatch --parsable -p short --nice=900 -c 3 --chdir=/tmp --array="$list%1" --gres=gpu:a10:1 \
          --mem=16G -t 01:30:00 -J ild-extend -o "$PWD/$bank/extend-%A_%a.log" \
          --wrap="bash '$PWD/job.sh' full $bank \$SLURM_ARRAY_TASK_ID" > "$bank/extend.id"
    fi
    echo "$bank $(cat "$bank/extend.id")"
done
