#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    if [[ ! -s "$bank.id" ]]; then
        sbatch --parsable -p short --chdir=/tmp --nice=150 -c 2 --mem=24G -t 00:50:00 -J label-progress \
            -o "$PWD/$bank-%j.log" --wrap="bash '$PWD/job.sh' '$bank'" > "$bank.id"
    fi
    echo "$bank $(cat "$bank.id")"
done
