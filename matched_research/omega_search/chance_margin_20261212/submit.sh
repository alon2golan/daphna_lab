#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/lock; flock -x 9
test -s ../graph_variance_weight_20261211/archive_native.csv
if [[ ! -e archive_native.csv ]]; then ln -s ../graph_variance_weight_20261211/archive_native.csv archive_native.csv; fi
for bank in simclr imagenet50 byol; do
    mkdir -p "$bank"
    end=9; [[ $bank != imagenet50 ]] || end=8
    if [[ ! -s $bank/jobs.id ]]; then
        sbatch --parsable -p short --nice=1500 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=22G -t 02:00:00 \
          --array="0-$end%1" -J "margin-$bank" -o "$PWD/logs/$bank-%A_%a.log" \
          --wrap="bash '$PWD/job.sh' $bank \$SLURM_ARRAY_TASK_ID" > "$bank/jobs.id.pending"
        mv "$bank/jobs.id.pending" "$bank/jobs.id"
    fi
    echo "$bank $(cat "$bank/jobs.id")"
done
