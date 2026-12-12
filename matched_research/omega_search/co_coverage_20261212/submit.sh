#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/lock; flock -x 9
test -s ../graph_variance_weight_20261211/archive_native.csv
if [[ ! -e archive_native.csv ]]; then ln -s ../graph_variance_weight_20261211/archive_native.csv archive_native.csv; fi
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ! -e "$bank/evaluation_manifest.json" ]]; then ln -s ../../graph_variance_weight_20261211/"$bank"/evaluation_manifest.json "$bank"/evaluation_manifest.json; fi
done
# Each index writes a distinct history. One array limits simultaneous use.
if [[ ! -s launch.id ]]; then
    sbatch --parsable -p short --nice=2250 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=26G -t 01:15:00 \
        --array="0-24%2" -J "cover-product" -o "$PWD/logs/task-%A_%a.log" \
        --wrap="bash '$PWD/array.sh' \$SLURM_ARRAY_TASK_ID" > launch.id.pending
    mv launch.id.pending launch.id
fi
cat launch.id
