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
    sbatch --parsable -p short --nice=1600 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=22G -t 01:15:00 \
        --array="0-14%2" -J "cov-margin" -o "$PWD/logs/task-%A_%a.log" \
        --wrap="bash '$PWD/array.sh' \$SLURM_ARRAY_TASK_ID" > launch.id.pending
    mv launch.id.pending launch.id
fi
cat launch.id
if [[ ! -s release.id ]]; then
    sbatch --parsable -p short --nice=1450 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=25G -t 01:55:00 \
        -J "actual-margin" -o "$PWD/logs/release-%j.log" \
        --wrap="bash '$PWD/release.sh' screen" > release.id.pending
    mv release.id.pending release.id
fi
cat release.id
