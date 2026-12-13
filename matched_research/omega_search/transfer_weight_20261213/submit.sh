#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/launch.lock; flock -x 9
ref=../graph_variance_weight_20261211
if [[ ! -f archive_native.csv ]];then cp "$ref/archive_native.csv" . ;fi
for bank in byol simclr imagenet50;do
    mkdir -p "$bank"
    if [[ ! -f "$bank/evaluation_manifest.json" ]]; then
        cp "$ref/$bank/evaluation_manifest.json" "$bank/"
    fi
    cmp "$ref/$bank/evaluation_manifest.json" "$bank/evaluation_manifest.json"
done
group="${1:-extend}"
[[ "$group" =~ ^[a-z0-9_]+$ && -s "$group.txt" ]]
count=$(wc -l < "$group.txt")
if [[ ! -s "$group.id" ]];then
    sbatch --parsable -p short --nice=2300 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=25G -t 01:20:00 \
        --array="0-$((count-1))%${2:-3}" -J "plug-$group" -o "$PWD/logs/$group-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' '$group' \$SLURM_ARRAY_TASK_ID" > "$group.id.pending"
    mv "$group.id.pending" "$group.id"
fi
cat "$group.id"
