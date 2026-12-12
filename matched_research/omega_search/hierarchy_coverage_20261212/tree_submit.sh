#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/tree_submit.lock
flock -x 9
for bank in simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/tree.id" ]]; then
        sbatch --parsable -p short -c 4 --mem=28G -t 02:00:00 -J "hh-tree-${bank}" -o "$PWD/logs/tree-${bank}-%j.log" --wrap="bash job.sh tree_job.py $bank" > "$bank/tree.id"
    fi
    cat "$bank/tree.id"
done
