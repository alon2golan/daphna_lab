#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/lock; flock -x 9
if [[ ! -s matched.id ]]; then
    sbatch --parsable -p short --nice=1950 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=20G -t 01:45:00 \
        --array="0,1,3,4%2" -J "fixed-orders" -o "$PWD/logs/matched-%A_%a.log" \
        --wrap="bash '$PWD/matched_job.sh' \$SLURM_ARRAY_TASK_ID primary" > matched.id.pending
    mv matched.id.pending matched.id
fi
cat matched.id
for n in 0 1 3 4; do
    if [[ -s "cross-$n.id" ]]; then continue;fi
    bank=byol;case=clean
    if [[ $n == 1 || $n == 4 ]];then bank=simclr;fi
    if (( n>=3 ));then case=cifar100n;fi
    file="../co_coverage_20261212/$bank/native/${case}_cross_pc.csv"
    [[ -f "$file" && $(wc -l < "$file") -ge 5 ]] || continue
    sbatch --parsable -p short --nice=2000 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=20G -t 01:15:00 \
        --dependency="afterok:$(cat matched.id)_$n" --kill-on-invalid-dep=yes -J "shared-seeds" -o "$PWD/logs/cross-%j.log" \
        --wrap="bash '$PWD/matched_job.sh' $n cross" > "cross-$n.id.pending"
    mv "cross-$n.id.pending" "cross-$n.id"
    echo "$n shared $(cat "cross-$n.id")"
done
