#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
if [[ "$1" == portable ]]; then banks=(fresh_simclr); else banks=(byol simclr imagenet50); fi
for bank in "${banks[@]}"; do
    count=1
    if [[ "$bank" == fresh_simclr ]]; then count=2; test -s inputs/manifest.json; fi
    mkdir -p "runs/$bank"
    for ((shard=0;shard<count;shard++)); do
        path="runs/$bank/job-$shard.id"
        if [[ -s "$path" && ${2:-} == --retry-failed ]]; then
            old_id=$(cat "$path")
            state=$(sacct -n -X -j "$old_id" -o state -P | head -1)
            if [[ "$state" == FAILED || "$state" == OUT_OF_MEMORY || "$state" == NODE_FAIL ]]; then
                mv -n "$path" "runs/$bank/failed-$old_id.id"
            fi
        fi
        if [[ ! -s "$path" ]]; then
            sbatch --parsable --chdir=/cs/labs/daphna/tomn/projects -p short -c 4 --mem=18G -t 01:10:00 --gres=gg:g0:1,vmem:8g \
                --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' \
                --job-name=peer-gate --output="$PWD/log-$bank-%j.txt" \
                --wrap="cd $PWD && OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u run.py $bank $shard $count" > "$path"
        fi
        cat "$path"
    done
done
