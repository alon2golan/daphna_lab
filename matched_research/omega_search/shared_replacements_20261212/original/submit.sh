#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
origin=../../graph_variance_weight_20261211/archive_native.csv
test -s "$origin"
if [[ ! -e archive_native.csv ]]; then ln -s "$origin" archive_native.csv; fi
common=(--parsable -p short --nice=100 --kill-on-invalid-dep=yes --chdir=/tmp)
for b in byol simclr imagenet50; do
    mkdir -p "$b"
    if [[ ! -s "$b/order.id" ]]; then
        sbatch "${common[@]}" -c 4 --mem=39G -t 04:00:00 -J shared-order -o "$PWD/$b/order-%j.log" \
            --wrap="bash '$PWD/job.sh' order $b" > "$b/order.id"
    fi
    if [[ ! -s "$b/prepare.id" ]]; then
        sbatch "${common[@]}" --dependency="afterok:$(cat "$b/order.id")" -c 3 --mem=16G -t 01:00:00 \
            -J shared-1nn -o "$PWD/$b/prepare-%j.log" --wrap="bash '$PWD/job.sh' prepare $b" > "$b/prepare.id"
    fi
    end=19
    if [[ "$b" == imagenet50 ]]; then end=17; fi
    if [[ ! -s "$b/fit.id" ]]; then
        sbatch "${common[@]}" --dependency="afterok:$(cat "$b/prepare.id")" --array="0-$end%2" \
            --gres=gpu:a10:1 -c 3 --mem=18G -t 03:00:00 -J shared-fit -o "$PWD/$b/fit-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' fit $b \$SLURM_ARRAY_TASK_ID" > "$b/fit.id"
    fi
    echo "$b $(cat "$b/order.id") $(cat "$b/prepare.id") $(cat "$b/fit.id")"
done
