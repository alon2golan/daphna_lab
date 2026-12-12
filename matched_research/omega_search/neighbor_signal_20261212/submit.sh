#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
archive=../graph_variance_weight_20261211/archive_native.csv
test -s "$archive"
[[ -s archive_native.csv ]] || ln -s "$archive" archive_native.csv
common=(--parsable -p short --nice=1250 -c 3 --kill-on-invalid-dep=yes --chdir=/tmp)
for bank in simclr byol imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/order.id" ]]; then
        sbatch "${common[@]}" --mem=33G -t 02:00:00 -J signal-order -o "$PWD/$bank/order-%j.log" \
            --wrap="bash '$PWD/job.sh' order $bank" > "$bank/order.id"
    fi
    last=27
    [[ $bank != imagenet50 ]] || last=24
    if [[ ! -s "$bank/screen.id" ]]; then
        sbatch "${common[@]}" --dependency="afterok:$(cat "$bank/order.id")" --array="0-$last:3%1" \
            --gres=gpu:a10:1 --mem=16G -t 01:30:00 -J signal-head -o "$PWD/$bank/screen-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' screen $bank \$SLURM_ARRAY_TASK_ID" > "$bank/screen.id"
    fi
    echo "$bank $(cat "$bank/order.id") $(cat "$bank/screen.id")"
done
