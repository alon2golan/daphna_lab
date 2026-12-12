#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
archive=../graph_variance_weight_20261211/archive_native.csv
test -s "$archive"
[[ -s archive_native.csv ]] || ln -s "$archive" archive_native.csv
common=(--parsable -p short --nice=250 -c 3 --kill-on-invalid-dep=yes --chdir=/tmp)
for bank in simclr byol imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/order.id" ]]; then
        sbatch "${common[@]}" --mem=33G -t 03:00:00 -J deficit-order -o "$PWD/$bank/order-%j.log" \
            --wrap="bash '$PWD/job.sh' order $bank" > "$bank/order.id"
    fi
    echo "$bank $(cat "$bank/order.id")"
done
