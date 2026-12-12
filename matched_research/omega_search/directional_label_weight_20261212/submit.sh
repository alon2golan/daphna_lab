#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
archive=../graph_variance_weight_20261211/archive_native.csv
test -s "$archive"
if [[ ! -e archive_native.csv ]]; then ln -s "$archive" archive_native.csv; fi
mkdir -p mpl
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    args=(--parsable --chdir=/tmp -p short --nice=120 --kill-on-invalid-dep=yes -c 3)
    end=39
    if [[ "$bank" == imagenet50 ]]; then end=35; fi
    if [[ ! -s "$bank/prep.id" ]]; then
        sbatch "${args[@]}" --mem=38G -t 02:00:00 -J direction-map -o "$PWD/$bank/prep-%j.log" \
            --wrap="bash '$PWD/job.sh' prepare $bank" > "$bank/prep.id"
    fi
    if [[ ! -s "$bank/order.id" ]]; then
        sbatch "${args[@]}" --dependency="afterok:$(cat "$bank/prep.id")" --array="0-$end%3" --mem=19G \
            -t 02:30:00 -J direction-order -o "$PWD/$bank/order-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' acquire $bank \$SLURM_ARRAY_TASK_ID" > "$bank/order.id"
    fi
    if [[ ! -s "$bank/fit.id" ]]; then
        sbatch "${args[@]}" --dependency="aftercorr:$(cat "$bank/order.id")" --array="0-$end%2" --mem=18G \
            --gres=gpu:a10:1 -t 02:00:00 -J direction-fit -o "$PWD/$bank/fit-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' fit $bank \$SLURM_ARRAY_TASK_ID" > "$bank/fit.id"
    fi
    echo "$bank $(cat "$bank/prep.id") $(cat "$bank/order.id") $(cat "$bank/fit.id")"
done
