#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
test -s ../graph_variance_weight_20261211/archive_native.csv
[[ -e archive_native.csv ]] || ln -s ../graph_variance_weight_20261211/archive_native.csv archive_native.csv
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    test -s "../directional_label_weight_20261212/$bank/evaluation_manifest.json"
    [[ -e "$bank/evaluation_manifest.json" ]] || ln -s "../../directional_label_weight_20261212/$bank/evaluation_manifest.json" "$bank/evaluation_manifest.json"
    end=19
    [[ "$bank" == imagenet50 ]] && end=17
    flags=(--parsable -p short --chdir=/tmp --nice=140 --kill-on-invalid-dep=yes -c 3 --mem=18G)
    if [[ ! -s "$bank/order.id" ]]; then
        sbatch "${flags[@]}" --array="0-$end%3" -t 02:00:00 -J progress-order -o "$PWD/$bank/order-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' acquire '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/order.id"
    fi
    if [[ ! -s "$bank/fit.id" ]]; then
        sbatch "${flags[@]}" --dependency="aftercorr:$(cat "$bank/order.id")" --array="0-$end%2" \
            --gres=gpu:a10:1 -t 01:30:00 -J progress-fit -o "$PWD/$bank/fit-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' fit '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/fit.id"
    fi
    echo "$bank $(cat "$bank/order.id") $(cat "$bank/fit.id")"
done
