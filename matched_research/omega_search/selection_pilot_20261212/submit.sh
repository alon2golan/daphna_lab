#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
archive=../graph_variance_weight_20261211/archive_native.csv
test -s "$archive"
[[ -s archive_native.csv ]] || ln -s "$archive" archive_native.csv
common=(--parsable -p short --nice=500 -c 3 --kill-on-invalid-dep=yes --chdir=/tmp)
for bank in simclr byol imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/prepare.id" ]]; then
        sbatch "${common[@]}" --mem=12G -t 00:20:00 -J delegate-prep -o "$PWD/$bank/order-%j.log" \
            --wrap="bash '$PWD/job.sh' prepare $bank" > "$bank/prepare.id"
    fi
    end=19
    if [[ "$bank" == imagenet50 ]]; then end=17; fi
    if [[ ! -s "$bank/screen.id" ]]; then
        sbatch "${common[@]}" --dependency="afterok:$(cat "$bank/prepare.id")" --array="0-$end%1" \
            --gres=gpu:a10:1 --mem=16G -t 02:00:00 -J delegate-mlp -o "$PWD/$bank/screen-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' screen $bank \$SLURM_ARRAY_TASK_ID" > "$bank/screen.id"
    fi
    echo "$bank $(cat "$bank/prepare.id") $(cat "$bank/screen.id")"
done
