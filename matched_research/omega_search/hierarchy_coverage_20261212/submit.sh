#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash tree_submit.sh
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/submit.lock
flock -x 9
submit() {
    local tag=$1; shift
    if [[ ! -s "logs/$tag.id" ]]; then
        sbatch --parsable -p short --kill-on-invalid-dep=yes -J "hh-$tag" -o "$PWD/logs/$tag-%A_%a.log" "$@" >"logs/$tag.id"
    fi
    echo "$tag,$(cat "logs/$tag.id")"
}
for bank in simclr imagenet50; do
    end=19; [[ $bank == simclr ]] || end=17
    for parent in probcover maxherding; do
        tag="$bank-$parent"
        submit "orders-$tag" --dependency="afterok:$(cat "$bank/tree.id")" -c 3 --mem=52G -t 06:00:00 --wrap="bash job.sh acquire.py $bank $parent"
        submit "setup-$tag" --dependency="afterok:$(cat "logs/orders-$tag.id")" -c 3 --mem=18G -t 01:15:00 --wrap="bash job.sh score.py setup $bank $parent"
        submit "fits-$tag" --dependency="afterok:$(cat "logs/setup-$tag.id")" --gres=gpu:a10:1 -c 3 --mem=27G -t 03:00:00 --array="0-$end%2" --wrap="bash job.sh score.py fit $bank $parent \$SLURM_ARRAY_TASK_ID"
    done
done
