#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    args=(--parsable --chdir=/tmp -p short --nice=100 --kill-on-invalid-dep=yes -c 3)
    if [[ ! -s "$bank/prepare.id" ]]; then
        sbatch "${args[@]}" --mem=28G -t 01:30:00 -J npc-agree-map -o "$PWD/$bank/prepare-%j.log" \
            --wrap="bash '$PWD/job.sh' prepare $bank" > "$bank/prepare.id"
    fi
    end=19
    if [[ "$bank" == imagenet50 ]];then end=17;fi
    if [[ ! -s "$bank/runs.id" ]]; then
        sbatch "${args[@]}" --dependency="afterok:$(cat "$bank/prepare.id")" --array="0-$end%3" \
            --gres=gpu:a10:1 --mem=32G -t 05:30:00 -J npc-agree -o "$PWD/$bank/run-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' run $bank \$SLURM_ARRAY_TASK_ID" > "$bank/runs.id"
    fi
    echo "$bank $(cat "$bank/prepare.id") $(cat "$bank/runs.id")"
done
