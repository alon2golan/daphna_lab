#!/usr/bin/env bash
# Reuse all acquired orders. Retry only the original import failures.
set -euo pipefail
cd "$(dirname "$0")"
base=$(cd .. && pwd)
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for study in directional_label_weight_20261212 local_learning_progress_20261212; do
    cd "$base/$study"
    exec 9>submission.lock
    flock -x 9
    if [[ "$study" == directional* ]]; then
        arms=(directional_pc directional_max shuffled_pc shuffled_max)
        name=direction
    else
        arms=(progress_pc permuted_progress_pc)
        name=progress
    fi
    for bank in byol simclr imagenet50; do
        cases=(clean sym20 sym30 sym40 sym50 asym20 asym30 asym40 asym50)
        if [[ "$bank" != imagenet50 ]]; then cases+=(cifar100n); fi
        first="$bank/fit-import-check.id"
        rest="$bank/fit-import-retry.id"
        if [[ -s "$rest" ]]; then continue; fi
        original=$(cat "$bank/fit.id")
        i=0
        for c in "${cases[@]}"; do
            for a in "${arms[@]}"; do
                test -s "$bank/evaluation/orders/$c/$a.npz"
                test "$(wc -l < "$bank/counts/${c}_$a.csv")" -eq 15
                log="$bank/fit-${original}_$i.log"
                if [[ ! -s "$log" && -s "$bank/fit-repair.id" ]]; then
                    log="$bank/fit-repair-$(cat "$bank/fit-repair.id")_$i.log"
                fi
                grep -q "ImportError: cannot import name 'Continuation' from 'selector'" "$log"
                i=$((i+1))
            done
        done
        flags=(--parsable --chdir=/tmp -p short --nice=140 --exclude=wadi-04 -c 3 --mem=18G
               --gres=gpu:a10:1 -t 02:00:00 -J "$name-retry" -o "$PWD/$bank/fit-import-%A_%a.log"
               --wrap="bash '$PWD/job.sh' fit '$bank' \$SLURM_ARRAY_TASK_ID")
        if [[ ! -s "$first" ]]; then
            sbatch --array=0 "${flags[@]}" > "$first"
        fi
        sbatch --array="1-$((i-1))%2" --dependency="afterok:$(cat "$first")" \
            --kill-on-invalid-dep=yes "${flags[@]}" > "$rest"
        echo "$study $bank $(cat "$first") then $(cat "$rest")"
    done
    flock -u 9
done
