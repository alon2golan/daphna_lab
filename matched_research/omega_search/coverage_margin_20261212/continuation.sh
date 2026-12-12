#!/usr/bin/env bash
# The two shared-start checks passed the 3/4 screen on clean labels. Keep both
# matched arms, all budgets, clean and the separate fixed CIFAR-100N evaluation.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
if [[ "${1:-}" == run ]]; then
    if (( $2 < 8 )); then
        bank=byol
        if (( $2 >= 4 )); then bank=simclr; fi
        exec bash ../spectral_start_20261212/job.sh full "$bank" "$(($2 % 4))"
    else
        bank=byol
        if (( $2 % 2 )); then bank=simclr; fi
        label=clean
        if (( $2 >= 10 )); then label=cifar100n; fi
        exec bash job.sh "$bank" "$label" margin_pc full
    fi
fi
exec 9>logs/lock; flock -x 9
for group in 'spectral 0-7' 'ordinary 8-11'; do
    read -r name span <<< "$group"
    file="continued_$name.id"
    [[ ! -s $file ]] || continue
    ready=yes
    for bank in byol simclr; do
        for label in clean cifar100n; do
            if [[ $name == spectral ]]; then
                for arm in seed_pc seed_shared_pc; do
                    path="../spectral_start_20261212/$bank/native/${label}_$arm.csv"
                    if [[ ! -f $path || $(wc -l < "$path") -lt 5 ]]; then ready=no; fi
                done
            else
                path="$bank/native/${label}_margin_pc.csv"
                if [[ ! -f $path || $(wc -l < "$path") -lt 5 ]]; then ready=no; fi
            fi
        done
    done
    if [[ $ready != yes ]]; then echo "Waiting for $group"; continue; fi
    sbatch --parsable -p short --nice=2310 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=19G -t 01:00:00 \
        --array="$span%1" -J "score-$name" -o "$PWD/logs/more-%A_%a.log" \
        --wrap="bash '$PWD/continuation.sh' run \$SLURM_ARRAY_TASK_ID" > "$file.pending"
    mv "$file.pending" "$file"
    echo "$group $(cat "$file")"
done
