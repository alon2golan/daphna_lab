#!/usr/bin/env bash
# Retry only failed array elements whose logs match the original import error.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/lock; flock -x 9
for bank in simclr imagenet50 byol; do
    id=$(cat "$bank/jobs.id")
    tasks=()
    for log in logs/"$bank-$id"_*.log; do
        [[ -f "$log" ]] || continue
        grep -Fq "ImportError: cannot import name 'target_weights' from 'weights'" "$log" || continue
        part=${log%.log}; i=${part##*_}
        [[ "$i" =~ ^[0-9]+$ ]] || exit 1
        [[ ! -s "$bank/retry-$i.id" ]] || continue
        state=$(sacct -X -n -j "${id}_${i}" --format=State -P | head -1)
        [[ "$state" == FAILED* ]] || continue
        tasks+=("$i")
    done
    if (( ${#tasks[@]} )); then
        list=$(IFS=,; echo "${tasks[*]}")
        retry=$(sbatch --parsable -p short --nice=1500 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=22G -t 02:00:00 \
          --array="$list%1" -J "margin-$bank-fix" -o "$PWD/logs/$bank-%A_%a.log" \
          --wrap="bash '$PWD/job.sh' $bank \$SLURM_ARRAY_TASK_ID")
        for i in "${tasks[@]}"; do echo "$retry" >"$bank/retry-$i.id"; done
        echo "$bank $list $retry"
    fi
done
