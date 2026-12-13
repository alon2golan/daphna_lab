#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/lock; flock -x 9
id=$(cat primary.id)
todo=()
for n in 0 1 2 3 4; do
    if [[ -s "import-$n.id" ]]; then continue; fi
    log="logs/repeats-${id}_$n.log"
    [[ -s "$log" ]] || continue
    grep -q "ImportError: cannot import name 'Continuation' from 'selector'" "$log" || continue
    state=$(sacct -X -n -j "${id}_${n}" --format=State -P | head -1)
    if [[ "$state" == FAILED* ]];then todo+=("$n");fi
done
if (( ${#todo[@]} ));then
    list=$(IFS=,;echo "${todo[*]}")
    new=$(sbatch --parsable -p short --nice=2300 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=20G -t 01:15:00 \
        --array="$list%2" -J "eval-replay" -o "$PWD/logs/repeats-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' \$SLURM_ARRAY_TASK_ID primary")
    for n in "${todo[@]}"; do echo "$new" >"import-$n.id";done
    echo "restarted $list $new"
fi
