#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for b in byol simclr; do
    mkdir -p "$b"
    opts=(--parsable -p short --chdir=/tmp --nice=160 --exclude=wadi-04 -c 3 --mem=18G -t 02:00:00)
    if [[ ! -s "$b/readouts.id" ]]; then
        sbatch "${opts[@]}" -J "pc-extend-$b" -o "$PWD/$b/readouts-%j.log" \
            --wrap="bash '$PWD/job.sh' '$b'" > "$b/readouts.id"
    fi
    if [[ ! -s "$b/native.id" ]]; then
        sbatch "${opts[@]}" --gres=gpu:a10:1 --array=0-9%2 --kill-on-invalid-dep=yes \
            --dependency="afterok:$(cat "$b/readouts.id")" -J "grid-extend-$b" -o "$PWD/$b/native-%A_%a.log" \
            --wrap="bash '$PWD/job.sh' '$b' \$SLURM_ARRAY_TASK_ID" > "$b/native.id"
    fi
    echo "$b $(cat "$b/readouts.id") $(cat "$b/native.id")"
done
