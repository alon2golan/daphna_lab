#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for b in barlow moco; do
    if [[ ! -s "$b/calibration.json" ]]; then echo "$b awaiting calibration"; continue; fi
    if grep -q '^  "radius": 0.65,' "$b/calibration.json"; then echo "$b identical to 0.65"; continue; fi
    [[ ! -s "$b/native.id" ]] || continue
    sbatch --parsable -p short --chdir=/tmp --nice=180 --exclude=wadi-04 -c 3 --mem=18G -t 04:00:00 \
        --gres=gpu:a10:1 --array=0-9%3 -J "pc-grid-$b" -o "$PWD/$b/native-%A_%a.log" \
        --wrap="bash '$PWD/native_job.sh' '$b' \$SLURM_ARRAY_TASK_ID" > "$b/native.id"
    echo "$b $(cat "$b/native.id")"
done
