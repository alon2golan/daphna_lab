#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in simclr imagenet50; do
    [[ -s "$bank/asym_recovery.id" ]] && continue
    original=$(cat "$bank/job.id")
    sbatch --parsable -p short --chdir=/tmp --nice=150 -c 3 --mem=13G -t 01:30:00 \
        --dependency="afterany:$original" --array=5-8%4 -J common-agree-asym -o "$PWD/$bank/run-%A_%a.log" \
        --wrap="env OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u '$PWD/study.py' '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/asym_recovery.id"
    echo "$bank $(cat "$bank/asym_recovery.id")"
done
