#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/job.id" ]]; then
        sbatch --parsable -p short --chdir=/tmp --nice=150 -c 3 --mem=12G -t 00:40:00 \
            --exclude=wadi-04 -J class-peer-signal -o "$PWD/$bank/run-%j.log" \
            --wrap="env OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u '$PWD/study.py' '$bank'" > "$bank/job.id"
    fi
    echo "$bank $(cat "$bank/job.id")"
done
