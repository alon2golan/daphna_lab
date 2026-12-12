#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    for method in maxherding probcover; do
        if [[ ! -s "$bank/$method.id" ]]; then
            sbatch --parsable -p short --chdir=/tmp --nice=150 -c 4 --mem=14G -t 01:00:00 \
                -J cell-prototype -o "$PWD/$bank/$method-%j.log" \
                --wrap="env OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u '$PWD/study.py' '$bank' '$method'" > "$bank/$method.id"
        fi
        echo "$bank $method $(cat "$bank/$method.id")"
    done
done
