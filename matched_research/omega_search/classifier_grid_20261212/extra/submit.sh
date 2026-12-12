#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for b in barlow moco; do
    mkdir -p "$b"
    [[ ! -s "$b/readouts.id" ]] || continue
    sbatch --parsable -p short --chdir=/tmp --nice=80 --exclude=wadi-04 -c 6 --mem=14G -t 01:30:00 \
        -J "heads-$b" -o "$PWD/$b/readouts-%j.log" \
        --wrap="env OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u '$PWD/readouts.py' '$b'" > "$b/readouts.id"
    echo "$b $(cat "$b/readouts.id")"
done
