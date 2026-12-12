#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
if [[ -s byol/0/asym40.csv || -s byol/asym40_archive.id ]]; then exit 0; fi
if [[ -s byol/asym40_recovery.id ]]; then
    grep -q 'FileNotFoundError: .*asym40_uherding' "byol/asym40-$(cat byol/asym40_recovery.id).log"
fi
sbatch --parsable -p short --chdir=/tmp --nice=150 -c 3 --mem=13G -t 01:30:00 \
    --exclude=wadi-04 -J byol-common-asym40 -o "$PWD/byol/asym40-%j.log" \
    --wrap="env OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u '$PWD/study.py' byol 7" > byol/asym40_archive.id
cat byol/asym40_archive.id
