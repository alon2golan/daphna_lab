#!/usr/bin/env bash
set -euo pipefail
here=/cs/labs/daphna/tomn/projects/within_scatter_prototypes_20261212
py=/cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONDONTWRITEBYTECODE=1
cd "$here"
if [[ $1 == prepare ]]; then exec "$py" -Bu bank_io.py "$2"; fi
exec "$py" -Bu study.py "$@"
