#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:25:00
set -euo pipefail
base=/cs/labs/daphna/tomn/projects
export PYTHONPATH="$base/cifar100_js_followup_20261120/source:$base/vast_followup_20261024/runtime_deps:$base/vast_expanded_20261019/runtime_deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$base/omega_uncertainty_20261129/ranking"
exec "$base/daphna_lab/.venv-vast/bin/python" -u aum_audit.py "$1" "aum_audit_$1.csv"
