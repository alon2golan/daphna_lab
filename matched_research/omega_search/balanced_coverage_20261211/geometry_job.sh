#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$p/cifar100_herding_20261119/source:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$p/covherding_balanced_coverage_20261211/geometry.py" "$1"
