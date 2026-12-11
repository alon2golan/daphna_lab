#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/covherding_consensus_1nn_confirmation_20261211
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$w/pinned:$p/covherding_balanced_coverage_20261211:$p/covherding_uncertainty_curve_20261211:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/$1.py"
