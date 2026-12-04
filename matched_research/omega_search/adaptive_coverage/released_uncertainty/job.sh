#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_covherding_uncertainty_20261204
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$p/cifar100_published_uherding_byol_20261203:$p/cifar100_released_weight_only_20261203:$p/cifar100_uncertain_uncovered_20261203:$p/cifar100_herding_20261119/source:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$p/cifar100_herding_20261119/source"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/experiment.py" "$@"
