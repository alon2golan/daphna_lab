#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/covherding_nearest_rival_20261211
src=$p/cifar100_herding_20261119/source
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MPLCONFIGDIR="$w/$1/mpl_cache" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$w/pinned:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/covherding_uncertainty_curve_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
if [[ $2 == order ]]; then
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/choose.py" "$1"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/driver.py" "$@"
