#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/covherding_degree_preserving_probcover_20261211
src=$p/cifar100_herding_20261119/source
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$work/$1/mpl_cache"
export PYTHONPATH="$p/covherding_consensus_probcover_fixed_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/covherding_uncertainty_curve_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/degree.py" "$@"
