#!/usr/bin/env bash
set -eu -o pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/covherding_residual_metric_20261211
src=$p/cifar100_herding_20261119/source
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MPLCONFIGDIR="$work/$1/mpl_cache" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/covherding_uncertainty_curve_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
TMPDIR="$(mktemp -d "$work/$1/.tmp.XXXXXXXX")"
export TMPDIR
chmod 700 "$TMPDIR"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
cd "$src"
"$p/daphna_lab/.venv-vast/bin/python" -u "$work/pilot.py" "$@"
