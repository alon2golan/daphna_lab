#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
root=$p/covherding_consensus_target_20261211
src=$p/cifar100_herding_20261119/source
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$root/$1/mpl_cache"
export PYTHONPATH="$p/covherding_balanced_coverage_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
if [[ "$2" == select ]]; then
    "$p/daphna_lab/.venv-vast/bin/python" -u "$root/select_targets.py" "$1"
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$root/score.py" "$1" prepare
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$root/score.py" "$@"
