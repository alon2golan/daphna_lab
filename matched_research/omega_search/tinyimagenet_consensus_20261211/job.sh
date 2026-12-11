#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/tinyimagenet_consensus_20261211
export TMPDIR="$w/tmp/${SLURM_JOB_ID:-manual}-${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMPDIR"
src=$p/cifar100_herding_20261119/source
off=$p/cifar_matched_npc_20261127
up=$off/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al
export PYTHONPATH="$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$up:$off/source:$off/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$w/mpl_cache"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/study.py" "$@"
