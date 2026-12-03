#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_previous_batch_gate_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$w:$p/cifar100_class_overlap_forks_20261203:$p/cifar100_agreement_mix_forks_20261203:$p/cifar100_residual_support_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/study.py"
