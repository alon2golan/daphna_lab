#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
r=$p/covherding_consensus_target_20261211
src=$p/cifar100_herding_20261119/source
official=$p/cifar_matched_npc_20261127
upstream=$official/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al
export PYTHONPATH="$p/covherding_balanced_coverage_20261211:$src:$upstream:$official/source:$official/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$src"
script=${1:-released_typiclust}
if [[ $# -gt 0 ]]; then shift; fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$r/$script.py" "$@"
