#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
official=$p/cifar_matched_npc_20261127
src=$official/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al
export PYTHONPATH="$official/source:$src:$official/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$p/imagenet50_covsplit_20261208/npc.py" "$@"
