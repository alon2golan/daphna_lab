#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
root=$p/covherding_balanced_coverage_20261211
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
cd "$src"
case "${2:-radius}" in
    radius) runner=select_order.py ;;
    gaussian) runner=gaussian_order.py ;;
    control) exec "$p/daphna_lab/.venv-vast/bin/python" "$root/select_order.py" "$1" --control-only ;;
    *) exit 2 ;;
esac
exec "$p/daphna_lab/.venv-vast/bin/python" "$root/$runner" "$1"
