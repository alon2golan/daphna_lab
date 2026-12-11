#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/tmp/gv-local-simclr-20261211/venv/bin/python
bash start_orders.sh
for stage in nearest native; do for bank in local_simclr portable_stl; do
 if [[ $stage == native && $bank == local_simclr ]]; then
   OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 "$py" -u evaluate_unit.py "$bank" "$stage" > "$bank/$stage.log" 2>&1
 else
   "$py" -u evaluate_unit.py "$bank" "$stage" > "$bank/$stage.log" 2>&1
 fi
done; done
