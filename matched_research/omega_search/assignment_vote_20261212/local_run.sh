#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
log=/private/tmp/assignment-vote-local-20261212
mkdir -p "$log" fresh_simclr/orders
pids=()
for arm in assignment_max assignment_pc row_max row_pc; do
    "$py" -Bu local_orders.py "$arm" > "$log/$arm.log" 2>&1 & pids+=("$!")
done
"$py" -Bu local_score.py > "$log/mlp.log" 2>&1 & pids+=("$!")
for p in "${pids[@]}"; do wait "$p"; done
