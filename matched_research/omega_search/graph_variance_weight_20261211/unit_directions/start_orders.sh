#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/tmp/gv-local-simclr-20261211/venv/bin/python
for bank in local_simclr portable_stl; do
 mkdir -p "$bank"
 [[ -s "$bank/audit.json" ]] || "$py" -u orders.py "$bank" > "$bank/acquisition.log" 2>&1
done
