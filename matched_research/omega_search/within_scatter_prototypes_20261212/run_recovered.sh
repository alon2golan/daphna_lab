#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
while [[ ! -s ../local_bank_recovery_20261212/byol_geometry.json ]]; do sleep 5; done
if [[ ! -s recovered_byol/geometry.json ]]; then "$py" -Bu bank_io.py recovered_byol; fi
"$py" -Bu study.py screen recovered_byol all
"$py" -Bu study.py extended recovered_byol all
