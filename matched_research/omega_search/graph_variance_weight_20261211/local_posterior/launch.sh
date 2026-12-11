#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/tmp/gv-local-simclr-20261211/venv/bin/python
for bank in local_simclr portable_stl; do
    "$py" -u orders.py "$bank"
    "$py" -u readout.py "$bank" nearest
done
for bank in local_simclr portable_stl; do "$py" -u readout.py "$bank" native; done
"$py" report.py
"$py" verify.py
