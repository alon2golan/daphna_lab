#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python=${RELATIVE_DENSITY_PYTHON:-/private/tmp/gv-local-simclr-20261211/venv/bin/python}
bank=${1:?specify cifar or stl}
if [[ ! -s "$bank/maxherding.npy" || ! -s "$bank/probcover.npy" ]]; then
    "$python" -u orders.py "$bank"
fi
"$python" -u score.py "$bank" nearest
"$python" -u score.py "$bank" native
if [[ ! -s "$bank/neighbor_purity.csv" ]]; then "$python" -u mechanism.py "$bank"; fi
if [[ -s cifar/neighbor_purity.csv && -s stl/neighbor_purity.csv ]] &&
   [[ $(wc -l < cifar/native.csv) -eq 81 && $(wc -l < stl/native.csv) -eq 73 ]]; then
    "$python" results.py
fi
