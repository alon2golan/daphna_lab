#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=${JACKKNIFE_PYTHON:-/private/tmp/gv-local-simclr-20261211/venv/bin/python}
"$py" -u score.py &
scorer=$!
"$py" -u orders.py
"$py" -u diagnostics.py
wait "$scorer"
