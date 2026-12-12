#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
while ! test -s /private/tmp/released-transfer-cpu-20261212/distances.npy; do sleep 6; done
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 /private/tmp/gv-local-simclr-20261211/venv/bin/python -u "$base/fast.py"
