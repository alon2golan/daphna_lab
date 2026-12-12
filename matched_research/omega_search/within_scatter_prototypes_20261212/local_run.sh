#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
stage=${1:-screen}
while [ ! -s fresh_simclr/geometry.json ]; do sleep 5; done
"$py" -Bu study.py "$stage" fresh_simclr all
