#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=2
while [[ ! -s ../local_bank_recovery_20261212/byol_geometry.json ]]; do sleep 5; done
/private/tmp/gv-local-simclr-20261211/venv/bin/python -Bu independent_diffusion.py recovered_byol
