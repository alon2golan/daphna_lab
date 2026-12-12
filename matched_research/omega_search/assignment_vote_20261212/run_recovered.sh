#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
while [[ ! -s /private/tmp/local-bank-recovery-20261212/byol/orders/probcover.npy || ! -s recovered_byol/partition.json ]]; do sleep 5; done
run() { "$py" -Bu recovered_byol.py orders "$1" && "$py" -Bu recovered_byol.py score "$1"; }
run assignment_pc > /private/tmp/assignment-recovered-global-20261212.log 2>&1 & a=$!
run row_pc > /private/tmp/assignment-recovered-row-20261212.log 2>&1 & b=$!
wait "$a";wait "$b"
