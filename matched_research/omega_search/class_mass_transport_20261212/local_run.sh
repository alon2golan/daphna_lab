#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
log=/private/tmp/class-mass-transport-local-20261212
mkdir -p "$log" fresh_simclr/orders
"$py" -Bu local.py clean sym30 asym20 > "$log/clean.log" 2>&1 & a=$!
"$py" -Bu local.py sym20 sym40 asym30 > "$log/symmetric.log" 2>&1 & b=$!
"$py" -Bu local.py sym50 cifar100n asym40 asym50 > "$log/rest.log" 2>&1 & c=$!
"$py" -Bu local_score.py > "$log/native.log" 2>&1 & d=$!
wait "$a"; wait "$b"; wait "$c"; wait "$d"
