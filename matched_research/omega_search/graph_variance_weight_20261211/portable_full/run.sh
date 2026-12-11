#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
data=/private/tmp/gv-full-simclr-20261211
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
mkdir -p "$data"
if [[ ! -s manifest.json ]];then "$py" -u prepare.py > "$data/prepare.log" 2>&1;fi
"$py" -u evaluate_full.py > "$data/evaluation.log" 2>&1 &
fit=$!
if [[ ! -s geometry.json ]];then "$py" -u geometry.py > "$data/geometry.log" 2>&1;fi
"$py" -u u_full.py > "$data/u.log" 2>&1
wait "$fit"
"$py" report.py
