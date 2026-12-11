#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=/tmp/gv-local-simclr-20261211
py="$base/venv/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
test -e "$base/cifar-100-python/train" && test -e "$base/human.pt" && test -e "$base/prob_cover.py"
[[ -s manifest.json && -s "$base/test.npy" ]] || "$py" -u extract.py
[[ -s "$base/orders/geometry.json" ]] || "$py" -u select_local.py
cp "$base/orders/geometry.json" geometry.json
"$py" verify.py
"$py" nearest.py
"$py" -u native.py uorders > "$base/uorders.log" 2>&1 &
u_pid=$!
"$py" -u native.py fit > "$base/fit.log" 2>&1
wait "$u_pid"
"$py" -u native.py fit
"$py" nearest.py
"$py" report.py
