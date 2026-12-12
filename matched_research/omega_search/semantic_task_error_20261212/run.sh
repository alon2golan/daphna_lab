#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python=${SEMANTIC_PYTHON:-/private/tmp/gv-local-simclr-20261211/venv/bin/python}
bank=${1:?cifar or stl}
if [[ ! -s "$bank/geometry.json" ]] || ! grep -q '"raw_maxherding": {' "$bank/geometry.json"; then
    "$python" -u acquire.py "$bank"
fi
for arm in graph_probcover raw_probcover graph_maxherding raw_maxherding; do
    "$python" -u evaluate.py "$bank" "$arm"
done
"$python" -u report.py "$bank"
