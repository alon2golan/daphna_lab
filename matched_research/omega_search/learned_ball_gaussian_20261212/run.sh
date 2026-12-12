#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=${BLEND_PYTHON:-/private/tmp/gv-local-simclr-20261211/venv/bin/python}
"$py" -Bu blend.py
"$py" -Bu score_blend.py
"$py" -B clean_native_replay.py
"$py" -B nearest_replay.py
"$py" -B intervals.py
"$py" -B real_checks.py
"$py" -B agreement_diagnostic.py
"$py" -B results.py
