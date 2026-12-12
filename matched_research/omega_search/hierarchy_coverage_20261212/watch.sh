#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=${HIERARCHY_PYTHON:-/private/tmp/gv-local-simclr-20261211/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for check in {1..85}; do
    if bash sync.sh; then
        "$python" analysis.py
        if "$python" status.py --require-complete; then exit 0; else result=$?; fi
        if [[ $result != 75 ]]; then exit "$result"; fi
    fi
    sleep 45
done
exit 75
