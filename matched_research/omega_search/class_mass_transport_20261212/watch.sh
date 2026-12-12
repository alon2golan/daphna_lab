#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for iteration in {1..105}; do
    if bash sync.sh; then
        complete=$("$py" -c 'import report; print(report.report())')
        "$py" -c 'import pandas as pd; from pathlib import Path; f=Path("accuracy.csv"); print(pd.read_csv(f).groupby(["bank","metric"]).size().to_dict()) if f.exists() else None'
        if [[ $complete == True ]]; then "$py" report.py --verify; exit 0; fi
    fi
    sleep 40
done
exit 75
