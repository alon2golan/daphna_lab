#!/usr/bin/env bash
# One atomic refresh by default. Stop on an error or after all 975 valid sets were fitted.
set -euo pipefail
cd "$(dirname "$0")"
for ((i=1; i<=${1:-1}; ++i)); do
  if (( i>1 )); then sleep "${2:-120}"; fi
  date
  # Native jobs write the prediction archive just before each new metric.
  # A pull racing this pair can retrieve one file a checkpoint ahead of its partner.
  if ! (bash sync.sh && python3 report.py); then
    sleep 3
    bash sync.sh
    python3 report.py
  fi
  if python3 - <<'PY'
import pandas as pd
x=pd.read_csv('accuracy.csv')
print('Verified MLP fits:',x.mlp.count(),'of 975')
print('Latest budget by bank and condition')
print(x[x.mlp.notna()].pivot_table(index='bank',columns='condition',values='budget',aggfunc='max').fillna(0).astype(int))
raise SystemExit(int(x.mlp.count()!=975))
PY
  then exit 0; fi
  if grep -lE 'Traceback|CANCELLED|OUT_OF_MEMORY|TIME LIMIT|oom_kill|Segmentation fault' logs/*-train_mlp-*.log; then
    exit 1
  fi
done
