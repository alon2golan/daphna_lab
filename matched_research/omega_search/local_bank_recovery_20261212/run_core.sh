#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bank=$1
data=/private/tmp/local-bank-recovery-20261212/$bank
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -u reference_runs.py "$bank" acquire clean sym20 sym40 cifar100n asym30 asym50 > "$data/acquire_a.log" 2>&1 &
acq_a=$!
"$py" -u reference_runs.py "$bank" acquire sym30 sym50 asym20 asym40 > "$data/acquire_b.log" 2>&1 &
acq_b=$!
"$py" -u reference_runs.py "$bank" maxherding > "$data/eval_max.log" 2>&1 &
eval_max=$!
"$py" -u reference_runs.py "$bank" probcover > "$data/eval_pc.log" 2>&1 &
eval_pc=$!
"$py" -u reference_runs.py "$bank" uherding > "$data/eval_u.log" 2>&1 &
eval_u=$!
result=0
for child in "$acq_a" "$acq_b" "$eval_max" "$eval_pc" "$eval_u"; do
    wait "$child" || result=1
done
exit "$result"
