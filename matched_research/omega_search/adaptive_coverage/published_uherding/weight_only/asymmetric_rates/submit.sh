#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -s original_gate.csv ]]; then
    echo "The verified original asymmetric gate is required before submitting" >&2
    exit 2
fi
python3 - <<'PY'
import csv
rows=list(csv.DictReader(open("original_gate.csv")))
expected={(f"asym{n}", r) for n in (20,30,40,50) for r in ("released_uherding_byol","released_uherding_unit")}
assert len(rows)==8 and {(r["condition"],r["reference"]) for r in rows}==expected
assert all(r["passes"]=="True" and float(r["gain_pp"])>=.5 and int(r["wins"])>=4 and int(r["budgets"])==5 for r in rows)
PY
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-01,dumfries-[004-010],binky-[01-05],firth-02')
prep=$(sbatch "${opts[@]}" --mem=14G -c 2 -t 00:30:00 -J urates-setup -o 'prep-%j.log' --wrap='bash job.sh prepare')
orders=$(sbatch "${opts[@]}" --dependency="afterok:$prep" --nice=420 --gres=gpu:a5000:1 --mem=48G -c 3 -t 03:00:00 --array=0-17%2 -J urates-order -o 'order-%A_%a.log' --wrap='bash job.sh acquire "$SLURM_ARRAY_TASK_ID"')
fits=$(sbatch "${opts[@]}" --dependency="aftercorr:$orders" --nice=500 --gres=gg:g0:1,vmem:8g --mem=20G -c 3 -t 01:45:00 --array=0-17%2 -J urates-head -o 'head-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
out=$(sbatch "${opts[@]}" --dependency="afterok:$fits" --mem=10G -c 2 -t 00:55:00 -J urates-export -o 'export-%j.log' --wrap='bash job.sh collect')
echo "prepare=$prep acquisitions=$orders native=$fits export=$out"
