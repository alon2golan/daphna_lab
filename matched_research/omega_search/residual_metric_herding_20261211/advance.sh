#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
bank=$1
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
python3 report.py "$bank"
if ! python3 - "$bank" <<'PY'
import csv,sys
with open(sys.argv[1]+"/summary.csv") as f:
    rows=list(csv.DictReader(f))
assert len(rows)==(5 if sys.argv[1]=="imagenet50" else 6)
sys.exit(0 if all(r["advance_native"]=="True" for r in rows) else 1)
PY
then
    echo "Bank did not advance to native fits"
    exit 0
fi
exec 9>"$bank/native.lock"
flock -x 9
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02')
end=5
if [[ "$bank" == imagenet50 ]]; then end=4; fi
[[ -s $bank/prep.id ]] || sbatch "${opts[@]}" -c 2 --mem=12G -t 01:30:00 -J metric-prep -o "$bank/prep-%j.log" --wrap="bash job.sh $bank prepare" > "$bank/prep.id"
[[ -s $bank/fit.id ]] || sbatch "${opts[@]}" --dependency="afterok:$(cat "$bank/prep.id")" --array="0-$end%2" --gres=gg:g0:1,vmem:8g -c 3 --mem=20G -t 03:00:00 -J metric-fit -o "$bank/fit-%A_%a.log" --wrap="bash job.sh $bank fit \$SLURM_ARRAY_TASK_ID" > "$bank/fit.id"
[[ -s $bank/export.id ]] || sbatch "${opts[@]}" --dependency="afterok:$(cat "$bank/fit.id")" -c 2 --mem=12G -t 01:00:00 -J metric-exp -o "$bank/export-%j.log" --wrap="bash job.sh $bank export" > "$bank/export.id"
