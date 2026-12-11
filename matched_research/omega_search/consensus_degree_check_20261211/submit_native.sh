#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bank=$1
case "$bank" in byol|simclr) ;; *) exit 2;; esac
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>native-submit.lock
flock -x 9
python3 - "$bank" <<'PY'
import pathlib,csv,sys
p=pathlib.Path(sys.argv[1])/"nearest_summary.csv"
with p.open() as f: rows=list(csv.DictReader(f))
assert len(rows)==6 and all(r["trigger_native"]=="True" for r in rows)
PY
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
if ! test -s "$bank/prep.id"; then sbatch "${opts[@]}" -c 2 --mem=12G -t 01:00:00 -J deg-prep -o "$bank/prep-%j.log" --wrap="bash job.sh $bank prepare" > "$bank/prep.id"; fi
if ! test -s "$bank/fit.id"; then sbatch "${opts[@]}" --dependency="afterok:$(cat "$bank/prep.id")" --array=0-5%2 --gres=gg:g0:1,vmem:8g -c 3 --mem=20G -t 04:00:00 -J deg-fit -o "$bank/fit-%A_%a.log" --wrap="bash job.sh $bank fit \"\$SLURM_ARRAY_TASK_ID\"" > "$bank/fit.id"; fi
if ! test -s "$bank/export.id"; then sbatch "${opts[@]}" --dependency="afterok:$(cat "$bank/fit.id")" -c 2 --mem=12G -t 01:00:00 -J deg-exp -o "$bank/export-%j.log" --wrap="bash job.sh $bank export" > "$bank/export.id"; fi
echo "$bank $(paste "$bank/prep.id" "$bank/fit.id" "$bank/export.id")"
