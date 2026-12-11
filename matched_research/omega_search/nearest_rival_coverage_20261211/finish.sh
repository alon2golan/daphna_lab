#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
bank=$1
exec 9>"$bank/finish.lock"
flock -x 9
opt=(--parsable -p short --kill-on-invalid-dep=yes --exclude='ampere-01,gringolet-02,creek-[01-02],dumfries-[004-010],binky-[01-05]')
more=$(python3 - "$bank/decision.csv" <<'PY'
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
assert len(rows)==1 and rows[0]['expand_synthetic_mlp'] in ('True','False')
print(rows[0]['expand_synthetic_mlp'])
PY
)
deps="$(cat "$bank/basic.id"):$(cat "$bank/nn.id")"
if [[ "$more" == True ]]; then
    [[ -s $bank/extra.id ]] || sbatch "${opt[@]}" --dependency="afterok:$(cat "$bank/nn.id")" --array=1-4%2 --gres=gg:g0:1,vmem:8g -c 3 --mem=18G -t 02:30:00 -J rival-extra -o "$bank/extra-%A_%a.log" --wrap="bash job.sh $bank fit \$SLURM_ARRAY_TASK_ID" >"$bank/extra.id"
    deps="$deps:$(cat "$bank/extra.id")"
fi
[[ -s $bank/export.id ]] || sbatch "${opt[@]}" --dependency="afterok:$deps" -c 2 --mem=8G -t 00:35:00 -J rival-export -o "$bank/out-%j.log" --wrap="bash job.sh $bank export" >"$bank/export.id"
echo "$bank expand=$more export=$(cat "$bank/export.id")"
