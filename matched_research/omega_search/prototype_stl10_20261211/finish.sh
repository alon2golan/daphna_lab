#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
stage=${1:-screen}
deps=()
for m in heads maxherding probcover pc_calibrated typiclust uherding released_uherding; do deps+=("$(cat "$m-$stage.id")");done
list=$(IFS=:; echo "${deps[*]}")
cmd='python3 report.py all'
if [[ $stage == screen ]]; then
    cmd="python3 report.py screen && if python3 -c 'import json,sys;sys.exit(not bool(json.load(open(\"gate.json\"))[\"promote\"]))'; then bash submit_score.sh expand && bash finish.sh expand; fi"
fi
exec 9>finish.lock
flock -x 9
[[ -s gate-$stage.id ]] || sbatch -p short --parsable --kill-on-invalid-dep=yes -J stl-gate -c 1 --mem=3G -t 01:00:00 --dependency="afterok:$list" --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' -o "$stage-gate-%j.log" --wrap="$cmd" > "gate-$stage.id"
cat "gate-$stage.id"
