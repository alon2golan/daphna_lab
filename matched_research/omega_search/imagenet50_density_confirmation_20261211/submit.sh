#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/imagenet50_density_confirmation_20261211
cd "$w"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
stage=${1:-1}
opts=(--parsable --chdir="$w" -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
if [[ "$stage" == 1 ]]; then
 prep=$(sbatch "${opts[@]}" --mem=6G -c 2 -t 00:30:00 -J im50-dv-verify -o "check-%j.log" --wrap="bash '$w/job.sh' preflight")
 dependency=(--dependency="afterok:$prep")
 count=11
elif [[ "$stage" == 2 ]]; then
 python3 -c 'import json; assert json.load(open("decision_stage1.json"))["passes"]'
 dependency=()
 prep=verified
 count=3
else
 exit 2
fi
fit=$(sbatch "${opts[@]}" "${dependency[@]}" --array="0-${count}%2" --gres=gg:g0:1,vmem:8g --mem=20G -c 3 -t 02:00:00 -J "im50-dv-${stage}" -o "fit-s${stage}-%A_%a.log" --wrap="bash '$w/job.sh' fit '$stage' \"\$SLURM_ARRAY_TASK_ID\"")
out=$(sbatch "${opts[@]}" --dependency="afterok:$fit" --mem=6G -c 2 -t 00:30:00 -J "im50-dv-gate${stage}" -o "gate-s${stage}-%j.log" --wrap="bash '$w/job.sh' export '$stage'")
printf 'stage=%s prepare=%s fit=%s export=%s\n' "$stage" "$prep" "$fit" "$out"
