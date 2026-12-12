#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
prior=/cs/labs/daphna/tomn/projects/prototype_maxherding_20261211/tinyimagenet
test -s "$prior/references.csv"
mkdir -p tinyimagenet/native_cache
[[ -e tinyimagenet/references.csv ]] || ln -s "$prior/references.csv" tinyimagenet/references.csv
opts=(--parsable -p short --chdir=/tmp --nice=180 --exclude=wadi-04 --mem=22G -t 03:00:00)
if [[ ! -s readouts.id ]]; then
    sbatch "${opts[@]}" -c 8 -J tiny-heads -o "$PWD/readouts-%j.log" --wrap="bash '$PWD/job.sh'" > readouts.id
fi
if [[ ! -s native.id ]]; then
    sbatch "${opts[@]}" --gres=gpu:a10:1 -c 3 --array=0-19%3 -J tiny-grid -o "$PWD/native-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' \$SLURM_ARRAY_TASK_ID" > native.id
fi
echo "Tiny ImageNet $(cat readouts.id) $(cat native.id)"
