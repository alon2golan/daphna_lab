#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
archive=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/archive_native.csv
test -s "$archive"
if [[ ! -e archive_native.csv ]]; then ln -s "$archive" archive_native.csv; fi
attempt=${1:-initial}
[[ "$attempt" == initial || "$attempt" == retry1 ]]
common=(--parsable -p short --chdir=/tmp --nice=120 --kill-on-invalid-dep=yes --gres=gpu:a10:1 -c 3 --mem=24G)
for b in byol simclr imagenet50; do
  mkdir -p "$b"
  if [[ ! -s "$b/graph.id" ]]; then
    sbatch "${common[@]}" -t 00:45:00 -J peer-graph -o "$PWD/$b/graph-%j.log" \
      --wrap="bash '$PWD/job.sh' graph $b" > "$b/graph.id"
  fi
  end=9
  if [[ "$b" == imagenet50 ]]; then end=8; fi
  receipt="$b/run.id"
  dependency="afterok:$(cat "$b/graph.id")"
  if [[ "$attempt" == retry1 ]]; then
    dependency+=",afterany:$(cat "$receipt")"
    receipt="$b/run-retry1.id"
  fi
  if [[ ! -s "$receipt" ]]; then
    sbatch "${common[@]}" --dependency="$dependency" --array="0-$end%3" \
      -t 05:00:00 -J peer-margin -o "$PWD/$b/run-%A_%a.log" \
      --wrap="bash '$PWD/job.sh' run $b \$SLURM_ARRAY_TASK_ID" > "$receipt"
  fi
  echo "$b $(cat "$b/graph.id") $(cat "$receipt")"
done
