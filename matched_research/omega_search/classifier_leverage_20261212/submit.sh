#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
base=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/archive_native.csv
test -s "$base"
if [[ ! -e archive_native.csv ]]; then ln -s "$base" archive_native.csv; fi
common=(--parsable -p short --chdir=/tmp --nice=150 --kill-on-invalid-dep=yes --gres=gpu:a10:1 -c 4 --mem=40G)
for bank in imagenet50 simclr; do
  mkdir -p "$bank"
  before=()
  count=35
  if [[ "$bank" == simclr ]]; then
    before=(--dependency="afterok:$(cat imagenet50/certify.id)")
    count=39
  fi
  if [[ ! -s "$bank/certify.id" ]]; then
    sbatch "${common[@]}" "${before[@]}" -t 01:30:00 -J leverage-check -o "$PWD/$bank/check-%j.log" \
      --wrap="bash '$PWD/job.sh' certify '$bank'" > "$bank/certify.id"
  fi
  if [[ ! -s "$bank/acquire.id" ]]; then
    sbatch "${common[@]}" --array="0-$count%4" --dependency="afterok:$(cat "$bank/certify.id")" \
      -t 08:00:00 -J leverage-order -o "$PWD/$bank/order-%A_%a.log" \
      --wrap="bash '$PWD/job.sh' acquire '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/acquire.id"
  fi
  if [[ ! -s "$bank/native.id" ]]; then
    sbatch "${common[@]}" --array="0-$count%4" --dependency="aftercorr:$(cat "$bank/acquire.id")" \
      -t 06:00:00 -J leverage-fit -o "$PWD/$bank/fit-%A_%a.log" \
      --wrap="bash '$PWD/job.sh' full '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/native.id"
  fi
  echo "$bank $(cat "$bank/certify.id") $(cat "$bank/acquire.id") $(cat "$bank/native.id")"
done
