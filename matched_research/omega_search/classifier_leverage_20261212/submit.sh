#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
receipt_suffix=${1:-}
[[ "$receipt_suffix" =~ ^(\.retry[0-9]+)?$ ]]
base=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/archive_native.csv
test -s "$base"
if [[ ! -e archive_native.csv ]]; then ln -s "$base" archive_native.csv; fi
common=(--parsable -p short --chdir=/tmp --kill-on-invalid-dep=yes --gres=gpu:a10:1 -c 4 --mem=16G)
for bank in imagenet50 simclr; do
  mkdir -p "$bank"
  before=()
  priority=0
  count=35
  if [[ "$bank" == simclr ]]; then
    before=(--dependency="afterok:$(cat imagenet50/certify${receipt_suffix}.id)")
    priority=150
    count=39
  fi
  if [[ ! -s "$bank/certify${receipt_suffix}.id" ]]; then
    sbatch "${common[@]}" --nice="$priority" "${before[@]}" -t 01:30:00 -J leverage-check -o "$PWD/$bank/check-%j.log" \
      --wrap="bash '$PWD/job.sh' certify '$bank'" > "$bank/certify${receipt_suffix}.id"
  fi
  if [[ ! -s "$bank/acquire${receipt_suffix}.id" ]]; then
    sbatch "${common[@]}" --nice="$priority" --array="0-$count%4" --dependency="afterok:$(cat "$bank/certify${receipt_suffix}.id")" \
      -t 08:00:00 -J leverage-order -o "$PWD/$bank/order-%A_%a.log" \
      --wrap="bash '$PWD/job.sh' acquire '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/acquire${receipt_suffix}.id"
  fi
  if [[ ! -s "$bank/native${receipt_suffix}.id" ]]; then
    sbatch "${common[@]}" --nice="$priority" --array="0-$count%4" --dependency="aftercorr:$(cat "$bank/acquire${receipt_suffix}.id")" \
      -t 06:00:00 -J leverage-fit -o "$PWD/$bank/fit-%A_%a.log" \
      --wrap="bash '$PWD/job.sh' full '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/native${receipt_suffix}.id"
  fi
  echo "$bank $(cat "$bank/certify${receipt_suffix}.id") $(cat "$bank/acquire${receipt_suffix}.id") $(cat "$bank/native${receipt_suffix}.id")"
done
