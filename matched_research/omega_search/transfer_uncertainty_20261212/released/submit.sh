#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
original=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/archive_native.csv
[[ -s "$original" ]]
[[ -e archive_native.csv ]] || ln -s "$original" archive_native.csv
suffix=${1:-}
[[ "$suffix" =~ ^(\.retry[1-9][0-9]*)?$ ]]
common=(--parsable -p short --chdir=/tmp --kill-on-invalid-dep=yes)
gpu=(--gres=gpu:a10:1 -c 2 --mem=23G)
for bank in imagenet50 byol simclr; do
  mkdir -p "$bank"
  gpu=(--gres=gpu:a10:1 -c 2 --mem=23G)
  if [[ "$bank" == byol ]]; then gpu=(--gres=gpu:a5000:1 -c 2 --mem=24G); fi
  [[ -s "$bank/geometry${suffix}.id" ]] || sbatch "${common[@]}" -c 6 --mem=12G -t 03:00:00 -J trans-neighbors -o "$PWD/$bank/geometry-%j.log" --wrap="bash '$PWD/job.sh' geometry '$bank'" > "$bank/geometry${suffix}.id"
  [[ -s "$bank/certify${suffix}.id" ]] || sbatch "${common[@]}" "${gpu[@]}" --dependency="afterok:$(cat "$bank/geometry${suffix}.id")" -t 01:30:00 -J trans-identity -o "$PWD/$bank/cert-%j.log" --wrap="bash '$PWD/job.sh' certify '$bank'" > "$bank/certify${suffix}.id"
  # Put one trajectory from each comparison and the fixed human arm early in each bank.
  high='0-14'; remaining='15-26'; n=8
  if [[ "$bank" != imagenet50 ]]; then high='0-14,27-29'; n=9; fi
  [[ -s "$bank/screen${suffix}.id" ]] || sbatch "${common[@]}" "${gpu[@]}" --dependency="afterok:$(cat "$bank/certify${suffix}.id")" --array="$high%4" -t 09:00:00 -J trans-screen -o "$PWD/$bank/primary-%A_%a.log" --wrap="bash '$PWD/job.sh' run '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/screen${suffix}.id"
  [[ -s "$bank/secondary${suffix}.id" ]] || sbatch "${common[@]}" "${gpu[@]}" --nice=600 --dependency="afterok:$(cat "$bank/certify${suffix}.id")" --array="$remaining%2" -t 09:00:00 -J trans-asym -o "$PWD/$bank/secondary-%A_%a.log" --wrap="bash '$PWD/job.sh' run '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/secondary${suffix}.id"
  [[ -s "$bank/parent${suffix}.id" ]] || sbatch "${common[@]}" "${gpu[@]}" --nice=300 --dependency="afterok:$(cat "$bank/certify${suffix}.id")" --array="0-$n%2" -t 09:00:00 -J trans-original -o "$PWD/$bank/parent-%A_%a.log" --wrap="bash '$PWD/job.sh' parent '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/parent${suffix}.id"
  echo "$bank geometry=$(cat "$bank/geometry${suffix}.id") cert=$(cat "$bank/certify${suffix}.id") primary=$(cat "$bank/screen${suffix}.id") secondary=$(cat "$bank/secondary${suffix}.id") original=$(cat "$bank/parent${suffix}.id")"
done
