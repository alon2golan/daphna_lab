#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
test -s authors/UMMD.py
base=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/archive_native.csv
if [[ ! -e archive_native.csv ]]; then ln -s "$base" archive_native.csv; fi
common=(--parsable -p short -c 4 --mem=16G --chdir=/tmp --kill-on-invalid-dep=yes)
suffix=${1:-}
[[ "$suffix" =~ ^(\.retry[0-9]+)?$ ]]
for bank in simclr imagenet50; do
  mkdir -p "$bank"
  last=9
  [[ "$bank" == simclr ]] || last=8
  if [[ ! -s "$bank/order${suffix}.id" ]]; then
    sbatch "${common[@]}" --array="0-$last%4" -t 06:00:00 -J "daem-$bank" -o "$PWD/$bank/order-%A_%a.log" \
      --wrap="bash '$PWD/phoenix.sh' acquire '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/order${suffix}.id"
  fi
  if [[ ! -s "$bank/native${suffix}.id" ]]; then
    sbatch "${common[@]}" --gres=gpu:a10:1 --nice=100 --array="0-$last%3" --dependency="aftercorr:$(cat "$bank/order${suffix}.id")" \
      -t 08:00:00 -J "daem-fit-$bank" -o "$PWD/$bank/fit-%A_%a.log" \
      --wrap="bash '$PWD/phoenix.sh' fit '$bank' \$SLURM_ARRAY_TASK_ID" > "$bank/native${suffix}.id"
  fi
  echo "$bank $(cat "$bank/order${suffix}.id") $(cat "$bank/native${suffix}.id")"
done
