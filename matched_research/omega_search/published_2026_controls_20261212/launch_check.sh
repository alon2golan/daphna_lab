#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for bank in simclr imagenet50; do
  if [[ -s "$bank/cpu_check.id" ]]; then continue; fi
  slots=0,1,4
  [[ "$bank" == imagenet50 ]] || slots=0,1,4,9
  sbatch --parsable -p short -c 2 --mem=8G -t 02:00:00 --chdir=/tmp --array="$slots%2" \
    --dependency="aftercorr:$(cat "$bank/order.retry1.id")" -J "daem-cpu-check" -o "$PWD/$bank/cpu-%A_%a.log" \
    --wrap="case \$SLURM_ARRAY_TASK_ID in 0) c=clean;; 1) c=sym20;; 4) c=sym50;; 9) c=cifar100n;; esac; bash '$PWD/phoenix.sh' cpu-check '$bank' \$c" > "$bank/cpu_check.id"
  echo "$bank $(cat "$bank/cpu_check.id")"
done
