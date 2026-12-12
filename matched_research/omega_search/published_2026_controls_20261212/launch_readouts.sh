#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for bank in simclr imagenet50; do
  if [[ ! -s "$bank/prototypes.id" ]]; then
    sbatch --parsable -p short -c 4 --mem=16G -t 02:00:00 --chdir=/tmp \
      --dependency="afterany:$(cat "$bank/order.retry1.id")" -J "daem-prototypes" -o "$PWD/$bank/prototypes-%j.log" \
      --wrap="bash '$PWD/phoenix.sh' prototypes '$bank'" > "$bank/prototypes.id"
  fi
  echo "$bank $(cat "$bank/prototypes.id")"
done
