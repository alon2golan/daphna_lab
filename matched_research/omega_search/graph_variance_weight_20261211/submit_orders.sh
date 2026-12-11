#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>orders.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s $bank/order.id ]]; then
        sbatch --parsable -p short -c 4 --mem=42G -t 03:00:00 -J graph-weight-order -o "$bank/order-%j.log" --wrap="bash order_job.sh $bank" >"$bank/order.id"
    fi
    cat "$bank/order.id"
done
