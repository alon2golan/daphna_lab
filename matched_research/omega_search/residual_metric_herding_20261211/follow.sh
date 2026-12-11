#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>gate.lock
flock -x 9
for bank in byol simclr imagenet50; do
    [[ -s "$bank/gate.id" ]] || sbatch --parsable -p short --kill-on-invalid-dep=yes --dependency="afterok:$(cat "$bank/run.id")" -c 1 --mem=2G -t 00:25:00 --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' -J metric-gate -o "$bank/gate-%j.log" --wrap="bash advance.sh $bank" > "$bank/gate.id"
    echo "$bank,$(cat "$bank/gate.id")"
done
