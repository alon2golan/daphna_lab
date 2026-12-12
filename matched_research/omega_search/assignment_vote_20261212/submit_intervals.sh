#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
for bank in simclr byol imagenet50; do
    file=logs/ci-$bank.id
    if [[ ! -s $file ]]; then
        sbatch --parsable -p short -c 3 --mem=12G -t 01:00:00 --dependency="afterok:$(cat "logs/$bank-acquire.id")" --kill-on-invalid-dep=yes \
             -J "votecis-$bank" -o "$PWD/logs/ci-$bank-%j.log" --wrap="bash job.sh intervals $bank" > "$file.tmp"
        mv "$file.tmp" "$file"
    fi
    echo "$bank $(cat "$file")"
done
