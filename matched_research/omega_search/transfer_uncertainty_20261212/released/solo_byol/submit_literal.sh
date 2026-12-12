#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for device in cpu cuda; do
 if [[ "$device" == cuda ]]; then args=(--gres=gpu:a10:1 -c 2 --mem=23G); else args=(-c 8 --mem=38G); fi
 if [[ ! -s "$device.id" ]]; then sbatch --parsable -p short -J true-solo-U --chdir=/tmp "${args[@]}" -t 03:00:00 -o "$PWD/$device-%j.log" --wrap="bash '$PWD/job.sh' '$device'" >"$device.id"; fi
 echo "$device $(cat "$device.id")"
done
