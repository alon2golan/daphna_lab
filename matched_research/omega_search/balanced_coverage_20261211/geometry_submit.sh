#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
exec 9>geometry_submit.lock
flock -x 9
for bank in byol simclr imagenet50; do
  mkdir -p "$bank"
  if [[ ! -s $bank/geometry.jobid ]]; then
    sbatch --parsable -p short -J "radius-$bank" --exclude='ampere-01,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' --gres=gg:g0:1,vmem:8g -c 6 --mem=22G -t 08:00:00 -o "$bank/geometry-%j.log" --wrap="bash geometry_job.sh $bank" > "$bank/geometry.jobid"
  fi
  echo "$bank $(cat "$bank/geometry.jobid")"
done
