#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]')
prep=$(sbatch "${opts[@]}" --dependency="afterok:$1" -c 2 --mem=12G -t 01:00:00 -o grid-prep-%j.log --wrap='bash grid_job.sh prepare')
geom=$(sbatch "${opts[@]}" --dependency="afterok:$prep" -c 6 --gres=gg:g0:1,vmem:12g --mem=66G -t 08:00:00 -o grid-geom-%j.log --wrap='bash grid_job.sh geometry')
echo "prepare=$prep geometry=$geom"
for group in cpu margin; do
  indices=()
  for ((i=0; i<225; i++)); do
    arm=$((i%25))
    if [[ $group == cpu ]] && (( arm!=5 && arm!=6 && arm!=7 )); then indices+=("$i"); fi
    if [[ $group == margin ]] && (( arm==5 )); then indices+=("$i"); fi
  done
  arr=$(IFS=,; echo "${indices[*]}")
  gpu=()
  if [[ $group == margin ]]; then gpu=(--gres=gg:g0:1,vmem:8g); fi
  sel=$(sbatch "${opts[@]}" "${gpu[@]}" --dependency="afterok:$geom" --array="$arr%6" -c 3 --mem=30G -t 12:00:00 -o grid-sel-%A_%a.log --wrap='bash grid_job.sh select "$SLURM_ARRAY_TASK_ID"')
  fit=$(sbatch "${opts[@]}" --dependency="aftercorr:$sel" --array="$arr%5" --gres=gg:g0:1,vmem:8g -c 3 --mem=18G -t 12:00:00 -o grid-fit-%A_%a.log --wrap='bash grid_job.sh fit "$SLURM_ARRAY_TASK_ID"')
  echo "$group select=$sel fit=$fit"
done
