#!/bin/bash
set -euo pipefail
cd /cs/labs/daphna/tomn/projects/cifar100_partition_weights_20261203
cluster=$(sbatch --parsable --exclude=creek-01 -J part-geometry -o cluster-%j.log job.sh cluster)
for arm in partition_population partition_uniform; do
  history=$(sbatch --parsable --exclude=creek-01 --dependency="afterok:$cluster" -J part-picks -o "$arm-%j.log" job.sh "$arm")
  if [[ "$arm" == partition_population ]]; then jobs=0-18:2; else jobs=1-19:2; fi
  fits=$(sbatch --parsable --exclude=creek-01 --dependency="afterok:$history" --gres=gg:g0:1,vmem:8g --array="$jobs" -J part-fits -o 'fit-%A_%a.log' job.sh)
  echo "$arm geometry=$cluster acquisitions=$history neural=$fits"
done
