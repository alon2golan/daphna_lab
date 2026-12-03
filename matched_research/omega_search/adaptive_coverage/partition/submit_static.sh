#!/bin/bash
set -euo pipefail
cd /cs/labs/daphna/tomn/projects/cifar100_partition_weights_20261203
bash job.sh static prepare
history=$(sbatch --parsable --exclude=creek-01 -J static-picks -o 'static-%j.log' job.sh static acquire)
fits=$(sbatch --parsable --exclude=creek-01 --dependency="afterok:$history" --gres=gg:g0:1,vmem:8g --array=0-9 -J static-fits -o 'static-fit-%A_%a.log' job.sh static)
echo "Static geometry shared, acquisitions=$history neural=$fits"
