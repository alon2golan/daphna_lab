#!/bin/bash
set -euo pipefail
study=/cs/labs/daphna/tomn/projects/cifar100_partition_weights_20261203/published_typiclust
bash "$study/job.sh" prepare
picks=$(sbatch --parsable --chdir=/tmp --exclude=creek-01 -J typi-cold -o "$study/picks-%j.log" "$study/job.sh" acquire)
echo "Cold start and all 2,000 released purchases $picks"
sbatch --parsable --dependency="afterok:$picks" --chdir=/tmp --exclude=creek-01,dumfries-[004-010] --gres=gg:g0:1,vmem:8g --array=0-9 -J typi-fits -o "$study/fit-%A_%a.log" "$study/job.sh" fit
