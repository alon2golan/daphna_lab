#!/bin/bash
set -euo pipefail
study=/cs/labs/daphna/tomn/projects/cifar100_repeat_probcover_20261203
check=$(sbatch --parsable --chdir=/tmp --exclude=creek-01 -J repeat-verify -o "$study/verify-%j.log" "$study/job.sh" verify)
acq=$(sbatch --parsable --chdir=/tmp --exclude=creek-01 -J repeat-picks --dependency="afterok:$check" --array=0-10 -o "$study/picks-%A_%a.log" "$study/job.sh" acquire)
echo "Release order $check. Primary and fixed-control acquisitions $acq."
sbatch --parsable --chdir=/tmp --exclude=creek-01 --dependency="afterok:$acq" --array=0-18:2 --gres=gg:g0:1,vmem:8g -J repeat-fit -o "$study/fit-%A_%a.log" "$study/job.sh" fit
# The primary queues first, before the optional fixed-discount control.
sbatch --parsable --chdir=/tmp --exclude=creek-01 --dependency="afterok:$acq" --array=1-19:2 --gres=gg:g0:1,vmem:8g -J fixed-repeat -o "$study/fit-%A_%a.log" "$study/job.sh" fit
