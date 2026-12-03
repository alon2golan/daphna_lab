#!/bin/bash
set -euo pipefail
study=/cs/labs/daphna/tomn/projects/cifar100_repeat_probcover_20261203
bash "$study/job.sh" corrected prepare
acq=$(sbatch --parsable --chdir=/tmp --exclude=creek-01 -J correct-picks --array=0-9 -o "$study/symmetric_inversion/picks-%A_%a.log" "$study/job.sh" corrected acquire)
echo "Corrected acquisitions $acq"
sbatch --parsable --chdir=/tmp --exclude=creek-01 --gres=gg:g0:1,vmem:8g --dependency="afterok:$acq" --array=0-9 -J correct-fit -o "$study/symmetric_inversion/fit-%A_%a.log" "$study/job.sh" corrected fit
