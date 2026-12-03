#!/bin/bash
set -euo pipefail
study=/cs/labs/daphna/tomn/projects/cifar100_partition_weights_20261203/posterior
bash "$study/job.sh" prepare
for t in {0..10}; do
  if [[ "$t" == 0 && -n "${INITIAL_CLEAN_JOB:-}" ]]; then
    history=$INITIAL_CLEAN_JOB
  else
    history=$(sbatch --parsable --exclude=creek-01 --chdir=/tmp -J post-acq -o "$study/acq-%A_%a.log" --array="$t" "$study/job.sh" acquire)
  fi
  if [[ "$t" == 10 ]]; then terms='1-19:2'; else terms=$((2*t)); fi
  sbatch --parsable --chdir=/tmp --exclude=creek-01,dumfries-[004-010] --dependency="afterok:$history" --gres=gg:g0:1,vmem:8g -J post-fit -o "$study/fit-%A_%a.log" --array="$terms" "$study/job.sh" fit
done
