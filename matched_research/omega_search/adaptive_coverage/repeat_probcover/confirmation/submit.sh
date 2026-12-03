#!/bin/bash
set -euo pipefail
root=/cs/labs/daphna/tomn/projects/cifar100_corrected_pc_confirmation_20261203
opts=(--parsable --chdir=/tmp --exclude=creek-01 --nice=250 --kill-on-invalid-dep=yes)
p=$(sbatch "${opts[@]}" -J corr-pc-prep -o "$root/prep-%j.log" "$root/job.sh" prepare)
s=$(sbatch "${opts[@]}" --dependency="afterok:$p" --array=0 -J corr-pc-test -o "$root/order-%A_%a.log" "$root/job.sh" acquire)
a=$(sbatch "${opts[@]}" --dependency="afterok:$s" --array=1-15%4 -J corr-pc-order -o "$root/order-%A_%a.log" "$root/job.sh" acquire)
f=$(sbatch "${opts[@]}" --dependency="afterok:$a" --array=0-15%2 --gres=gg:g0:1,vmem:8g -J corr-pc-fits -o "$root/fit-%A_%a.log" "$root/job.sh" fit)
e=$(sbatch "${opts[@]}" --dependency="afterok:$f" -J corr-pc-export -o "$root/export-%j.log" "$root/job.sh" collect)
echo "prepare=$p first-order=$s acquisition=$a classifier=$f export=$e"
