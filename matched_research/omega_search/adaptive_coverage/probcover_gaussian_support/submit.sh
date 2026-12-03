#!/bin/bash
set -euo pipefail
r=/cs/labs/daphna/tomn/projects/cifar100_pc_gaussian_support_20261203
opts=(--parsable --chdir=/tmp --exclude=creek-01 --nice=350 --kill-on-invalid-dep=yes)
p=$(sbatch "${opts[@]}" -J pc-gate -o "$r/prepare-%j.log" "$r/job.sh" prepare)
a=$(sbatch "${opts[@]}" --dependency="afterok:$p" --array=0-1 -J pc-gaussian-orders -o "$r/purchases-%A_%a.log" "$r/job.sh" acquire)
n=$(sbatch "${opts[@]}" --dependency="afterok:$a" -J pc-gaussian-nn -o "$r/nearest-%j.log" "$r/job.sh" nn)
f=$(sbatch "${opts[@]}" --dependency="afterok:$n" --array=0-19%2 --gres=gg:g0:1,vmem:8g -J pc-gaussian-fits -o "$r/fit-%A_%a.log" "$r/job.sh" fit)
e=$(sbatch "${opts[@]}" --dependency="afterok:$f" -J pc-gaussian-export -o "$r/export-%j.log" "$r/job.sh" collect)
echo "pc-replay-and-kernel=$p purchases=$a nearest=$n native=$f export=$e"
