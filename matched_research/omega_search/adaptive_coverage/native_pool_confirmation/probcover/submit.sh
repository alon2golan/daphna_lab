#!/bin/bash
set -euo pipefail
root=/cs/labs/daphna/tomn/projects/cifar100_native_40k_pc_20261203
base=(--parsable --chdir=/tmp --exclude=creek-01 --nice=400 --kill-on-invalid-dep=yes --export="ALL,NATIVE_POOL_ROOT=$root,NATIVE_POOL_ENTRY=study.py")
p=$(sbatch "${base[@]}" -J pc40-prep -o "$root/prep-%j.log" "$root/job.sh" prepare)
a=$(sbatch "${base[@]}" --dependency="afterok:$p" --array=0-1 -J pc40-order -o "$root/order-%A_%a.log" "$root/job.sh" acquire)
k=$(sbatch "${base[@]}" --dependency="afterok:$a" -J pc40-keys -o "$root/audit-%j.log" "$root/job.sh" audit)
# Use one released inner-arm slot only after that 100-head array finishes.
f=$(sbatch "${base[@]}" --dependency="afterok:$k:32757487" --array=0-7%1 --gres=gg:g0:1,vmem:8g -J pc40-fits -o "$root/fit-%A_%a.log" "$root/job.sh" fit)
e=$(sbatch "${base[@]}" --dependency="afterok:$f" -J pc40-export -o "$root/export-%j.log" "$root/job.sh" collect)
echo "prepare=$p orders=$a cache=$k native=$f export=$e"
