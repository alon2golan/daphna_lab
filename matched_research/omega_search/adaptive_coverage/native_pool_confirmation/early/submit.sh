#!/bin/bash
set -euo pipefail
root=/cs/labs/daphna/tomn/projects/cifar100_native_40k_early_h_20261203
base=(--parsable --chdir=/tmp --exclude=creek-01 --nice=350 --kill-on-invalid-dep=yes --export="ALL,NATIVE_POOL_ROOT=$root,NATIVE_POOL_ENTRY=study.py")
p=$(sbatch "${base[@]}" -J early-h-prep -o "$root/prep-%j.log" "$root/job.sh" prepare)
k=$(sbatch "${base[@]}" --dependency="afterok:$p" -J early-h-keys -o "$root/keys-%j.log" "$root/job.sh" audit)
f=$(sbatch "${base[@]}" --dependency="afterok:$k" --array=0-79%4 --gres=gg:g0:1,vmem:8g -J early-h-fits -o "$root/fit-%A_%a.log" "$root/job.sh" fit)
e=$(sbatch "${base[@]}" --dependency="afterok:$f" -J early-h-export -o "$root/export-%j.log" "$root/job.sh" collect)
echo "preparation=$p exact-fit-audit=$k native=$f export=$e"
