#!/bin/bash
set -euo pipefail
root=/cs/labs/daphna/tomn/projects/cifar100_native_40k_inner_20261203
base=(--parsable --chdir=/tmp --exclude=creek-01 --nice=200 --export="ALL,NATIVE_POOL_ROOT=$root,NATIVE_POOL_ENTRY=inner.py")
prep=$(sbatch "${base[@]}" -J inner-40k-prep -o "$root/prep-%j.log" "$root/job.sh" prepare)
audit=$(sbatch "${base[@]}" --dependency="afterok:$prep" --kill-on-invalid-dep=yes -J inner-40k-keys -o "$root/audit-%j.log" "$root/job.sh" audit_main)
fits=$(sbatch "${base[@]}" --dependency="afterok:$audit" --kill-on-invalid-dep=yes --array=0-19%2 --gres=gg:g0:1,vmem:8g -J inner-40k-fit -o "$root/fit-%A_%a.log" "$root/job.sh" fit)
echo "Inner follow-up preflight=$prep cache audit=$audit fits=$fits"
