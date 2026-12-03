#!/bin/bash
set -euo pipefail
root=/cs/labs/daphna/tomn/projects/cifar100_native_40k_support_20261203
base=(--parsable --chdir=/tmp --exclude=creek-01 --nice=200)
pre=$(sbatch "${base[@]}" -J fold-prepare -o "$root/prepare-%j.log" "$root/job.sh" prepare)
main=$(sbatch "${base[@]}" --dependency="afterok:$pre" --kill-on-invalid-dep=yes -J fold-audit -o "$root/keys-%j.log" "$root/job.sh" audit_main)
# Only the U-Herding arms need that released fold's final acquisition.
u=$(sbatch "${base[@]}" --dependency="afterok:$pre:32756108" --kill-on-invalid-dep=yes -J fold-u-audit -o "$root/u-keys-%j.log" "$root/job.sh" audit_u)
ids=$(seq 0 99 | awk '$1%5!=4' | paste -sd,)
mf=$(sbatch "${base[@]}" --dependency="afterok:$main" --kill-on-invalid-dep=yes --array="$ids%4" --gres=gg:g0:1,vmem:8g -J fold-native -o "$root/fit-%A_%a.log" "$root/job.sh" fit)
uf=$(sbatch "${base[@]}" --dependency="afterok:$u" --kill-on-invalid-dep=yes --array="4-99:5%2" --gres=gg:g0:1,vmem:8g -J fold-u-head -o "$root/fit-%A_%a.log" "$root/job.sh" fit)
echo "preflight=$pre existing-fit audit=$main native=$mf U-audit=$u U-MLP=$uf"
