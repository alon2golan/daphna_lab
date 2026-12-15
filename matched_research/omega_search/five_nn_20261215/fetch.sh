#!/bin/bash
set -euo pipefail
umask 077
cache=/private/tmp/selection-pilot-20261212/tomn/projects
test -d "$cache"
host=tomn@phoenix-gw.cs.huji.ac.il
paths=(
  cifar100_residual_support_20261203/geometry_uncovered_support.npz
  cifar100_covsplit_20261208/byol/orders/clean_radius_count.npz
  cifar100_covsplit_20261208/simclr/orders/geometry/uncovered_support.npz
  cifar100_covsplit_20261208/simclr/orders/clean/radius_count.npz
  cov085_20261215/orders/clean/{maxherding,probcover,uncovered_support,radius_count}.npz
)
printf '%s\n' "${paths[@]}" | rsync -rt --no-implied-dirs --files-from=- -e "ssh -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock -o BatchMode=yes -o ConnectTimeout=12" "$host:/cs/labs/daphna/tomn/projects/" "$cache/"
