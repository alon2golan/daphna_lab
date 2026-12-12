#!/bin/bash
set -euo pipefail
umask 077
cache=/private/tmp/selection-pilot-20261212/tomn/projects
for seed in 2026121201 2026121202; do
    for dir in "prototype_fresh_draws_20261211/$seed" "prototype_maxherding_20261211/confirmation/$seed/imagenet50/inputs"; do
        mkdir -p "$cache/$dir"
        rsync -rt -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock" \
         --include='/sym[2345]0.npy' --exclude='*' \
         "tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/$dir/" "$cache/$dir/"
        test -s "$cache/$dir/sym50.npy"
    done
done
