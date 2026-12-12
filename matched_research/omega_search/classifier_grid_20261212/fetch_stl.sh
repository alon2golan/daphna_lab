#!/usr/bin/env bash
set -euo pipefail
umask 077
cache=/private/tmp/selection-pilot-20261212/stl10
mkdir -p "$cache"
rsync -rt -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock" \
 --include='/authors_maxherding.npy' --include='/inputs/' --include='/inputs/*.npy' \
 --include='/orders/' --include='/orders/*.npz' --include='/readouts/' --include='/readouts/*.csv' \
 --include='/authors_readouts/' --include='/authors_readouts/*.csv' --exclude='*' \
 tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/prototype_stl10_20261211/ "$cache/"
