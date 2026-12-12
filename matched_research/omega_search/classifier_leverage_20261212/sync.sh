#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
host=tomn@phoenix-gw.cs.huji.ac.il
remote=/cs/labs/daphna/tomn/projects/classifier_leverage_20261212
rsync -rt --prune-empty-dirs -e "ssh -S $socket -o ProxyCommand=false -o BatchMode=yes" \
  --include='/imagenet50/' --include='/simclr/' --include='/*.id' --include='/*/*.id' \
  --include='/imagenet50/weight_geometry.csv' \
  --include='/*/certified.json' --include='/*/cold.npz' --include='/*/certificates/' --include='/*/certificates/*.json' \
  --include='/*/native/' --include='/*/native/*.csv' --include='/*/nearest/' --include='/*/nearest/*.csv' \
  --include='/*/evaluation/' --include='/*/evaluation/orders/' --include='/*/evaluation/orders/*/' \
  --include='/*/evaluation/orders/*/*.npz' --exclude='*' "$host:$remote/" .
