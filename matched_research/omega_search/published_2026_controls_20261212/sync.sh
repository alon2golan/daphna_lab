#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/published_2026_controls_20261212/
rsync -rt --prune-empty-dirs -e "ssh -S $socket -o ProxyCommand=false -o BatchMode=yes" \
  --include='/simclr/' --include='/imagenet50/' --include='/*/*.id' \
  --include='/*/matched_prototypes.csv' \
  --include='/*/cpu_check/' --include='/*/cpu_check/*.csv' \
  --include='/*/nearest/' --include='/*/nearest/*.csv' --include='/*/native/' --include='/*/native/*.csv' \
  --include='/*/evaluation/' --include='/*/evaluation/orders/' --include='/*/evaluation/orders/*/' \
  --include='/*/evaluation/orders/*/*.npz' --exclude='*' "$remote" .
