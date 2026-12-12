#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=/tmp/daphna-lab-ssh-502/gateway.sock
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/class_mass_transport_20261212/
rsync -aq --prune-empty-dirs --include='*/' --include='/logs/*.id' --include='/logs/*.indices' --exclude='/logs/***' \
  --include='/*/evaluation/orders/*/*.npz' --exclude='/*/evaluation/***/*/*/*' --exclude='/*/evaluation/scores/***' \
  --exclude='/*/evaluation/trajectories/***' --exclude='/*/evaluation/fit_locks/***' --exclude='/*/evaluation/inputs/***' \
  --include='/*/rounds/*/*/*.json' --include='/*/audit/*.json' --include='/*/native/*.csv' --include='/*/nearest/*.csv' --exclude='*' \
  -e "ssh -S $socket -o BatchMode=yes -o ConnectTimeout=12" "$src" .
