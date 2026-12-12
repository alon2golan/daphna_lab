#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=/tmp/daphna-lab-ssh-502/gateway.sock
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/assignment_vote_20261212/
rsync -aq --prune-empty-dirs --include='*/' --include='/logs/*.id' --include='/logs/*.indices' --exclude='/logs/***' \
  --include='/*/evaluation/orders/*/*.npz' --exclude='/*/evaluation/scores/***' --exclude='/*/evaluation/trajectories/***' \
  --exclude='/*/evaluation/fit_locks/***' --exclude='/*/evaluation/inputs/***' \
  --include='/*/nearest_intervals.csv' --include='/*/posthoc_partition.json' --include='/*/posthoc_rank.csv' --include='/*/partition.json' --include='/*/partition.npz' --include='/*/replay.json' --include='/*/traces/*.json' \
  --include='/*/native/*.csv' --include='/*/nearest/*.csv' --exclude='*' \
  -e "ssh -S $socket -o BatchMode=yes -o ConnectTimeout=12" "$src" .
