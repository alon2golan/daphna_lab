#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket="/tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
test -S "$socket"
mkdir -p scores
rsync -rt --include='*.csv' --exclude='*' -e "ssh -S $socket -o BatchMode=yes -o ConnectTimeout=12" \
  tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/cov_closer_u_20261215/scores/ scores/
python3 collect.py
