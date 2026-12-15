#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/cov085_20261215/
rsync -rt -e "ssh -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock -o BatchMode=yes -o ConnectTimeout=10" \
  --include='/early/' --include='/early/*.csv' --include='/trajectories/' --include='/trajectories/*/' \
  --include='/trajectories/*/accuracy.csv' --include='/*.id' --exclude='*' "$remote" .
python3 report.py
