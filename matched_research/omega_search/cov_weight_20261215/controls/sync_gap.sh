#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket="/tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
test -S "$socket"
mkdir -p scores gap_scores
for spec in cov_closer_u_20261215:scores cov_gap_u_20261216:gap_scores; do
    rsync -rt --include='*.csv' --exclude='*' -e "ssh -S $socket -o BatchMode=yes -o ConnectTimeout=12" \
        "tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/${spec%:*}/scores/" "${spec#*:}/"
done
python3 collect_gap.py
