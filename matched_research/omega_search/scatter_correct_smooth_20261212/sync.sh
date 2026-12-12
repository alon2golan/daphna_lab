#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
remote=/cs/labs/daphna/tomn/projects/scatter_correct_smooth_20261212
socket=${PHOENIX_SOCKET:-/tmp/daphna-lab-ssh-502/gateway.sock}
rsync -az -e "ssh -o BatchMode=yes -o ConnectTimeout=10 -S $socket" \
  --include='*/' --exclude='*.pending.npz' --include='*.json' --include='*.npz' --include='*.id' --include='*.log' --exclude='*' \
  "tomn@phoenix-gw.cs.huji.ac.il:$remote/" ./
