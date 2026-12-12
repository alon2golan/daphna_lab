#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${PHOENIX_SOCKET:-/tmp/daphna-lab-ssh-502/gateway.sock}
remote_dir=/cs/labs/daphna/tomn/projects/crossfitted_peer_gate_20261212
rsync -a -e "ssh -S $socket -o BatchMode=yes" --include='*/' --include='accuracy-*.csv' --include='*.npz' --include='*.id' --exclude='*' \
    "tomn@phoenix-gw.cs.huji.ac.il:$remote_dir/runs/" runs/
