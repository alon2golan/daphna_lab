#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=/tmp/daphna-lab-ssh-502/gateway.sock
dest=/cs/labs/daphna/tomn/projects/transport_shrinkage_20261212
rsync -a --prune-empty-dirs --include='*/' --include='*.npz' --include='*.npy' --include='*.json' --include='*.id' --exclude='*' \
  -e "ssh -S $socket -o BatchMode=yes -o ConnectTimeout=12" "tomn@phoenix-gw.cs.huji.ac.il:$dest/" .
