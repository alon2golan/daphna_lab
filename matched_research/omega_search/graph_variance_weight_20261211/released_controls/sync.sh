#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sock=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/released_controls
[[ -S $sock ]] || { echo "Shared gateway session unavailable" >&2; exit 2; }
ssh -S "$sock" -O check "$host"
mkdir -p exports
rsync -a -e "ssh -S $sock -o BatchMode=yes" --include='*/' --include='*.json' --include='*.csv' --exclude='*' "$host:$dest/exports/" exports/
"${RESEARCH_PYTHON:-python3}" collect.py "$@"
