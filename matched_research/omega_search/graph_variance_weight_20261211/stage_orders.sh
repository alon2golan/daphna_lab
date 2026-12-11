#!/usr/bin/env bash
# Stage only selector sources. The remote submit lock preserves existing jobs and orders.
set -euo pipefail
cd "$(dirname "$0")"
socket="/tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
host=tomn@phoenix-gw.cs.huji.ac.il
remote=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211
if [[ ${1:-} == --wait ]]; then
    # Poll the local socket; make no remote authentication attempts while it is absent.
    deadline=$((SECONDS + 7200))
    until [[ -S "$socket" ]] && ssh -S "$socket" -O check "$host" 2>/dev/null; do
        if (( SECONDS >= deadline )); then echo "No authenticated gateway appeared within two hours." >&2; exit 2; fi
        sleep 5
    done
fi
ssh -S "$socket" -O check "$host"
ssh -S "$socket" -o BatchMode=yes "$host" "mkdir -p '$remote'"
rsync -a -e "ssh -S $socket -o BatchMode=yes" PROTOCOL.md selector.py order.py order_job.sh submit_orders.sh "$host:$remote/"
ssh -S "$socket" -o BatchMode=yes "$host" "cd '$remote' && bash submit_orders.sh"
