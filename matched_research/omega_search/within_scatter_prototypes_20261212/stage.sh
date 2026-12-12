#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sock=/tmp/daphna-lab-ssh-502/gateway.sock
peer=tomn@phoenix-gw.cs.huji.ac.il
remote=/cs/labs/daphna/tomn/projects/within_scatter_prototypes_20261212
ssh -S "$sock" -o BatchMode=yes -o ConnectTimeout=8 "$peer" "mkdir -p $remote/logs"
rsync -aq -e "ssh -S $sock -o BatchMode=yes -o ConnectTimeout=8" PROTOCOL.md scatter.py bank_io.py study.py job.sh submit.sh "$peer:$remote/"
ssh -S "$sock" -o BatchMode=yes -o ConnectTimeout=8 "$peer" "cd $remote && bash submit.sh prepare && bash submit.sh screen"
