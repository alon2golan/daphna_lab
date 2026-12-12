#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${PHOENIX_SOCKET:-/tmp/daphna-lab-ssh-502/gateway.sock}
remote=/cs/labs/daphna/tomn/projects/poisson_source_mass_20261212
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    rsync -a -e "ssh -S $socket -o BatchMode=yes" --include='/maxherding/' --include='/maxherding/accuracy.csv' \
        --include='/maxherding/author_replay.json' --include='/maxherding/mixing.json' --include='/maxherding/mass_audit.csv' \
        --include='/graph.json' --include='/component_preflight.json' --include='/*.id' --exclude='*' "tomn@phoenix-gw.cs.huji.ac.il:$remote/$bank/" "$bank/"
done
mkdir -p class_balance
rsync -a -e "ssh -S $socket -o BatchMode=yes" --include='/*/' --include='/*/maxherding/' --include='/*/maxherding/accuracy.csv' --include='/*.id' --exclude='*' \
    "tomn@phoenix-gw.cs.huji.ac.il:$remote/class_balance/" class_balance/
