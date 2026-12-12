#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=tomn@phoenix-gw.cs.huji.ac.il
src=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211
gateway="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
rsync -rt -e "$gateway" --include='/*/' --include='/*/orders/' --include='/*/orders/spectral_direct.npz' --exclude='*' "$host:$src/" .
