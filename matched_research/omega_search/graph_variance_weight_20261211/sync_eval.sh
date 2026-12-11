#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-502/gateway.sock}
rsync -rt --prune-empty-dirs --include='byol/' --include='simclr/' --include='imagenet50/' --include='native/' --include='eval_jobs/' --include='*.id' --include='*/native/*.csv' --include='*_nn.csv' --include='npc_native.csv' --include='evaluation_manifest.json' --exclude='*' -e "ssh -S $socket -o ProxyCommand=false -o BatchMode=yes" tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/ .
