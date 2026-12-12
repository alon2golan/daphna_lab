#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/classifier_grid_20261212/extra
rsync -az --prune-empty-dirs -e "ssh -S $socket -o ProxyCommand=false -o BatchMode=yes" \
    --include='/barlow/' --include='/moco/' --include='/*/*.csv' --include='/*/*.json' --include='/*/*.id' \
    --include='/*/pc_calibrated.npz' --include='/*/native/' --include='/*/native/*.csv' \
    --exclude='*' "$remote/" .
