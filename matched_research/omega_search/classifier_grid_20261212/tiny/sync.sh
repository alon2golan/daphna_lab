#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/classifier_grid_20261212/tiny
rsync -az --prune-empty-dirs -e "ssh -S $socket -o ProxyCommand=false -o BatchMode=yes" \
    --include='/readouts.csv' --include='/audit.json' --include='/*.id' --include='/tinyimagenet/' \
    --include='/tinyimagenet/native/' --include='/tinyimagenet/native/*.csv' --exclude='*' "$remote/" .
