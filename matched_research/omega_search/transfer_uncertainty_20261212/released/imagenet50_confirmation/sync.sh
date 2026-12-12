#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/transfer_uncertainty_20261212/released/imagenet50_confirmation
rsync -az --prune-empty-dirs -e "ssh -S $socket -o ProxyCommand=false -o BatchMode=yes" \
    --include='/array.id' --include='/imagenet50/' --include='/imagenet50/native/' \
    --include='/imagenet50/native/*.csv' --exclude='*' "$remote/" .
"${PYTHON:-python3}" report.py
