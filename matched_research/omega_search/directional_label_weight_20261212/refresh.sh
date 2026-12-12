#!/usr/bin/env bash
# Collect original-bank measurements only. The fresh SimCLR studies are separate.
set -euo pipefail
cd "$(dirname "$0")/.."
socket=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
host=tomn@phoenix-gw.cs.huji.ac.il
remote=/cs/labs/daphna/tomn/projects
python=${PYTHON:-python3}
for d in directional_label_weight_20261212 local_learning_progress_20261212; do
    rsync -az --prune-empty-dirs -e "ssh -S $socket -o ProxyCommand=false -o BatchMode=yes" \
        --include='/byol/' --include='/simclr/' --include='/imagenet50/' \
        --include='/*/counts/' --include='/*/native/' --include='/*/counts/*.csv' \
        --include='/*/native/*.csv' --include='/*/*.id' --exclude='*' "$host:$remote/$d/" "$d/"
done
"$python" directional_label_weight_20261212/report.py
"$python" local_learning_progress_20261212/acquisition_report.py
