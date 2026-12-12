#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=/cs/labs/daphna/tomn/projects/augmentation_stability_20261212
socket=${PHOENIX_SOCKET:-/tmp/daphna-lab-ssh-502/gateway.sock}
for bank in cifar stl; do
    rsync -a -e "ssh -S $socket -o BatchMode=yes" --include='/native/' --include='/native/*.csv' --include='/jobs/' --include='/jobs/*.id' --include='/orders/' --include='/orders/*.npz' --exclude='*' \
        "tomn@phoenix-gw.cs.huji.ac.il:$work/$bank/" "$bank/"
done
