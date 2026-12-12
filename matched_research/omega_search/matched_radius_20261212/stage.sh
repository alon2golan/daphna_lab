#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/matched_radius_20261212
gateway="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
for bank in simclr byol; do
    test -s "$bank/order_audit.json"
    for arm in unit shared_cal delegate_cal; do test -s "$bank/orders/$arm.npz"; done
done
rsync -rt -e "$gateway" --include='/*/' --include='/*/orders/' --include='/*/orders/*.npz' \
    --include='/*/order_audit.json' --include='/run_native.py' --include='/PROTOCOL.md' \
    --include='/job.sh' --include='/submit.sh' --exclude='*' ./ "$host:$dest/"
$gateway "$host" "cd '$dest' && bash submit.sh"
