#!/usr/bin/env bash
# Collect aggregate accuracy tables only, preserving all per-image predictions on the cluster.
set -euo pipefail
cd "$(dirname "$0")"
sock=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-502/gateway.sock}
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/prototype_maxherding_20261211/confirmation/
rsync -rt --prune-empty-dirs --include='readout_controls/' --include='test_intervals/' --include='image_npc_alts/' --include='/image_npc_alts/*.csv' --include='/test_intervals/*.csv' --include='20*/' --include='byol/' --include='simclr/' --include='imagenet50/' --include='native/' --include='native_typiclust/' --include='*/native_typiclust/*.csv' --include='accuracy.csv' --include='readouts.csv' --include='manifest.json' --include='*/native/*.csv' --include='order_keys.csv' --exclude='*' -e "ssh -S $sock -o ProxyCommand=false -o BatchMode=yes" "$remote" .
