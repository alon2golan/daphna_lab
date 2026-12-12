#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rsync -az -e 'ssh -S /tmp/daphna-lab-ssh-502/gateway.sock -o BatchMode=yes -o ConnectTimeout=10' \
  --include='*/' --exclude='*.pending*' --include='histories.csv' --include='manifest.json' \
  --include='geometry.json' --include='readouts.csv' --include='*/retained/*.npz' \
  --include='*/predictions/*.npz' --include='*/native/*.csv' --include='*/mlp_predictions/*.npz' \
  --include='/logs/*.id' --include='/logs/*.log' --exclude='*' \
  tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/classifier_grid_20261212/npc/ ./
