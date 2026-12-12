#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/hierarchy_coverage_20261212/
rsync -aqL -e "ssh -S /tmp/daphna-lab-ssh-502/gateway.sock -o BatchMode=yes -o ConnectTimeout=12" \
    --include='/logs/' --include='/logs/*.id' --exclude='/logs/***' \
    --include='/simclr/' --include='/imagenet50/' --include='/*/orders/' --include='/*/orders/*.npz' \
    --include='/*/native/' --include='/*/native/*.csv' --include='/*/tree.id' --include='/*/tree.json' --include='/*/tree.npz' \
    --include='/*/*_audit.json' --include='/*/setup_*.json' --include='/*/candidate_nn_*.csv' --include='/*/clean_intervals_*.csv' --include='/*/clean_parent_replay_*.json' --include='/*/plain_gain_path.csv' --include='/*/evaluation_manifest.json' \
    --exclude='*' "$src" .
