#!/usr/bin/env bash
# Collect compact measurements only. Original orders and their hashes live here.
set -euo pipefail
cd "$(dirname "$0")"
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/matched_radius_20261212/
rsync -rt --partial-dir=.part -e "ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock" \
    --include='/*/' --include='/*/native/' --include='/*/*.id' --include='/*/native/*.csv' \
    --include='/*/evaluation_manifest.json' --include='/*/candidate_nn.csv' --exclude='*' "$remote" ./
python3 -B collect.py
