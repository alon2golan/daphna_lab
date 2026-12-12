#!/usr/bin/env bash
# Collect compact measurements only. Original orders and their hashes live here.
set -euo pipefail
cd "$(dirname "$0")"
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/radius_winners_20261212/
rsync -rt --partial-dir=.part -e "ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock" \
    --include='/*/' --include='/*/native/' --include='/*/*.id' --include='/*/native/*.csv' \
    --include='/*/evaluation_manifest.json' --include='/*/candidate_nn.csv' --exclude='*' "$remote" ./
source_archive=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/selection_pilot_20261212/simclr/native/
mkdir -p simclr/reused_native
rsync -rt --partial-dir=.part -e "ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock" \
    --include='*_delegate_pc.csv' --exclude='*' "$source_archive" simclr/reused_native/
VECLIB_MAXIMUM_THREADS=2 /private/tmp/gv-local-simclr-20261211/venv/bin/python -B collect.py
