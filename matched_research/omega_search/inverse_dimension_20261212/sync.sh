#!/usr/bin/env bash
# Collect the study's compact per-budget measurements, receipts and order hashes.
set -euo pipefail
cd "$(dirname "$0")"
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/inverse_dimension_20261212/
rsync -at --partial-dir=.part -e "ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock" \
    --include='/*/' --include='/*/orders/' --include='/*/native/' \
    --include='/*/*.id' --include='/*/orders/ild_*.npz' --include='/*/native/*.csv' \
    --include='/*/order_audit.json' --include='/*/evaluation_manifest.json' \
    --include='/*/candidate_nn.csv' --include='/class_coverage.csv' --include='/paired_test_intervals.csv' \
    --exclude='*' "$remote" ./
python3 -B study.py report
