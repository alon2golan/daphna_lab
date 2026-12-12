#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/coverage_margin_20261212/
rsync -rt --exclude='/*/evaluation' --exclude='/logs' --include='*/' --include='/*/certificates/*.json' --include='/*/certified.json' --include='/*.id' --include='/*/*.id' --include='/*/test_intervals.csv' --include='/*/image_pairs.csv' \
  --include='/*/rounds/*/*/*.json' --include='/*/native/*.csv' --include='/*/nearest/*.csv' --exclude='*' \
  -e "ssh -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock -o BatchMode=yes -o ConnectTimeout=12" "$src" .
if [[ -f report.py ]]; then python3 report.py; fi
