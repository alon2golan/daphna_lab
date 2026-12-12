#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/co_coverage_20261212/
rsync -rt --exclude='/*/evaluation' --exclude='/logs' --include='/*.id' --include='*/' --include='/*/*.id' \
  --include='/*/rounds/*/*/*.json' --include='/*/native/*.csv' --include='/*/nearest/*.csv' --exclude='*' \
  -e "ssh -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock -o BatchMode=yes -o ConnectTimeout=12" "$src" .
if [[ -f report.py ]]; then python3 report.py; fi
