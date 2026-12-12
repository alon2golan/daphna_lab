#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
rsync -rt -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock" \
  --include='/*.id' --include='/readouts/' --include='/readouts/*_fill_clean.csv' --include='/authors_readouts/' \
  --include='/authors_readouts/*_fill_clean.csv' --exclude='*' \
  tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/grid_extra_stl_20261212/ ./
