#!/usr/bin/env bash
# Manual read-only pull for archiving. The Streamlit pages use the smaller JSON export.
set -euo pipefail
cd "$(dirname "$0")"
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/cov_weight_20261215/
socket="/tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
test -S "$socket"
rsync -r -e "ssh -S $socket -o BatchMode=yes -o ConnectTimeout=12" \
  --include='/*/' --include='/*/native/' --include='/*/nearest/' \
  --include='/*/native/*.csv' --include='/*/nearest/*.csv' --exclude='*' "$remote" .
python3 collect.py
python3 compare.py
