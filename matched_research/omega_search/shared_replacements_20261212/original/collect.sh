#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
remote=/cs/labs/daphna/tomn/projects/shared_replacements_20261212/original
ssh_cmd="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
rsync -rt --include='/*/' --include='/*/orders/' --include='/*/native/' --include='/*/*.id' \
  --include='/*/order_audit.json' --include='/*/first_choice.csv' --include='/*/evaluation_manifest.json' --include='/*/candidate_nn.csv' --include='/*/clean_vectors.csv' --include='/*/clean_intervals.csv' \
  --include='/*/orders/*.npz' --include='/*/native/*.csv' --exclude='*' -e "$ssh_cmd" \
  "tomn@phoenix-gw.cs.huji.ac.il:$remote/" ./
python3 report.py
