#!/usr/bin/env bash
# Copy selected indices only. Keep index arrays out of the repository.
set -euo pipefail
cd "$(dirname "$0")"
out=/private/tmp/selection-pilot-20261212/transfer_weight_20261213
mkdir -p "$out"
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/transfer_weight_20261213/
files="$(mktemp /private/tmp/selection-orders.XXXXXXXX)"
python3 selection_audit.py --paths > "$files"
while read -r path; do mkdir -p "$out/${path%/*}"; done < "$files"
rsync -rt --no-implied-dirs --files-from="$files" -e "ssh -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock -o BatchMode=yes -o ConnectTimeout=12" "$src" "$out/"
wc -l "$files"
