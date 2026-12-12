#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sock=${LAB_GATEWAY_SOCKET:-/tmp/daphna-lab-ssh-$(id -u)/gateway.sock}
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/graph_variance_weight_20261211/released_controls
[[ -S $sock ]] || { echo "Shared gateway session unavailable" >&2; exit 2; }
ssh -S "$sock" -O check "$host"
mkdir -p exports
rsync -a -e "ssh -S $sock -o BatchMode=yes" --include='*/' --include='*.json' --include='*.csv' --exclude='*' "$host:$dest/exports/" exports/
if ssh -S "$sock" -o BatchMode=yes "$host" "test -d '$dest/full_exports'"; then
    mkdir -p full_exports head_proofs/original head_proofs/complete
    # Each complete receipt is written after its native output has been finalized.
    filters=(--include='/simclr/' --include='/imagenet50/' --include='/*/output/' --include='/*/output/asym*_released_uherding.csv' --exclude='*')
    rsync -a -e "ssh -S $sock -o BatchMode=yes" --include='*/' --include='*.json' --include='*.csv' --exclude='*' "$host:$dest/full_exports/" full_exports/
    rsync -a -e "ssh -S $sock -o BatchMode=yes" "${filters[@]}" "$host:$dest/" head_proofs/original/
    rsync -a -e "ssh -S $sock -o BatchMode=yes" "${filters[@]}" "$host:$dest/full_native/" head_proofs/complete/
fi
"${RESEARCH_PYTHON:-python3}" collect.py "$@"
