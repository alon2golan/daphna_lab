#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
log=/private/tmp/al-paper-controls-20261212
"$py" -Bu fresh.py run clean sym20 sym30 asym20 asym30 > "$log/fresh-a.log" 2>&1 & a=$!
"$py" -Bu fresh.py run cifar100n sym50 sym40 asym50 asym40 > "$log/fresh-b.log" 2>&1 & b=$!
trap 'kill "$a" "$b" 2>/dev/null || true' EXIT
wait "$a";wait "$b"
trap - EXIT
