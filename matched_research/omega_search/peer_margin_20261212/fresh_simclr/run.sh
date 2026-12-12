#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=${PEER_PYTHON:-/private/tmp/gv-local-simclr-20261211/venv/bin/python}
logdir=/private/tmp/peer-margin-fresh-simclr-20261212
mkdir -p "$logdir"
run_group() {
    local group_name=$1
    shift
    "$py" -Bu peer.py "$@" --methods signed_peer rescue_peer > "$logdir/$group_name.log" 2>&1
    "$py" -Bu peer.py "$@" --methods uherding >> "$logdir/$group_name.log" 2>&1
}
run_group a clean sym20 asym20 cifar100n &
a=$!
run_group b sym50 sym30 asym30 &
b=$!
run_group c sym40 asym40 asym50 &
c=$!
"$py" -Bu score_peer.py > "$logdir/score.log" 2>&1 &
e=$!
trap 'kill "$a" "$b" "$c" "$e" 2>/dev/null || true' EXIT
wait "$a"
wait "$b"
wait "$c"
wait "$e"
"$py" -Bu cohorts.py
"$py" -Bu results.py
trap - EXIT
