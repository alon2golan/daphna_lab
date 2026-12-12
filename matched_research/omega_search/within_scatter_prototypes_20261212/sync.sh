#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=/tmp/daphna-lab-ssh-502/gateway.sock
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/within_scatter_prototypes_20261212/
args="ssh -S $socket -o BatchMode=yes -o ConnectTimeout=8"
rsync -aq --prune-empty-dirs --include='*/' --include='/logs/*.id' --exclude='/logs/***' --exclude='/*/cache/***' --include='/*/replication/*/cells/*.json' --include='/*/replication/*/cells/*.npz' --include='/*/cells/*.json' --include='/*/cells/*.npz' --include='/*/geometry.json' --include='/*/test_truth.npy' --exclude='*' -e "$args" "$src" .
