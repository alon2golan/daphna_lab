#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/transfer_weight_20261213/
rsync -rt --exclude='/*/evaluation' --exclude='/tuned/*/evaluation' --exclude='/other/*/evaluation' --exclude='/replicas/*/*/*/scratch' --exclude='/geometry/*/*/*/scratch' --exclude='/radii/scan' --exclude='/radii/*/evaluation' --exclude='/sameball/*/evaluation' --exclude='/otherball/*/*/evaluation' --exclude='/ballrep/*/*/*/scratch' --exclude='/logs' --include='/*.id' --include='*/' \
    --include='/releasecheck/*/*/*/*/current.csv' --exclude='/releasecheck/*/*/eval' --exclude='/releasecheck/*/*/acquire' \
    --exclude='/votes/*/evaluation' --include='/votes/*/native/*.csv' --include='/votes/*/nearest/*.csv' --include='/votes/*/certificates/*.json' --include='/votes/*/rounds/*/*/*.json' \
    --include='/other/*/evaluation_manifest.json' --include='/other/*/native/*.csv' --include='/other/*/nearest/*.csv' --include='/other/*/rounds/*/*/*.json' --include='/radii/*/native/*.csv' --include='/sameball/*/native/*.csv' --include='/sameball/*/nearest/*.csv' --include='/otherball/*/*/native/*.csv' --include='/otherball/*/*/nearest/*.csv' --include='/otherball/*/*/rounds/*/*/*.json' --include='/tuned/*/native/*.csv' --include='/tuned/*/nearest/*.csv' --include='/*/certificates/*.json' --include='/ballrep/*/*/*/current.csv' --include='/geometry/*/*/*/current.csv' --include='/replicas/*/*/*/current.csv' --include='/rechecks/*/*/*/current.csv' --include='/*/rounds/*/*/*.json' --include='/*/native/*.csv' --include='/*/nearest/*.csv' --exclude='*' \
    -e "ssh -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock -o BatchMode=yes -o ConnectTimeout=12" "$src" .
