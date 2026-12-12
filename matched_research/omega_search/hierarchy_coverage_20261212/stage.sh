#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
remote=tomn@phoenix-gw.cs.huji.ac.il
socket=/tmp/daphna-lab-ssh-502/gateway.sock
dest=/cs/labs/daphna/tomn/projects/hierarchy_coverage_20261212
ssh_args=(-S "$socket" -o BatchMode=yes -o ConnectTimeout=10)
ssh "${ssh_args[@]}" "$remote" "mkdir -p '$dest'"
rsync -aq -e "ssh -S $socket -o BatchMode=yes -o ConnectTimeout=10" -- *.py *.sh PROTOCOL.md "$remote:$dest/"
ssh "${ssh_args[@]}" "$remote" "cd '$dest' && bash $1"
