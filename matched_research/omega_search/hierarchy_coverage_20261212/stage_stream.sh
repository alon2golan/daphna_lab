#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=/tmp/daphna-lab-ssh-502/gateway.sock
dest=/cs/labs/daphna/tomn/projects/hierarchy_coverage_20261212
tar -czf - -- acquire.py hierarchy.py tree_job.py score.py job.sh tree_submit.sh submit.sh PROTOCOL.md |
ssh -S "$socket" -o BatchMode=yes -o ConnectTimeout=12 tomn@phoenix-gw.cs.huji.ac.il "mkdir -p '$dest' && cd '$dest' && tar --overwrite -xzf - && bash submit.sh"
