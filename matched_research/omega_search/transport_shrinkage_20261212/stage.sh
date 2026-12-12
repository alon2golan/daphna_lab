#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=/tmp/daphna-lab-ssh-502/gateway.sock
dest=/cs/labs/daphna/tomn/projects/transport_shrinkage_20261212
tar -czf - -- study.py check_reference.py transport.py reference_cpu.json PROTOCOL.md submit.sh |
ssh -S "$socket" -o BatchMode=yes -o ConnectTimeout=12 tomn@phoenix-gw.cs.huji.ac.il "mkdir -p '$dest' && cd '$dest' && tar --overwrite -xzf - && bash submit.sh"
