#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
socket=/tmp/daphna-lab-ssh-502/gateway.sock
dest=/cs/labs/daphna/tomn/projects/class_mass_transport_20261212
COPYFILE_DISABLE=1 tar -czf - -- mass_projection.py run_mass.py job.sh PROTOCOL.md submit.sh |
ssh -S "$socket" -o BatchMode=yes -o ConnectTimeout=12 tomn@phoenix-gw.cs.huji.ac.il "mkdir -p '$dest' && cd '$dest' && tar --overwrite -xzf - && bash submit.sh"
