#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
rsync -rt -e 'ssh -S /tmp/daphna-lab-ssh-502/gateway.sock' --include='byol/' --include='simclr/' --include='imagenet50/' --include='*/output/' --include='*/output/*.csv' --exclude='*' tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/prototype_paper_controls_20261211/ .
python3 exports.py
