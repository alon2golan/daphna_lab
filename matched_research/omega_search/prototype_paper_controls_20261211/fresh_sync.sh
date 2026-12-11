#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p fresh
rsync -rt -e 'ssh -S /tmp/daphna-lab-ssh-502/gateway.sock' --include='20261212*/' --include='*/byol/' --include='*/simclr/' --include='*/imagenet50/' --include='*/*/output/' --include='*/*/output/*.csv' --exclude='*' tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/prototype_paper_controls_20261211/fresh/ fresh/
python3 fresh_export.py
