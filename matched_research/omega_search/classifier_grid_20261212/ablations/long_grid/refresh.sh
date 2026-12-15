#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
remote=tomn@phoenix-gw.cs.huji.ac.il:/cs/labs/daphna/tomn/projects/neighbour_10000_20261215
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
rsync -rt -e "$transport" --include="/scores_mix/***" --include="/scores_global/***" --include="/results/***" --include="/orders/***" \
  --include="/panels/***" --include="/mlp/***" --include="/logs/" --include="/logs/*.id" \
  --include="/private/" --include="/private/*/" --include="/private/*/*/" \
  --include="replay.json" --include="empty.json" --include="done.json" --exclude="*" "$remote/" ./
python3 lock_followup.py
python3 assemble.py
python3 report.py
python3 regimes.py
python3 sensitivity.py
python3 budget_report.py
python3 test_counts.py
python3 test_regimes.py
"${LAB_PYTHON:-/private/tmp/gv-local-simclr-20261211/venv/bin/python}" verify_input.py
if [[ "${1:-}" == publish ]];then
    bash ../../../../../vast_herding_dashboard_20261120/publish_classifier_long.sh scores
fi
