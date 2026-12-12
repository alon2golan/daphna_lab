#!/bin/bash
# Run once from this worktree after syncing the per-study inputs.
set -euo pipefail
cd "$(dirname "$0")"
python3 combine.py
python3 overview.py
cd ../../..
bash vast_herding_dashboard_20261120/refresh_adaptive_dashboard.sh
