#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
while true; do
    if bash sync.sh; then
        "$py" -Bu report_assignment.py
        if [ -s accuracy.csv ] && [ "$(wc -l < accuracy.csv)" -eq 2929 ]; then
            "$py" -Bu report_assignment.py --verify
            break
        fi
    fi
    sleep 40
done
