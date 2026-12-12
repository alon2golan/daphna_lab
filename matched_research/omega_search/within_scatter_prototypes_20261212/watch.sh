#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
sock=/tmp/daphna-lab-ssh-502/gateway.sock
while true; do
    if [ -e "$sock" ]; then
        if [ ! -s logs/screen-v2-imagenet50.id ]; then bash stage.sh; fi
        bash sync.sh
    fi
    if [ -e report_scatter.py ]; then "$py" -Bu report_scatter.py || exit 1; fi
    if [ -f verification.json ]; then break; fi
    sleep 40
done
