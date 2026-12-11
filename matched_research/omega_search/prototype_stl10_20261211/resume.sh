#!/usr/bin/env bash
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
host=tomn@phoenix-gw.cs.huji.ac.il
socket=/tmp/daphna-lab-ssh-$(id -u)/gateway.sock
p=/cs/labs/daphna/tomn/projects/prototype_stl10_20261211
ssh -S "$socket" -o BatchMode=yes "$host" "mkdir -p '$p'"
rsync -a -e "ssh -S $socket -o BatchMode=yes" "$here/"*.py "$here/"*.sh "$here/PROTOCOL.md" "$here/../../../scan/models/resnet_stl.py" "$host:$p/"
ssh -S "$socket" -o BatchMode=yes "$host" "cd '$p' && bash submit_bank.sh && bash submit_select.sh && bash submit_replay.sh && bash submit_score.sh && bash finish.sh screen"
