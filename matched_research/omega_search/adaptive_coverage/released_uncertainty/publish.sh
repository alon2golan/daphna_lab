#!/bin/bash
# Collect the three audited exports from this already-submitted study.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
host=tomn@phoenix-gw.cs.huji.ac.il
remote=/cs/labs/daphna/tomn/projects/cifar100_covherding_uncertainty_20261204
transport="ssh -o BatchMode=yes -o ConnectTimeout=8"
socket="/tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
if [[ -S "$socket" ]]; then transport+=" -S $socket"; fi
if [[ ${1:-} == --wait ]]; then
    # Only the final export job writes these files, each by atomic rename.
    for ((attempt=0; attempt<576; attempt++)); do
        if $transport "$host" "test -s '$remote/released_outer/accuracy.csv'"; then break; fi
        sleep 300
    done
fi
for method in released_additive released_inner released_outer; do
    mkdir -p "$here/$method"
    rsync -a -e "$transport" "$host:$remote/$method/accuracy.csv" "$here/$method/"
    count=$(wc -l < "$here/$method/accuracy.csv")
    if [[ "$count" -ne 201 ]]; then echo "Incomplete export for $method" >&2; exit 1; fi
done
cd "$repo"
bash vast_herding_dashboard_20261120/refresh_adaptive_dashboard.sh
