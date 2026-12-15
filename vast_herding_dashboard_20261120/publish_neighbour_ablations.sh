#!/bin/bash
# Publish only this page, leaving unrelated experiments and navigation intact.
set -euo pipefail
cd "$(dirname "$0")/.."
dashboard=vast_herding_dashboard_20261120
live="${DAPHNA_DASHBOARD_ROOT:-$HOME/.codex/worktrees/cifar100-herding-20261119/daphna_lab}"
app="$live/$dashboard/app.py"
test -f "$app"
python3 "$dashboard/test_neighbour_ablations.py"
rsync -a "$dashboard"/{neighbour_ablations.py,neighbour_ablations_tab.py,neighbour_ablations.npz,neighbour_ablations.md} "$live/$dashboard/"
if ! grep -Fq 'url_path="neighbour-ablations"' "$app"; then
    patch --dry-run --fuzz=0 -d "$live" -p1 < "$dashboard/neighbour_ablations_navigation.patch"
    patch --fuzz=0 -d "$live" -p1 < "$dashboard/neighbour_ablations_navigation.patch"
fi
grep -Fq 'url_path="neighbour-ablations"' "$app"
launchctl kickstart -k "gui/$(id -u)/local.daphna.herding-dashboard-18510"
for attempt in {1..45}; do
    if curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:18510/_stcore/health; then
        exit 0
    fi
    sleep 1
done
exit 1
