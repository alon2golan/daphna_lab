#!/bin/bash
# Publish only this page, leaving unrelated experiments and navigation intact.
set -euo pipefail
cd "$(dirname "$0")/.."
dashboard=vast_herding_dashboard_20261120
live="${DAPHNA_DASHBOARD_ROOT:-$HOME/.codex/worktrees/cifar100-herding-20261119/daphna_lab}"
app="$live/$dashboard/app.py"
test -f "$app"
python3 "$dashboard/test_paper_classifiers.py"
rsync -a "$dashboard"/{paper_classifiers.py,paper_classifiers_tab.py,paper_classifiers.csv,PAPER_CLASSIFIERS.md} "$live/$dashboard/"
if ! grep -Fq 'url_path="paper-classifiers"' "$app"; then
    patch --dry-run --fuzz=0 -d "$live" -p1 < "$dashboard/paper_classifiers_navigation.patch"
    patch --fuzz=0 -d "$live" -p1 < "$dashboard/paper_classifiers_navigation.patch"
fi
grep -Fq 'url_path="paper-classifiers"' "$app"
launchctl kickstart -k "gui/$(id -u)/local.daphna.herding-dashboard-18510"
for attempt in {1..45}; do
    if curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:18510/_stcore/health; then
        exit 0
    fi
    sleep 1
done
exit 1
