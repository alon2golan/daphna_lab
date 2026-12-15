#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
live="${DAPHNA_DASHBOARD_ROOT:-$HOME/.codex/worktrees/cifar100-herding-20261119/daphna_lab}/vast_herding_dashboard_20261120"
test -f "$live/app.py"
grep -Fq 'url_path="neighbour-ablations"' "$live/app.py"
if [[ -f "$live/.classifier_phoenix" ]];then python3 classifier_sync.py;fi
python3 test_itai.py
python3 test_classifier_long.py
python3 test_neighbour_ablations.py
python3 test_paper_classifiers.py
rsync -rt --delay-updates classifier_long.csv classifier_itai.csv classifier_sync.py \
    class_metrics.npz class_metrics.json npc_image50_filter.csv neighbour_extended.npz neighbour_design.json \
    CLASSIFIER_COMPARISON.md PAPER_CLASSIFIERS.md neighbour_ablations.md \
    budget_bands.py classifier_comparison.py paper_classifiers.py neighbour_ablations.py "$live/"
if [[ "${1:-}" != scores ]]; then
    launchctl kickstart -k "gui/$(id -u)/local.daphna.herding-dashboard-18510"
fi
for attempt in {1..40}; do
    if curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:18510/_stcore/health;then exit 0;fi
    sleep 1
done
exit 1
