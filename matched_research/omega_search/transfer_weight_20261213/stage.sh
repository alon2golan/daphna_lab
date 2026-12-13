#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/transfer_weight_20261213
gateway="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
group="${1:-extend}"
[[ "$group" =~ ^[a-z0-9_]+$ && -s "$group.txt" ]]
slots="${2:-3}"; [[ "$slots" =~ ^[1-4]$ ]]
if [[ "$group" == radiusmlp ]];then
    $gateway "$host" "mkdir -p '$dest/radii/scan'"
    rsync -rt -e "$gateway" --include='*/' --include='accuracy.csv' --include='order_audit.json' --include='pc_r*.npz' --exclude='*' ../radius_screen_20261212/ "$host:$dest/radii/scan/"
fi
if [[ "$group" == otherball ]];then
    graph=/private/tmp/selection-pilot-20261212/radius_screen_20261212/imagenet50/pc_r090/graph.npz
    shasum -a 256 "$graph"|grep -q '^48fccac9302d8c903a0ce095d5d00a58b999d8d72d4eb346ad1d80f5d41145bf '
    rsync -rtz -e "$gateway" "$graph" "$host:$dest/radii/scan/imagenet50/pc_r090.npz"
fi
if [[ "$group" == nearball ]];then
    cache=/private/tmp/selection-pilot-20261212/radius_screen_20261212
    folder="$(mktemp -d /private/tmp/transfer-nearball-dec13.XXXXXXXX)"
    "${PYTHON:-python3}" nearball.py prepare "$cache" "$folder"
    shasum -a 256 "$folder/byol/pc_r070.npz" | grep -q '^8dbe4baf1bd717c570edf8d490848559d768cb2d1a8a000dd6deea961257afd6 '
    rsync -rtz -e "$gateway" "$folder/" "$host:$dest/radii/scan/"
fi
rsync -rt -e "$gateway" ../prototype_regret_20261212/{run_regret,regret}.py ./*.py other_controls.csv ./*.txt ./*.md job.sh submit.sh "$host:$dest/"
if [[ -n "${STUDY_CUTOFF:-}" ]];then
    [[ "$STUDY_CUTOFF" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]]
fi
$gateway "$host" "cd '$dest' && STUDY_CUTOFF='${STUDY_CUTOFF:-}' bash submit.sh '$group' '$slots'"
