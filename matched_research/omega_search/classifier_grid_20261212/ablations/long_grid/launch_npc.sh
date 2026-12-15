#!/bin/bash
# The three clean restarts run first, so any environment break is detected early.
set -euo pipefail
bash submit.sh npc_resume 0-2 resume
bash submit.sh npc_resume 3-28%11 npc
for item in 'resume 0-2' 'npc 3-28'; do
    read -r mode indices <<< "$item"
    DEP=$(cat logs/"$mode".id) bash submit.sh benchmark "$indices%5" "panel$mode" npc
    DEP=$(cat logs/"$mode".id) bash submit.sh native_fit "$indices%5" "mlp$mode" npc
done
