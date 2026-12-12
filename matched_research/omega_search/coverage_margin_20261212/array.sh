#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
read -r bank noise arm < <(sed -n "$(($1+1))p" tasks.txt)
exec bash job.sh "$bank" "$noise" "$arm"
