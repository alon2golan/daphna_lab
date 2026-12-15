#!/bin/bash
set -euo pipefail
bash submit.sh native_fit 0-28%9 mlpS static
DEP=$(cat logs/margin.id) bash submit.sh native_fit 5-29:3%3 mlpI uherding
DEP=$(cat logs/marginC.id) bash submit.sh native_fit 3,4,6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31%6 mlpC uherding
