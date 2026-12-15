#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
for bank in byol simclr imagenet50;do
    "${PYTHON:-python3}" measure.py "$bank" &
    jobs_list="${jobs_list:-} $!"
done
status=0
for pid in $jobs_list;do wait "$pid" || status=1;done
exit "$status"
