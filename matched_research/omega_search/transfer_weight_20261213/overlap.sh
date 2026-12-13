#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ssh -S "/tmp/daphna-lab-ssh-$(id -u)/gateway.sock" -o BatchMode=yes -o ConnectTimeout=12 \
    tomn@phoenix-gw.cs.huji.ac.il /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python - < overlap.py > selection_overlap.pending
python3 - <<'PY'
import pandas as pd
from pathlib import Path
p=Path("selection_overlap.pending")
x=pd.read_csv(p)
key=["bank","condition","budget","seed","annotation_sha256","method","membership_key"]
assert x.groupby(["bank","method"]).size().eq(14).all() and len(x)>=84
assert x.different_images.gt(0).eq(x.budget.gt(100)).all()
assert not x.duplicated(key).any()
a=pd.read_csv("accuracy.csv")
b=pd.read_csv("encoder_pairs.csv")
d=pd.concat([a[key],b[key]],ignore_index=True)
checked=x.merge(d,on=key,how="inner",validate="one_to_one")
assert set(x.bank.unique())>=set(["byol","simclr","imagenet50"])
assert len(checked)>=84
if Path("selection_overlap.csv").is_file():
    old=pd.read_csv("selection_overlap.csv")
    assert len(old.merge(x,validate="one_to_one"))==len(old)
p.replace("selection_overlap.csv")
print(x[x.budget.eq(1400)][["bank","parent","different_images","classes","parent_classes"]].to_string(index=False))
PY
