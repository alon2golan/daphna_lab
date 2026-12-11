"""Verify and normalize reusable seed-zero native references from the original study exports."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent
KEY=["bank","method","condition","budget","seed","annotation_sha256"]
base=[]
for bank in ("byol","simclr","imagenet50"):
    raw=pd.read_csv(LAB/f"adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv")
    keep={"maxherding":"maxherding","uherding":"uherding","probcover":"probcover","npc":"npc_all_labels","weighted_npc":"weighted_npc_all_labels"}
    part=raw[raw.method.isin(keep)&raw.budget.le(1400)].copy()
    part["method"]=part.method.replace(keep);part["bank"]=bank;base.append(part)
for m,file in [("released_uherding","published_uherding"),("typiclust","partition/published_typiclust")]:
    raw=pd.read_csv(LAB/f"adaptive_coverage/{file}/accuracy.csv").assign(bank="byol",method=m)
    base.append(raw[raw.budget.le(1400)])
raw=pd.read_csv(LAB/"prototype_paper_controls_20261211/accuracy.csv");base.append(raw)
raw=pd.read_csv(LAB/"balanced_coverage_20261211/pilot_accuracy.csv")
base.append(raw[raw.method.eq("pc_calibrated")&raw.budget.le(1400)])
data=pd.concat(base,ignore_index=True)
data=data[data.seed.eq(0)&data.budget.isin(range(100,1401,100))]
rows=[]
for keys,g in data.groupby(KEY):
    assert g.membership_key.nunique()==1 and (g.mlp.max()-g.mlp.min())<1e-5
    vals=g.one_nn.dropna()
    if len(vals):assert vals.max()-vals.min()<.02001
    rows.append(dict(zip(KEY,keys),membership_key=g.membership_key.iat[0],mlp=g.mlp.iat[0],
        one_nn=vals.iat[0] if len(vals) else np.nan))
result=pd.DataFrame(rows)
assert not result.duplicated(KEY[:-1]).any() and not result.mlp.isna().any()
assert result.membership_key.str.fullmatch("[a-f0-9]{64}").all()
result.to_csv(ROOT/"archive_native.csv",index=False,float_format="%.6f")
