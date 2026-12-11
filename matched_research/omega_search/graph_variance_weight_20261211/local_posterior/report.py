"""Audited paired comparisons; require complete reference cells for strict gates."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
KEY=["condition","draw","seed","budget","metric","annotation_sha256","test_count"]
OFFICIAL=["maxherding","uherding","probcover"]
MATCHED=["posterior_cluster","posterior_count","posterior_unit"]

def summarize(bank):
    out=ROOT/bank
    refs=ROOT.parent/bank
    candidates=[out/"native.csv",out/"nearest.csv"]
    controls=([refs/"native.csv",refs/"nearest.csv"] if bank=="local_simclr" else
              [refs/name for name in ("native.csv","accuracy.csv","u_native.csv","u_nearest.csv")])
    parts=[]
    for path in candidates+controls:
        if not path.exists():continue
        q=pd.read_csv(path)
        q=q[q.method.isin(["posterior_local",*MATCHED] if path in candidates else OFFICIAL)]
        parts.append(q)
    d=pd.concat(parts).drop_duplicates(KEY+["method","accuracy"])
    assert not d.duplicated(KEY+["method"]).any()
    wide=d.pivot(index=KEY,columns="method",values="accuracy")
    if "posterior_local" not in wide:return
    paired=[]
    for name,methods in [(x,[x]) for x in OFFICIAL+MATCHED]+[("best_original",OFFICIAL),("best_including_matched",OFFICIAL+MATCHED)]:
        if not set(methods).issubset(wide.columns):continue
        rows=wide[["posterior_local",*methods]].dropna()
        control=rows[methods];frame=rows[["posterior_local"]].copy()
        frame["reference"]=name;frame["winning_reference"]=control.idxmax(axis=1)
        frame["reference_accuracy"]=control.max(axis=1)
        frame["gain"]=frame.posterior_local-frame.reference_accuracy
        paired.append(frame.reset_index())
    p=pd.concat(paired)
    result=p.groupby(["condition","draw","metric","reference"]).gain.agg(checkpoints="size",wins=lambda x:(x>1e-8).sum(),mean_gain="mean").reset_index()
    result["native_pass"]=(result.metric=="mlp")&(result.checkpoints==4)&(result.wins>=3)&(result.mean_gain>=0.5-1e-8)
    for frame,name in [(p,"paired"),(result,"summary")]:
        tmp=out/(name+".pending");frame.to_csv(tmp,index=False,float_format="%.6f");tmp.replace(out/(name+".csv"))

if __name__=="__main__":
    for bank in ("local_simclr","portable_stl"):summarize(bank)
