"""Pair each local intervention only against locally measured, same-readout references."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
KEY=["condition","draw","budget","seed","annotation_sha256","metric","test_count"]
PARENTS={"gv_maxherding":"maxherding","gv_probcover":"probcover"}
CORE=("maxherding","probcover","uherding")


def report():
    parts=[pd.read_csv(ROOT/name) for name in ("nearest.csv","native.csv") if (ROOT/name).is_file()]
    if not parts:return
    obs=pd.concat(parts,ignore_index=True)
    assert not obs.duplicated(KEY+["method"]).any() and obs.test_count.eq(10000).all() and obs.seed.eq(0).all()
    pins=json.loads((ROOT/"manifest.json").read_text())["labels"]
    assert all(pins[f"{r.condition}_{r.draw}"]==r.annotation_sha256 for r in obs.itertuples())
    tab=obs.pivot(index=KEY,columns="method",values="accuracy")
    pairs=[]
    for arm,parent in PARENTS.items():
        if arm not in tab:continue
        for ref,methods in [(parent,(parent,)),("direct_vopt",("direct_vopt",)),("core_three",CORE),("core_plus_direct",(*CORE,"direct_vopt"))]:
            if not set(methods)<=set(tab.columns):continue
            block=tab[[arm,*methods]].dropna()
            if block.empty:continue
            q=block[list(methods)]
            pairs.append(pd.DataFrame(dict(candidate_accuracy=block[arm],reference_accuracy=q.max(axis=1),
                winning_reference=q.idxmax(axis=1),delta_pp=(block[arm]-q.max(axis=1)).round(6))).assign(candidate=arm,reference=ref).reset_index())
    if not pairs:return
    pairs=pd.concat(pairs,ignore_index=True)
    summary=pairs.groupby(["candidate","reference","metric","condition","draw"]).delta_pp.agg(
        budgets="size",wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp="mean").reset_index()
    summary["expected"]=summary.metric.map({"mlp":4,"one_nn":14})
    for name,result in (("paired",pairs),("summary",summary)):
        file=ROOT/f"{name}.csv";tmp=file.with_suffix(".pending")
        result.to_csv(tmp,index=False,float_format="%.6f");tmp.replace(file)
    print(len(obs),"local cells;",len(pairs),"matched contrasts")


if __name__=="__main__":report()
