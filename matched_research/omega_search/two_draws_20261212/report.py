"""Verify every arm against its own unchanged first round and reference history."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from two import METHODS, check

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from paired_acquisition_scores import KEY, compare, summarize,write


def report():
    check()
    paths=sorted(ROOT.glob("imagenet50/nearest/*.csv"))
    if not paths:return
    controls=pd.read_csv(ROOT.parent/"graph_variance_weight_20261211/accuracy.csv")
    d=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    assert d.bank.eq("imagenet50").all() and d.condition.eq("clean").all()
    assert d.method.isin(METHODS).all() and d.test_count.eq(2500).all()
    assert d.one_nn.between(0,100).all() and d.seed.eq(0).all()
    for m,g in d.groupby("method"):
        assert sorted(g.budget)==list(range(100,1401,100))
        if m.endswith("release"):
            cert=json.loads((ROOT/f"imagenet50/certificates/clean_{m}.json").read_text())
            assert cert["annotation_sha256"]==g.annotation_sha256.iloc[0]
            assert len(cert["rounds"])==14
            assert all(r["native_margin_sha256"]!=r["effective_weight_sha256"] for r in cert["rounds"][1:])
        else:
            for r in g[g.budget>100].itertuples():
                record=json.loads((ROOT/f"imagenet50/rounds/clean/{m}/{r.budget-100:04d}.json").read_text())
                assert record["membership_key"]==r.membership_key and record["annotation_sha256"]==r.annotation_sha256
    native=sorted(ROOT.glob("imagenet50/native/*.csv"))
    if native:
        scores=pd.concat([pd.read_csv(p) for p in native],ignore_index=True)
        keys=KEY+["method","test_count","membership_key"]
        d=d.merge(scores[keys+["mlp"]],how="left",on=keys,validate="one_to_one")
        assert scores.mlp.between(0,100).all() and d.mlp.count()==len(scores)
    else:d["mlp"]=np.nan
    first=d[d.budget==100].copy()
    first["method"]=np.where(first.method.str.endswith("_max"),"uherding","released_uherding")
    test=first.merge(controls,on=KEY+["method","membership_key"],validate="many_to_one")
    assert len(test)==len(first)
    for col in ["mlp","one_nn"]:
        valid=test[col+"_x"].notna()
        np.testing.assert_allclose(test.loc[valid,col+"_x"],test.loc[valid,col+"_y"],atol=1e-5,rtol=0)
    write(d,ROOT/"accuracy.csv")
    def read(study,names):
        out=pd.read_csv(ROOT.parent/(study+"_20261212")/"accuracy.csv")
        return out[out.method.isin(names)&out.condition.eq("clean")&out.bank.eq("imagenet50")]
    base=read("coverage_margin",["released_chance","paired_margin"])
    fixed=read("chance_margin",["chance_margin","uherding_replay"])
    scores=pd.concat([d,base,fixed],ignore_index=True)
    comparisons={m:(["chance_margin","uherding_replay"] if m.endswith("max") else ["released_chance","paired_margin"])
                 for m in METHODS}
    pairs=compare(scores,controls,METHODS,comparisons)
    write(pairs,ROOT/"paired.csv")
    result=summarize(pairs)
    write(result,ROOT/"summary.csv")
    print(result.query("metric=='mlp' and reference=='best_three'").to_string(index=False))


if __name__=="__main__":report()
