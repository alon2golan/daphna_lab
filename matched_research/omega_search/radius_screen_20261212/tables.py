"""Lock the clean-test selected radius before aggregating any noise condition."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
BANKS=("byol","simclr","imagenet50")
KEY=["bank","condition","budget","seed","annotation_sha256"]
THREE=["maxherding","uherding","probcover"]
EIGHT=THREE+["released_uherding","pc_calibrated","typiclust","npc_original","weighted_npc_original"]


def write(data, name):
    data.to_csv(ROOT/name,index=False,float_format="%.6f")


def collect(bank):
    directory=ROOT/bank
    audit=json.loads((directory/"order_audit.json").read_text())
    scores=pd.read_csv(directory/"accuracy.csv")
    assert audit["clean_test_tuned"] and len(audit["arms"])==12
    assert scores.bank.eq(bank).all() and scores.seed.eq(0).all()
    assert not scores.duplicated(KEY+["method"]).any()
    assert scores.test_count.eq(2500 if bank=="imagenet50" else 10000).all()
    rank=[]
    for method,arm in audit["arms"].items():
        with np.load(directory/"orders"/(method+".npz")) as z:
            assert len(z["local"])==len(np.unique(z["local"]))==arm["count"]
            assert hashlib.sha256(z["rows"].astype("<i8").tobytes()).hexdigest()==arm["order_sha256"]
        group=scores[scores.method.eq(method)]
        if arm["count"]<1400:
            assert arm["uncovered"]==0 and group.empty
        else:
            cells=group.groupby("condition").budget.agg(list)
            assert len(cells)==(9 if bank=="imagenet50" else 10)
            assert all(sorted(x)==list(range(100,1401,100)) for x in cells)
            assert group.radius.eq(arm["radius"]).all()
            clean=group.loc[group.condition.eq("clean"),"one_nn"].mean()
            np.testing.assert_allclose(clean,arm["clean_mean"],rtol=0,atol=1e-6)
        rank.append(dict(bank=bank,method=method,radius=arm["radius"],labels=arm["count"],
            clean_test_1nn_mean=arm.get("clean_mean"),status="ranked" if len(group) else "exhausted"))
    ranks=pd.DataFrame(rank).sort_values(["clean_test_1nn_mean","radius"],ascending=[False,True])
    ranks["rank"]=ranks.clean_test_1nn_mean.rank(method="first",ascending=False).astype("Int64")
    ranks["gap_vs_065_pp"]=ranks.clean_test_1nn_mean-ranks.loc[ranks.radius.eq(.65),"clean_test_1nn_mean"].item()
    scores["selected_on_clean_test"]=scores.method.eq(ranks.iloc[0].method)
    return ranks,scores


def run():
    rank,acc=zip(*(collect(bank) for bank in BANKS))
    rankings=pd.concat(rank,ignore_index=True)
    write(rankings,"rankings.csv")
    scores=pd.concat(acc,ignore_index=True)
    archive=pd.read_csv(ROOT.parent/"graph_variance_weight_20261211/accuracy.csv")
    controls=archive[archive.method.isin(EIGHT)].pivot(index=KEY,columns="method",values="one_nn")
    assert not controls[EIGHT].isna().any().any()
    controls["best_three"]=controls[THREE].max(axis=1)
    controls["best_eight"]=controls[EIGHT].max(axis=1)
    data=scores.merge(controls.reset_index(),on=KEY,validate="many_to_one")
    assert len(data)==len(scores)
    data["regime"]=data.condition.str.replace(r"^(a?sym)\d+$",r"\1",regex=True)
    refs=["probcover","pc_calibrated","best_three","best_eight"]
    stats={"cells":("budget","size"),"mean_1nn":("one_nn","mean")}
    for ref in refs:
        delta="gain_vs_"+ref
        data[delta]=(data.one_nn-data[ref]).round(6)
        stats[delta+"_pp"]=(delta,"mean")
        stats["wins_vs_"+ref]=(delta,lambda s:(s>0).sum())
        stats["ties_vs_"+ref]=(delta,lambda s:(s==0).sum())
    group=["bank","method","radius","selected_on_clean_test"]
    for field in ("condition","regime"):
        result=data.groupby(group+[field]).agg(**stats).reset_index()
        write(result,field+"s.csv")
    winners=data[data.selected_on_clean_test]
    assert len(winners)==len(controls)
    write(winners.sort_values(KEY),"paired_winners.csv")
    print(rankings[rankings["rank"].le(3)].round(3).to_string(index=False))
    print(result[result.selected_on_clean_test].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
