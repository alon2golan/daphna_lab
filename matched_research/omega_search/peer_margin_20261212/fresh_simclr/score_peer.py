"""Score complete and partial U-Herding trajectories with the matched original evaluator."""
from pathlib import Path
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent.parent
sys.path.insert(0,str(LAB/"prototype_jackknife_20261212"))
import score as stock

METHODS=("signed_peer","rescue_peer")


def report(candidate,reference):
    scores=pd.concat([reference,pd.DataFrame(candidate)],ignore_index=True)
    assert not scores.duplicated(stock.KEY+["method"]).any()
    grid=scores.pivot(index=stock.KEY,columns="method",values="accuracy")
    out=[]
    for method in METHODS:
        if method not in grid:
            continue
        refs={r:[r] for r in stock.CORE}
        refs["best_three"]=list(stock.CORE)
        if method=="signed_peer" and "rescue_peer" in grid:
            refs["rescue_peer"]=["rescue_peer"]
        for name,control in refs.items():
            paired=grid[[method,*control]].dropna()
            if paired.empty:
                continue
            base=paired[control].max(axis=1)
            out.append(pd.DataFrame(dict(method=method,reference=name,candidate_accuracy=paired[method],
                reference_accuracy=base,winning_reference=paired[control].idxmax(axis=1),
                delta_pp=(paired[method]-base).round(6))).reset_index())
    if out:
        records=pd.concat(out,ignore_index=True)
        stock.export(records,"paired.csv")
        summary=records.groupby(["condition","draw","method","reference","metric"]).delta_pp.agg(
            budgets="size",wins=lambda s:(s>0).sum(),ties=lambda s:(s==0).sum(),mean_pp="mean").reset_index()
        stock.export(summary,"summary.csv")


if __name__=="__main__":
    stock.ROOT=ROOT
    stock.METHODS=METHODS
    stock.report=report
    stock.run()
