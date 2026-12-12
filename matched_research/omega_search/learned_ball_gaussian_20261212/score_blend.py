"""Evaluate each independent acquisition using the identical archived native classifier."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"prototype_jackknife_20261212"))
import score as stock

METHODS = ("learned_blend","half_blend")


def report(candidate, references):
    table = pd.concat([references,pd.DataFrame(candidate)],ignore_index=True)
    assert not table.duplicated(stock.KEY+["method"]).any()
    pivot = table.pivot(index=stock.KEY,columns="method",values="accuracy")
    pieces = []
    for method in METHODS:
        if method not in pivot:
            continue
        sets = {name:[name] for name in stock.CORE}
        sets["best_three"] = list(stock.CORE)
        if method=="learned_blend" and "half_blend" in pivot:
            sets["half_blend"] = ["half_blend"]
        for name,parents in sets.items():
            sample = pivot[[method,*parents]].dropna()
            if len(sample):
                base = sample[parents].max(axis=1)
                pieces.append(pd.DataFrame(dict(method=method,reference=name,
                    candidate_accuracy=sample[method],reference_accuracy=base,
                    winning_reference=sample[parents].idxmax(axis=1),delta_pp=(sample[method]-base).round(6))).reset_index())
    if pieces:
        pairs = pd.concat(pieces,ignore_index=True)
        stock.export(pairs,"paired.csv")
        stats = pairs.groupby(["condition","draw","method","reference","metric"]).delta_pp.agg(
            budgets="size",wins=lambda x:(x>0).sum(),ties=lambda x:(x==0).sum(),mean_pp="mean").reset_index()
        stats["expected"] = stats.metric.map({"mlp":4,"one_nn":14})
        stock.export(stats,"summary.csv")


if __name__=="__main__":
    stock.ROOT = ROOT
    stock.METHODS = METHODS
    stock.report = report
    stock.run()
