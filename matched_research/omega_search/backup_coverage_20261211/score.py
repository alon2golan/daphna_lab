"""Pair measured native results against the strongest of the four predeclared references."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REFS = ("maxherding", "uherding", "probcover", "pc_calibrated")
KEY = ["bank", "condition", "budget", "seed", "annotation_sha256"]
BANKS = ("byol", "simclr", "imagenet50")
BUDGETS = (100,400,800,1400)
CASES = ("clean","sym20","sym30","sym40","sym50")


def score(partial):
    control = pd.read_csv(ROOT.parent / "balanced_coverage_20261211/pilot_accuracy.csv")
    control = control[control.method.isin(REFS)]
    tables=[]
    for bank in BANKS:
        path = ROOT / bank / "accuracy.csv"
        if partial and not path.exists():
            continue
        g = pd.read_csv(path)
        expected = pd.MultiIndex.from_product([CASES if bank=="imagenet50" else (*CASES,"cifar100n"),BUDGETS],
                                               names=["condition","budget"])
        ix = g.set_index(expected.names).index
        if (not ix.is_unique or len(ix.difference(expected)) or (not partial and len(ix)!=len(expected))
                or not g.method.eq("two_representative").all() or not g.bank.eq(bank).all()
                or not g.seed.eq(0).all() or not g.test_count.eq(2500 if bank=="imagenet50" else 10000).all()):
            raise ValueError(f"Unmatched checkpoint grid {bank}")
        g=g.merge(control,on=KEY,suffixes=("","_reference"),validate="one_to_many")
        if len(g)!=len(ix)*len(REFS) or g.groupby(KEY).method_reference.nunique().ne(4).any():
            raise ValueError("Missing paired reference at identical annotation, seed and budget")
        tables.append(g)
    if not tables:
        return
    data=pd.concat(tables,ignore_index=True)
    stats=[]
    pairs=[]
    for metric in ("mlp","one_nn"):
        for (bank,case),g in data.groupby(["bank","condition"]):
            for ref in (*REFS,"strongest"):
                h=g.sort_values([metric+"_reference","method_reference"],ascending=[False,True])
                h=h.drop_duplicates(KEY) if ref=="strongest" else h[h.method_reference.eq(ref)]
                diff=(h[metric]-h[metric+"_reference"]).round(6)
                for (_,r),d in zip(h.iterrows(),diff):
                    pairs.append(dict(bank=bank,condition=case,budget=r.budget,seed=r.seed,annotation_sha256=r.annotation_sha256,
                                      metric=metric,reference=ref,actual_reference=r.method_reference,accuracy=r[metric],
                                      reference_accuracy=r[metric+"_reference"],delta_pp=d))
                if len(diff)==4:
                    stats.append(dict(bank=bank,condition=case,metric=metric,reference=ref,mean_pp=diff.mean(),
                                      wins=int(diff.gt(0).sum()),ties=int(diff.eq(0).sum()),budgets=4,
                                      passes=bool(diff.mean()>=.5-1e-8 and diff.gt(0).sum()>=3)))
    pd.DataFrame(pairs).to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    summary=pd.DataFrame(stats,columns=["bank","condition","metric","reference","mean_pp","wins","ties","budgets","passes"])
    summary.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")
    outcome=[]
    if not summary.empty:
        for bank,g in summary.query('metric=="mlp" and reference=="strongest"').groupby("bank"):
            a=g.set_index("condition").passes
            if set(CASES).issubset(a.index):
                count=int(a[list(CASES[1:])].sum())
                outcome.append(dict(bank=bank,clean=bool(a.clean),symmetric_rates_passing=count,symmetric=count>=3,
                                    advance=bool(a.clean or count>=3)))
    if outcome:
        pd.DataFrame(outcome).to_csv(ROOT/"decisions.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partial",action="store_true")
    score(cli.parse_args().partial)
