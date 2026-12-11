"""Secondary non-gating comparisons to all-label NPC and available released adaptive U."""
from pathlib import Path

import pandas as pd

from score import BANKS, KEY

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT.parent/"adaptive_coverage"


def compare():
    results=[]
    for bank in BANKS:
        raw=ROOT/bank/"accuracy.csv"
        if not raw.is_file():
            continue
        arm=pd.read_csv(raw)
        source=pd.read_csv(ARCHIVE/"split_20261208/exports"/bank/"accuracy.csv")
        refs=[source[source.method.isin(("npc","weighted_npc"))]]
        if bank=="byol":
            refs.append(pd.read_csv(ARCHIVE/"published_uherding/accuracy.csv"))
        controls=pd.concat(refs).assign(bank=bank)
        if controls.duplicated(KEY+["method"]).any():
            raise ValueError("Duplicated contextual control")
        for ref,rows in controls.groupby("method"):
            cells=arm.merge(rows,on=KEY,how="inner",suffixes=("","_ref"),validate="one_to_one")
            for case,g in cells.groupby("condition"):
                for metric in ("mlp","one_nn"):
                    delta=(g[metric]-g[metric+"_ref"]).round(6)
                    results.append(dict(bank=bank,condition=case,reference=ref,metric=metric,
                                        budgets=len(g),mean_pp=delta.mean(),wins=delta.gt(0).sum(),ties=delta.eq(0).sum()))
    if results:
        pd.DataFrame(results).to_csv(ROOT/"published_context.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    compare()
