"""Collect exact-seed native control rows for the original feature banks."""
import argparse
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/"adaptive_coverage"
CASES=("clean","sym20","sym30","sym40","sym50","cifar100n")


def gather(out):
    rows=[]
    for bank in ("byol","simclr","imagenet50"):
        data=pd.read_csv(BASE/"split_20261208/exports"/bank/"accuracy.csv")
        rows.append(data[data.method.isin(("maxherding","uherding","probcover","npc","weighted_npc"))].assign(bank=bank))
    rows.extend([pd.read_csv(BASE/"published_uherding/accuracy.csv").assign(bank="byol"),
                 pd.read_csv(BASE/"partition/published_typiclust/accuracy.csv").assign(bank="byol")])
    pc=pd.read_csv(ROOT/"balanced_coverage_20261211/pilot_accuracy.csv")
    rows.append(pc[pc.method.eq("pc_calibrated")])
    data=pd.concat(rows,ignore_index=True)
    data=data[data.condition.isin(CASES)&data.budget.isin(range(100,1401,100))&data.bank.isin(("byol","simclr","imagenet50"))]
    cols=["bank","condition","budget","method","seed","annotation_sha256","membership_key","one_nn","mlp"]
    if not data.seed.eq(0).all() or data.duplicated(cols[:5]).any() or data[cols].isna().any().any():
        raise ValueError("Incompatible historic control rows")
    data[cols].to_csv(out,index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    gather(cli.parse_args().path)
