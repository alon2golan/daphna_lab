"""Build exact budget memberships and reference scores from the four laboratory archives."""
import argparse
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
ARCHIVE=ROOT/"adaptive_coverage"


def build(destination):
    old=pd.read_csv(ARCHIVE/"split_20261208/exports/byol/accuracy.csv")
    cal=pd.read_csv(ROOT/"balanced_coverage_20261211/pilot_accuracy.csv")
    rows=pd.concat([old[old.method.isin(("maxherding","uherding","probcover"))],
                    pd.read_csv(ARCHIVE/"partition/published_typiclust/accuracy.csv"),
                    pd.read_csv(ARCHIVE/"published_uherding/accuracy.csv"),
                    cal[cal.bank.eq("byol") & cal.method.eq("pc_calibrated")]],ignore_index=True)
    rows=rows[rows.condition.isin(("clean","sym20","sym30","sym40","sym50","cifar100n"))
              & rows.budget.isin(range(100,1401,100))]
    fields=["condition","method","budget","seed","annotation_sha256","membership_key","one_nn"]
    if len(rows)!=444 or rows.duplicated(fields[:4]).any() or not rows.seed.eq(0).all():
        raise ValueError("Expected 420 full trajectories' checkpoints and 24 calibrated PC checks")
    rows[fields].to_csv(destination,index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    build(p.parse_args().destination)
