"""Validate prefix membership for every available native/1NN cell, then aggregate."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reference_runs import CONDITIONS, Inputs, draw, native


def main(bank):
    inputs = Inputs(bank)
    frames = [pd.read_csv(p) for p in sorted((inputs.out/"cells").glob("*.csv"))
              if not p.name.endswith("pending.csv")]
    records = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if records.empty:
        return
    assert not records.duplicated(["method","condition","budget","metric"]).any()
    for (method,case),group in records.groupby(["method","condition"]):
        orderpath = inputs.order_path(method,case)
        if orderpath.exists():
            order = np.load(orderpath)
        elif method == "uherding":
            partial = inputs.data/f"uherding_{case}_{draw(case)}.state.npy"
            order = np.load(partial) if partial.exists() else np.load(inputs.order_path("maxherding","clean"))[:100]
        else:
            raise ValueError(f"Missing order for {method}, {case}")
        assert group.test_count.eq(10000).all() and group.seed.eq(0).all()
        assert group.annotation_sha256.eq(inputs.receipt["annotations"][f"{case}_{draw(case)}"]).all()
        for b,cells in group.groupby("budget"):
            h = order[:int(b)]
            assert len(h)==b and cells.membership_key.eq(native.study.membership_key(inputs.rows[h],inputs.labels[case][h])).all()
    warm = records.query("budget==100 and method in ['maxherding','uherding']")
    assert warm.groupby(["condition","metric"]).accuracy.nunique().max()<=1
    records["bank_label"] = "CIFAR-100 solo-learn " + bank + " re-extraction"
    dest = inputs.out/"accuracy.csv"
    tmp = dest.with_suffix(".pending.csv")
    records.sort_values(["method","condition","budget","metric"]).to_csv(tmp,index=False,float_format="%.6f")
    tmp.replace(dest)
    counts = records.groupby(["method","metric"]).size().unstack(fill_value=0)
    counts.to_csv(inputs.out/"progress.csv")
    print(counts)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",choices=("byol","barlow"))
    main(p.parse_args().bank)
