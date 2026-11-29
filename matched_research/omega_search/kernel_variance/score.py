"""Validate every pair and report primary-budget 1NN gains."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def paired():
    df = pd.concat([pd.read_csv(p) for p in sorted(HERE.glob("pilot_*.csv"))])
    archived = pd.concat([pd.read_csv(p) for p in (HERE.parent / "gain").glob("pilot_*.csv")])
    idx = ["pool_seed","condition","budget","pool_sha256","acquired_order_sha256"]
    replay = df[df.method=="maxherding"].merge(archived[archived.method=="maxherding"], on=idx, validate="one_to_one")
    assert len(replay) == 480 and (replay.one_nn_x - replay.one_nn_y).abs().max() < 1e-9
    assert df.groupby(["pool_seed","method","budget"]).acquired_order_sha256.nunique().eq(1).all()
    assert df[df.budget==100].groupby("pool_seed").acquired_order_sha256.nunique().eq(1).all()
    grid = df[df.budget.isin([400,800,1200,1600,2000])].pivot(
        index=["pool_seed","condition","budget"],columns="method",values="one_nn").reset_index()
    assert len(grid)==120 and not grid.isna().any().any()
    grid["domain"]=grid.condition.str.replace(r"^(sym|asym)\d+$",r"\1",regex=True)
    for method in ("maxherding","nearest"):
        grid["vs_"+method]=grid.all_anchors-grid[method]
    return grid


if __name__ == "__main__":
    grid = paired()
    for key in ("domain","condition"):
        for label, sub in grid.groupby(key):
            print(label,len(sub),[(k, round(sub[k].mean(),3), int((sub[k]>1e-8).sum()))
                                  for k in ("vs_maxherding","vs_nearest")])
