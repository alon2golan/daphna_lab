"""Replay archived known labels and ordered rows for a geometry-only comparison."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = Path("/private/tmp/local-bank-recovery-20261212/byol")


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def membership(rows, labels):
    digest = hashlib.sha256()
    for a in (rows, labels):
        a = np.ascontiguousarray(a, dtype=np.int64)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def main():
    tx = unit(np.load(DATA / "test.npy"))
    xx = unit(np.load(DATA / "eligible.npy"))
    yt = np.load(DATA / "test_targets.npy")
    rows = np.load(DATA / "eligible_rows.npy")
    archived = pd.read_csv(ROOT.parent / "graph_variance_weight_20261211/accuracy.csv")
    ref = archived.query("bank=='byol' and method=='uherding'").set_index(["condition","budget"])
    records = []
    for path in sorted((ROOT.parent / "peer_margin_20261212/original/byol/evaluation/orders").glob("*/paired_u.npz")):
        order = np.load(path)
        case = path.parent.name
        h, y = order["local"], order["known"]
        np.testing.assert_array_equal(rows[h], order["rows"])
        best = np.full(len(yt), -np.inf)
        winners = np.zeros(len(yt), int)
        for b in range(100, len(h)+1, 100):
            sim = xx[h[b-100:b]] @ tx.T
            ix = sim.argmax(0)
            scores = sim[ix, np.arange(len(yt))]
            update = scores > best
            winners[update] = ix[update] + b - 100
            best[update] = scores[update]
            measured = 100*np.mean(y[winners] == yt)
            expected = ref.loc[(case,b),"one_nn"]
            records.append(dict(archived_condition=case, budget=b,
                archived_1nn=expected, new_1nn=measured, delta_pp=round(measured-expected,6)))
    out = pd.DataFrame(records)
    out.to_csv(ROOT / "archived_byol_geometry_probe.csv", index=False, float_format="%.6f")
    print(out.groupby("archived_condition").delta_pp.agg(["size","mean","min","max"]))
    print("Exact matches", out.delta_pp.eq(0).sum(), "of", len(out))
    geometry=[]
    for method in ("maxherding","probcover","pc_calibrated","typiclust","uherding"):
        for case in ("clean","cifar100n"):
            name = f"uherding_{case}_0" if method=="uherding" else method
            path = DATA/"orders"/(name+".npy")
            if not path.exists():
                continue
            hist = np.load(path)
            observed = np.load(DATA/f"observed_{case}_0.npy")
            core = archived[(archived.bank=="byol") & (archived.method==method) & (archived.condition==case)].set_index("budget")
            for b in range(100,len(hist)+1,100):
                h = rows[hist[:b]]
                new = membership(h,observed[h])
                if b in core.index and pd.notna(core.loc[b,"membership_key"]):
                    geometry.append(dict(method=method,condition=case,budget=b,local=new,
                        archived=core.loc[b,"membership_key"],matches=new==core.loc[b,"membership_key"]))
    geometry=pd.DataFrame(geometry)
    geometry.to_csv(ROOT/"archived_byol_fresh_orders_probe.csv",index=False)
    print(geometry.groupby(["method","condition"]).matches.agg(["sum","size"]))


if __name__ == "__main__":
    main()
