import json
from pilot_io import OUTPUT, RUNS, INPUTS, GRAPH
import score as s
import numpy as np, pandas as pd

base = OUTPUT
inputs = INPUTS
z = s.unit(np.load(inputs / "train_features.npy"))
v = s.unit(np.load(inputs / "test_features.npy"))
truth = np.load(inputs / "test_targets.npy")
g = np.load(GRAPH)["neighbors"]
m = z.mean(0)
df = z - np.concatenate([z[rr].mean(1) for rr in np.array_split(g, 50)])
e, B = np.linalg.eigh(df.T @ df / len(z))
M = B * e ** (-0.25)
a = s.unit((z - m) @ M)
b = s.unit((v - m) @ M)
rows = []
for cond in ["clean", "sym30", "sym50", "asym30", "asym50"]:
    run = RUNS / (cond + "_s71")
    for r in json.loads((run / "summary.json").read_text())["cells"][::2]:
        with np.load(run / "fits" / f"{r['budget']:05}" / "fit_inputs.npz") as f:
            ids, y, k, au = [
                f[key]
                for key in (
                    "acquired_indices",
                    "observed_labels",
                    "base_keep",
                    "aum_scores",
                )
            ]
        u = a[ids]
        count = np.bincount(y[k], minlength=100)
        tot = np.bincount(y, minlength=100)
        norm = lambda t: t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)
        ones = np.eye(100, dtype=np.float32)[y]
        az = ones[k].T @ u[k]
        rz = ones[~k].T @ u[~k]
        p = norm(az)
        cos = u @ p.T
        own = cos[np.arange(len(y)), y]
        cos[np.arange(len(y)), y] = -np.inf
        gap = own - cos.max(1)
        agree = gap >= 0
        vote = cos.argmax(1)
        row = dict(cond=cond, b=r["budget"])

        def evaluate(name, sum_):
            sc = b @ norm(sum_).T
            sc[:, np.linalg.norm(sum_, axis=1) < 1e-8] = -np.inf
            row[name] = (sc.argmax(1) == truth).mean() * 100

        for name, w in [
            ("none", 0),
            ("all", 1),
            ("quarter", 0.25),
            ("half", 0.5),
            ("class", 1 / (1 + count[:, None])),
            ("deficit", 1 / np.sqrt(1 + count[:, None])),
            ("post", (1 + count[:, None]) / (2 + tot[:, None])),
        ]:
            evaluate(name, az + w * rz)
        for name, ww in [
            ("agree", agree),
            ("entropy", 1 / (1 + np.exp(-12 * gap))),
            ("sechalf", 0.5 + 0.5 * agree),
        ]:
            evaluate(name, az + (ones[~k] * ww[~k, None]).T @ u[~k])
        # Average of released predictions for rejected class and nearest retained alternative.
        for name, th in [("relab", 0), ("relabconf", 0.12)]:
            sc = u @ p.T
            sc[:, count == 0] = -np.inf
            cl = sc.argmax(1)
            top = np.partition(sc, -2, axis=1)[:, -2:]
            ix = (~k) & ((top[:, 1] - top[:, 0]) >= th)
            evals = np.eye(100, dtype=np.float32)[cl[ix]].T @ u[ix]
            evaluate(name, az + evals)
        # Unbiased correction for estimated uncertainty of a unit class direction.
        for l in (1, 2, 4):
            for nm, agg, ct in [
                ("keep", az, count),
                ("all", az + 0.5 * rz, 0.75 * count + 0.25 * tot),
            ]:
                sim = (b @ agg.T) / np.sqrt(np.sum(agg * agg, axis=1) + l)[None, :]
                sim[:, ct == 0] = -np.inf
                row[nm + str(l)] = (sim.argmax(1) == truth).mean() * 100
        rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(base / "rescue_dev.csv", index=False)
print(d.groupby("cond").mean(numeric_only=True).round(2).T)
print(d.drop(columns=["cond", "b"]).mean().sort_values(ascending=False).round(2))
