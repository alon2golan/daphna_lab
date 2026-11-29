import json
from pilot_io import OUTPUT, RUNS, INPUTS, train_labels
import score as s
import numpy as np, pandas as pd

root = OUTPUT
inp = INPUTS
train = np.load(inp / "train_features.npy")
test = np.load(inp / "test_features.npy")
truth = np.load(inp / "test_targets.npy")
oracle = train_labels()
z = s.unit(train)
v = s.unit(test)
mu = z.mean(0)
a = s.unit(z - mu)
b = s.unit(v - mu)
out = []
for cond in ["clean", "sym30", "sym40", "sym50", "asym30", "asym40", "asym50"]:
    run = RUNS / (cond + "_s71")
    for ep in json.loads((run / "summary.json").read_text())["cells"]:
        with np.load(run / "fits" / f"{ep['budget']:05}" / "fit_inputs.npz") as f:
            ids, y, k, au = [
                f[n]
                for n in (
                    "acquired_indices",
                    "observed_labels",
                    "base_keep",
                    "aum_scores",
                )
            ]
        n = np.bincount(y, minlength=100)
        kr = k.sum()
        right = oracle[ids] == y
        X = a[ids]
        row = dict(cond=cond, b=ep["budget"])
        for coef in (-1, 0, 0.5, 1):
            adj = au - coef * np.log((n[y] + 1) / (len(y) / 100 + 1))
            keep = np.argsort(-adj, kind="stable")[:kr]
            cc, cl = np.unique(y[keep], return_inverse=True)
            P = s.unit(np.eye(len(cc), dtype=np.float32)[cl].T @ X[keep])
            row["acc" + str(coef)] = (cc[(b @ P.T).argmax(1)] == truth).mean() * 100
            row["hits" + str(coef)] = right[keep].sum()
        # Estimate a calibrated holdout margin using nearest retained class prototypes with own annotation removed.
        Y = np.eye(100, dtype=np.float32)[y]
        P = Y.T @ X
        ss = X @ P.T
        norm = lambda t: t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)
        pred = X @ norm(P).T
        own = np.sum(X * norm(P[y] - X), 1)
        pred[np.arange(len(ids)), y] = -np.inf
        gap = own - pred.max(1)
        # standardized offset or exact robust scale, no true class consulted
        for name, score in [
            ("peer", gap),
            ("fusion", au / au.std() + gap / gap.std()),
            ("gap_prior", au + np.log(n[y] + 1)),
        ]:
            keep = np.argsort(-score, kind="stable")[:kr]
            cc, cl = np.unique(y[keep], return_inverse=True)
            p = s.unit(np.eye(len(cc), dtype=np.float32)[cl].T @ X[keep])
            row[name] = (cc[(b @ p.T).argmax(1)] == truth).mean() * 100
            row[name + "hits"] = right[keep].sum()
        out.append(row)
d = pd.DataFrame(out)
d.to_csv(root / "prior_filter.csv", index=False)
print(d.groupby("cond").mean(numeric_only=True).T.round(2))
