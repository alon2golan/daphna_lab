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
x = z - m
t = v - m
T = x.T @ x / len(x)
ev, V = np.linalg.eigh(T)
A = V / np.sqrt(np.maximum(ev, 1e-8))
zx = x @ A
neigh = np.concatenate([zx[rr].mean(1) for rr in np.array_split(g, 50)])
C = zx.T @ neigh / len(z)
C = (C + C.T) / 2
l, Q = np.linalg.eigh(C)
print(l.min(), l.max(), np.quantile(l, [0.1, 0.5, 0.9]), flush=True)
# Include relative density of endpoints in within-edge covariance for the Gaussian comparison.
degree = np.bincount(g.ravel(), minlength=len(g)) / g.shape[1]
W = (np.eye(len(l)) + (zx.T @ (degree[:, None] * zx)) / len(z)) / 2 - C
w, R = np.linalg.eigh(W)
bases = {
    "white": A,
    "center": np.eye(512, dtype=np.float32),
    "predictable": (A @ Q) * np.maximum(l, 0),
    "positive": (A @ Q) * np.sqrt(np.maximum(l, 0)),
    "odds": (A @ Q) * np.sqrt(np.maximum(l, 0) / np.maximum(1 - l, 0.01)),
    "kiss": (A @ R) * np.sqrt(np.maximum(1 / w - 1, 0)),
}
means = np.concatenate([z[rr].mean(1) for rr in np.array_split(g, 50)])
df = z - means
e, B = np.linalg.eigh(df.T @ df / len(z))
bases["resid"] = B * e ** (-0.25)
out = []
for key, M in bases.items():
    a = s.unit(x @ M.astype(np.float32))
    b = s.unit(t @ M.astype(np.float32))
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for r in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, r)
            aa = a[ids]
            count = np.bincount(y, minlength=100)
            row = dict(key=key, cond=cond, b=r["budget"])
            with np.load(run / "fits" / f"{r['budget']:05}" / "fit_inputs.npz") as ar:
                au = ar["aum_scores"][ar["base_keep"]]
            total = np.zeros((100, 512), np.float32)
            np.add.at(total, y, aa)
            norm = lambda v: (
                v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
            )
            near = s.classify(b, aa, y)
            row["nn"] = 100 * np.mean(near == truth)
            AUM = np.zeros(len(y))
            peer = np.sum(aa * norm(total[y] - aa), axis=1)
            for c in np.unique(y):
                sel = y == c
                AUM[sel] = (np.argsort(np.argsort(au[sel])) + 0.5) / sel.sum()
            for name, weight in [
                ("unit", np.ones(len(y))),
                ("aum", 2 * AUM),
                ("peer", np.maximum(peer, 0.1)),
                ("aumpeer", (0.5 + AUM) * np.maximum(peer, 0.1)),
            ]:
                proto = np.zeros_like(total)
                np.add.at(proto, y, aa * weight[:, None])
                p = b @ norm(proto).T
                p[:, count == 0] = -np.inf
                row[name] = np.mean(p.argmax(1) == truth) * 100
            out.append(row)
    print(key, flush=True)
d = pd.DataFrame(out)
d.to_csv(base / "spectral_dev.csv", index=False)
print(d.groupby("key").mean(numeric_only=True).round(2))
