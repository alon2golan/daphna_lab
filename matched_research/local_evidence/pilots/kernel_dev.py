import json
from pilot_io import OUTPUT, RUNS, INPUTS, GRAPH
import score as s
import numpy as np, pandas as pd

root = OUTPUT
inp = INPUTS
train = np.load(inp / "train_features.npy")
test = np.load(inp / "test_features.npy")
truth = np.load(inp / "test_targets.npy")
z = s.unit(train)
v = s.unit(test)
g = np.load(GRAPH)["neighbors"]
m = z.mean(0)
df = z - np.concatenate([z[rr].mean(1) for rr in np.array_split(g, 50)])
e, B = np.linalg.eigh(df.T @ df / len(z))
M = B * e ** (-0.25)
# Clamp to zero beyond orthogonality. Power kernels span independent confirmations of features.
rows = []
for geom, (a, b) in {
    "simple": (s.unit(train - train.mean(0)), s.unit(test - train.mean(0))),
    "resid": (s.unit((z - m) @ M), s.unit((v - m) @ M)),
}.items():
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            Z = a[ids]
            BQ = b @ Z.T
            GG = Z @ Z.T
            near = np.einsum("id,ikd->ik", Z, a[g[ids]])
            Y = np.eye(100, dtype=np.float32)[y]
            N = Y.sum(0)
            row = dict(geom=geom, c=cond, b=ep["budget"])
            for k in (1, 2, 3, 4, 6):
                tr = np.maximum(GG, 0) ** k
                te = np.maximum(BQ, 0) ** k
                nn = np.maximum(near, 0) ** k
                np.fill_diagonal(tr, 0)
                qq = te @ Y
                ww = np.einsum("ic,ic->c", tr @ Y, Y)
                for name, di in [
                    ("stock", np.ones(len(y))),
                    ("knn", nn.mean(1)),
                    ("noloo", np.zeros(len(y))),
                ]:
                    den = ww + di @ Y
                    if name == "noloo":
                        den = np.where(den > 1e-5, den, N * 0.1)
                    p = qq / np.sqrt(np.maximum(den, 1e-8))
                    p[:, N == 0] = -np.inf
                    row[f"p{k}_{name}"] = 100 * np.mean(p.argmax(1) == truth)
                for name, den in [
                    ("sum", np.ones(100)),
                    ("sqrt", np.sqrt(N)),
                    ("mean", N),
                ]:
                    p = qq / np.maximum(den, 1)
                    p[:, N == 0] = -np.inf
                    row[f"p{k}_{name}"] = 100 * np.mean(p.argmax(1) == truth)
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "kernel_dev.csv", index=False)
print(
    d.groupby("geom")
    .mean(numeric_only=True)
    .T.sort_values("simple", ascending=False)
    .round(2)
)
