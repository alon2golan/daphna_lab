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
m = z.mean(0)
g = np.load(GRAPH)["neighbors"]
df = z - np.concatenate([z[rr].mean(1) for rr in np.array_split(g, 50)])
e, B = np.linalg.eigh(df.T @ df / len(z))
M = (B * e ** (-0.25)) @ B.T


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


rows = []
for geom, (a, b) in {
    "center": (s.unit(z - m), s.unit(v - m)),
    "resid": (s.unit((z - m) @ M), s.unit((v - m) @ M)),
}.items():
    nbravg = np.concatenate([a[rr].mean(1) for rr in np.array_split(g, 50)])
    nbr2 = np.concatenate([(a[rr] ** 2).mean(1) for rr in np.array_split(g, 50)])
    var0 = a.var(0)
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            X = a[ids]
            cc, yi = np.unique(y, return_inverse=True)
            Y = np.eye(len(cc), dtype=np.float32)[yi]
            n = Y.sum(0)[:, None]
            mu = (Y.T @ X) / n
            row = dict(geom=geom, cond=cond, b=ep["budget"])

            def sc(k, v):
                row[k] = np.mean(cc[v.argmax(1)] == truth) * 100

            sc("cos", b @ norm(mu).T)
            within = Y.T @ ((X - mu[yi]) ** 2) / np.maximum(n - 1, 1)
            localvar = Y.T @ (nbr2[ids] - 2 * nbravg[ids] * X + X**2) / n
            cloudvar = Y.T @ nbr2[ids] / n - (Y.T @ nbravg[ids] / n) ** 2
            for nm, vr in [
                ("labeled", within),
                ("near", localvar),
                ("cloud", cloudvar),
            ]:
                # Relative per-channel reliability, shrink to one using equal prior and empirical variance.
                scaled = vr / np.maximum(var0, 1e-8)
                for lam in (1, 5):
                    for agg, ratio in [
                        ("fixed", (scaled + lam) / (1 + lam)),
                        ("count", (scaled * n + lam) / (n + lam)),
                    ]:
                        w = 1 / np.maximum(ratio, 0.05)
                        W = mu * w
                        sc(
                            nm + str(lam) + agg + "cos",
                            (b @ W.T)
                            / np.sqrt(
                                (b**2 @ w.T) * np.sum(mu * W, axis=1)[None, :] + 1e-10
                            ),
                        )
                        w = w / var0
                        b2 = b * b
                        sc(
                            nm + str(lam) + agg + "nll",
                            -b2 @ w.T
                            + 2 * b @ (mu * w).T
                            - np.sum(mu**2 * w, axis=1)[None, :]
                            + np.log(w).sum(1)[None, :],
                        )
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "classvar_dev.csv", index=False)
print(
    d.groupby("geom")
    .mean(numeric_only=True)
    .T.sort_values("resid", ascending=False)
    .round(2)
)
