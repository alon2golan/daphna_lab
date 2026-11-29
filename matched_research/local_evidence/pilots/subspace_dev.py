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
M = B * e ** (-0.25)


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


rows = []
for geom, (a, b) in {
    "center": (s.unit(z - m), s.unit(v - m)),
    "resid": (s.unit((z - m) @ M), s.unit((v - m) @ M)),
}.items():
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            X = a[ids]
            cc, yi = np.unique(y, return_inverse=True)
            Y = np.eye(len(cc), dtype=np.float32)[yi]
            n = Y.sum(0)[:, None]
            mu = norm(Y.T @ X)
            sim = b @ X.T
            proto = b @ mu.T
            row = dict(geom=geom, cond=cond, b=ep["budget"])

            def sc(k, v):
                row[k] = np.mean(cc[v.argmax(1)] == truth) * 100

            sc("proto", proto)
            for lm in (0.1, 1):
                orth = np.zeros_like(proto)
                R = np.zeros_like(proto)
                for i, c in enumerate(cc):
                    xx = X[y == c]
                    p = mu[i]
                    xx = xx - (xx @ p)[:, None] * p
                    sv, Q = np.linalg.eigh(xx @ xx.T)
                    h = (b @ xx.T) @ Q
                    orth[:, i] = (h * h / (lm + sv)).sum(1)
                    raw = X[y == c]
                    ss = sim[:, y == c]
                    eig, VV = np.linalg.eigh(raw @ raw.T)
                    H = ss @ VV
                    R[:, i] = (H * H / (lm + eig)).sum(1)
                sc("span" + str(lm), R)
                sc("span_mix" + str(lm), proto + R)
                for mix in (0.5, 1, 2):
                    sc("dev" + str((lm, mix)), proto + mix * orth)
                    sc("adapt" + str((lm, mix)), proto + mix * orth / np.sqrt(n.T))
                # Collaborative linear coefficients, allowing competing classes to explain shared directions.
                ev, V = np.linalg.eigh(X.T @ X)
                coef = (b @ V / (ev + lm)) @ (X @ V).T
                sc("ridge" + str(lm), coef @ Y)
                sc("ridge_bal" + str(lm), (coef @ Y) / np.sqrt(n.T))
                P1 = norm((Y.T @ X @ V) / (ev + lm) @ V.T)
                sc("ridge_cos" + str(lm), b @ P1.T)
                positive = np.maximum(coef, 0)
                sc("pos" + str(lm), (positive @ Y) / np.sqrt(n.T))
                rr = np.zeros_like(proto)
                for i, c in enumerate(cc):
                    XX = X[y == c]
                    co = coef[:, y == c]
                    rr[:, i] = 2 * np.sum(sim[:, y == c] * co, axis=1) - np.sum(
                        (co @ (XX @ XX.T)) * co, axis=1
                    )
                sc("crc" + str(lm), rr)
                sc("crc_bal" + str(lm), rr / np.sqrt(n.T))
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "subspace_dev.csv", index=False)
print(
    d.groupby("geom")
    .mean(numeric_only=True)
    .T.sort_values("resid", ascending=False)
    .round(2)
)
