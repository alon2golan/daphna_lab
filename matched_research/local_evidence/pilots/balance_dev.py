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
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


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
            cc, idx = np.unique(y, return_inverse=True)
            S = np.eye(len(cc), dtype=np.float32)[idx].T @ Z
            P = norm(S)
            tr = a @ P.T
            te = b @ P.T
            row = dict(geom=geom, cond=cond, b=ep["budget"])

            def sc(k, mat):
                row[k] = np.mean(cc[mat.argmax(1)] == truth) * 100

            sc("raw", te)

            def margins(l):
                rr = np.arange(len(l))
                top = l.argmax(1)
                first = l[rr, top]
                l = l.copy()
                l[rr, top] = -np.inf
                second = l.max(1)
                l -= first[:, None]
                l[rr, top] = first - second
                return l

            for name, tt, vv in [
                ("score", tr, te),
                ("margin", margins(tr), margins(te)),
            ]:
                for quant in (0.95, 0.98, 0.99):
                    q = np.quantile(tt, quant, axis=0)
                    sc(name + str(quant), vv - q)
                    sc(name + str(quant) + "half", vv - 0.5 * q)
            for tau in (0.04, 0.08):
                q = np.exp((tr - tr.max(1, keepdims=True)) / tau)
                bias = np.ones(len(cc))
                for _ in range(20):
                    prob = q * bias
                    prob /= prob.sum(1, keepdims=True)
                    bias /= prob.sum(0) / len(tr) * len(cc)
                    bias /= bias.mean()
                sc("prior" + str(tau), te + tau * np.log(bias))
                P1 = norm(prob.T @ a)
                sc("EM" + str(tau), b @ P1.T)
                sc("EMblend" + str(tau), b @ norm(P1 + P).T)
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "balance_dev.csv", index=False)
print(
    d.groupby("geom")
    .mean(numeric_only=True)
    .T.sort_values("simple", ascending=False)
    .round(2)
)
