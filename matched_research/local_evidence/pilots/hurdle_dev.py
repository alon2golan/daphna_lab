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


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def warp(a, b):
    a = norm(a)
    b = norm(b)
    m = a.mean(0)
    df = a - np.concatenate([a[q].mean(1) for q in np.array_split(g, 50)])
    e, Q = np.linalg.eigh(df.T @ df / len(a))
    M = Q * np.maximum(e, e.mean() * 1e-6) ** (-0.25)
    return norm((a - m) @ M), norm((b - m) @ M)


a, b = warp(z**0.75, v**0.75)
rows = []


def std(a):
    return (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-9)


for cutoff in (0, 0.5, 1):
    tau = z.mean(0) * cutoff
    on = (z > tau).astype(np.float32)
    ob = (v > tau).astype(np.float32)
    p0 = np.clip(on.mean(0), 1e-5, 1 - 1e-5)
    pa, pb = warp(on, ob)
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            cc, yi = np.unique(y, return_inverse=True)
            Y = np.eye(len(cc), dtype=np.float32)[yi]
            N = Y.sum(0)[:, None]
            P = norm(Y.T @ a[ids])
            base = b @ P.T
            row = dict(cutoff=cutoff, c=cond, b=ep["budget"])

            def acc(k, xx):
                row[k] = 100 * np.mean(cc[xx.argmax(1)] == truth)

            acc("proto", base)
            binary = pb @ norm(Y.T @ pa[ids]).T
            acc("bin", binary)
            acc("mixbin", std(base) + std(binary))
            acc("smallbin", 2 * std(base) + std(binary))
            for n0 in (2, 8, 32):
                rate = (Y.T @ on[ids] + n0 * p0) / (N + n0)
                rate = np.clip(rate, 1e-6, 1 - 1e-6)
                sc = (
                    ob @ (np.log(rate) - np.log1p(-rate)).T
                    + np.log1p(-rate).sum(1)[None, :]
                )
                acc("ber" + str(n0), sc)
                acc("mix" + str(n0), std(base) + std(sc))
                acc("small" + str(n0), 2 * std(base) + std(sc))
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "hurdle_dev.csv", index=False)
print(d.groupby("cutoff").mean(numeric_only=True).T.round(2))
