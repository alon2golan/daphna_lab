import json
from pilot_io import OUTPUT, RUNS, INPUTS, GRAPH
import score as s, prototypes
import numpy as np, pandas as pd

root = OUTPUT
inp = INPUTS
train = np.load(inp / "train_features.npy")
test = np.load(inp / "test_features.npy")
truth = np.load(inp / "test_targets.npy")
graph = np.load(GRAPH)
g, T = graph["neighbors"], graph["heldout"]


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def probability(z, t):
    z = (z - z.max(1, keepdims=True)) / t
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def propagate(b):
    for _ in range(5):
        b = np.concatenate([b[q].sum(1) for q in np.array_split(g, 32)])
    return np.concatenate([b[q].sum(1) for q in np.array_split(T, 8)])


a, b = prototypes.feature_banks(train, test, g)["local"]
rows = []
for cond in ["clean", "sym50", "asym40"]:
    run = RUNS / (cond + "_s71")
    for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
        ids, y = s.verified_fit(run, ep)
        cc, yi = np.unique(y, return_inverse=True)
        X = a[ids]
        Y = np.eye(len(cc), dtype=np.float32)[yi]
        P = Y.T @ X
        ss = X @ P.T
        loo = ss / np.maximum(np.linalg.norm(P, axis=1), 1e-9)
        loo[np.arange(len(y)), yi] = np.sum(X * norm(P[yi] - X), axis=1)
        pred = b @ norm(P).T
        row = dict(cond=cond, b=ep["budget"])

        def sc(k, v):
            row[k] = np.mean(cc[v.argmax(1)] == truth) * 100

        sc("proto", pred)
        src = np.zeros((len(a), len(cc)), np.float32)
        src[ids] = Y
        votes = propagate(src)
        mass = votes.sum(1, keepdims=True)
        sc("graph", votes)
        for tau in (0.04, 0.08):
            prior = probability(pred, tau)
            fitted = probability(X @ norm(P).T, tau)
            cross = probability(loo, tau)
            for name, confidence in [
                ("stock", fitted),
                ("loo", cross),
                ("mix", np.zeros_like(cross)),
            ]:
                src[ids] = Y - confidence
                adj = propagate(src) / np.maximum(mass, 1)
                for factor in (0.25, 0.5, 1):
                    sc(name + str((tau, factor)), prior + factor * adj)
            for weight in (0.25, 0.5, 1):
                sc(
                    "logmix" + str((tau, weight)),
                    np.log(prior + 1e-9)
                    + weight * np.log((100 * votes / np.maximum(mass, 1)) + 1),
                )
        rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "residual_dev.csv", index=False)
print(d.drop(columns=["cond", "b"]).mean().sort_values(ascending=False).round(2))
