from pilot_io import OUTPUT, INPUTS, train_labels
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
a = s.unit(z - z.mean(0))
b = s.unit(v - z.mean(0))
graph = np.load(root / "radius_graph.npz")
ptr, idx = graph["indptr"], graph["idx"]
d = np.diff(ptr)
n = len(z)
rr = np.repeat(np.arange(n), d)


def weights(mode, seq):
    if not seq or mode == "base":
        return np.ones(n)
    X = a[seq]
    ev, V = np.linalg.eigh(X.T @ X)
    ev = np.maximum(ev, 0)
    h = (a @ V) ** 2
    if mode == "leverage":
        return h @ (1 / (1 + ev))
    if mode == "local-leverage":
        return h @ (1 / (0.1 + ev))
    if mode == "inverse":
        return 1 / (h @ (1 / (1 + ev)))
    if mode == "aid":
        return h @ (ev / (1 + ev) ** 2)
    if mode == "trace":
        A = V / (1 + ev)
        eig2, Q = np.linalg.eigh(A.T @ (a.T @ a) @ A)
        return ((a @ (V @ Q)) ** 2) @ eig2
    if mode == "shock":
        # Expected squared change in linear prediction if a label is purchased in the target's neighborhood.
        cc, yi = np.unique(oracle[seq], return_inverse=True)
        P = s.unit(np.eye(len(cc), dtype=np.float32)[yi].T @ X)
        sim = a @ P.T
        sim = np.exp(10 * (sim - sim.max(1, keepdims=True)))
        sim /= sim.sum(1, keepdims=True)
        return (h @ (1 / (1 + ev))) * (1 - (sim * sim).sum(1))
    raise ValueError(mode)


out = []
for mode in ["base", "leverage", "local-leverage", "inverse", "aid", "trace", "shock"]:
    seen = np.zeros(n, bool)
    keep = np.ones(n, bool)
    seq = []
    rng = np.random.RandomState(71)
    for ep in range(20):
        w = weights(mode, seq)
        w[seen] = 0
        val = np.bincount(rr, weights=w[idx], minlength=n)
        for i in range(100):
            p = rng.choice(
                np.flatnonzero(keep & (np.abs(val - val[keep].max()) < 1e-8))
            )
            seq.append(p)
            keep[p] = False
            nb = idx[ptr[p] : ptr[p + 1]]
            new = nb[~seen[nb]]
            seen[new] = True
            for j in new:
                val[idx[ptr[j] : ptr[j + 1]]] -= w[j]
        if len(seq) in (100, 200, 400, 800, 1200, 1600, 2000):
            I = np.array(seq)
            y = oracle[I]
            cc, iv = np.unique(y, return_inverse=True)
            Y = np.eye(len(cc), dtype=np.float32)[iv]
            P = s.unit(Y.T @ a[I])
            X = a[I]
            W = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ Y)
            out.append(
                dict(
                    mode=mode,
                    budget=len(I),
                    nn=100 * np.mean(s.classify(v, z[I], y) == truth),
                    proto=100 * np.mean(cc[(b @ P.T).argmax(1)] == truth),
                    ridge=100 * np.mean(cc[(b @ W).argmax(1)] == truth),
                )
            )
    print(mode, flush=True)
d = pd.DataFrame(out)
d.to_csv(root / "leverage_cover.csv", index=False)
print(d[d.budget >= 400].groupby("mode").mean(numeric_only=True).round(2))
