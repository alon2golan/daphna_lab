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
n = len(z)
gr = np.load(root / "radius_graph.npz")
ptr, idx = gr["indptr"], gr["idx"]
d = np.diff(ptr)
rows = np.repeat(np.arange(n), d)
out = []
for mode in (
    "base",
    "fraction",
    "sqrt",
    "majority",
    "twohop",
    "double",
    "inverse",
    "adaptive",
    "area",
    "area2",
):
    seq = []
    eligible = np.ones(n, bool)
    rng = np.random.RandomState(71)
    for ep in range(20):
        covered = np.zeros(n, bool)
        for i in seq:
            covered[idx[ptr[i] : ptr[i + 1]]] = True
        frac = np.add.reduceat((~covered)[idx].astype(np.float64), ptr[:-1]) / d
        if mode == "base":
            w = np.ones(n)
        elif mode == "fraction":
            w = frac
        elif mode == "sqrt":
            w = np.sqrt(frac)
        elif mode == "majority":
            w = 0.05 + 0.95 * (frac >= 0.5)
        elif mode == "twohop":
            w = 0.05 + 0.95 * (frac == 1)
        elif mode == "double":
            w = frac**2
        elif mode == "inverse":
            w = 2 - frac
        elif mode == "adaptive":
            w = 1 / np.maximum(0.1, frac)
        elif mode == "area":
            w = frac * d
        else:
            w = frac * np.sqrt(d)
        w[covered] = 0
        val = np.bincount(rows, weights=w[idx], minlength=n)
        for j in range(100):
            p = rng.choice(
                np.flatnonzero(eligible & (np.abs(val - val[eligible].max()) < 1e-8))
            )
            seq.append(p)
            eligible[p] = False
            nb = idx[ptr[p] : ptr[p + 1]]
            new = nb[w[nb] > 0]
            for u in new:
                val[idx[ptr[u] : ptr[u + 1]]] -= w[u]
            w[new] = 0
        if len(seq) in (100, 200, 400, 800, 1200, 1600, 2000):
            I = np.array(seq)
            y = oracle[I]
            cc, iv = np.unique(y, return_inverse=True)
            P = s.unit(np.eye(len(cc), dtype=np.float32)[iv].T @ a[I])
            out.append(
                dict(
                    mode=mode,
                    budget=len(I),
                    nn=100 * np.mean(s.classify(v, z[I], y) == truth),
                    proto=100 * np.mean(cc[(b @ P.T).argmax(1)] == truth),
                )
            )
    print(mode, flush=True)
d = pd.DataFrame(out)
d.to_csv(root / "outer_cover.csv", index=False)
print(d.pivot(index="budget", columns="mode", values="proto").round(2))
print(d.pivot(index="budget", columns="mode", values="nn").round(2))
