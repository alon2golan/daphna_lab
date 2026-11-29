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
sim = np.concatenate(
    [
        np.einsum("ij,ij->i", z[rows[i : i + 8192]], z[idx[i : i + 8192]])
        for i in range(0, len(idx), 8192)
    ]
)
dist = np.sqrt(np.maximum(0, 2 - 2 * sim)) / 0.65
out = []
for mode, q in [
    ("base", 1),
    ("once", 0.9),
    ("slide", 0.5),
    ("slide", 0.8),
    ("slide", 0.9),
    ("slide", 0.95),
    ("twice", 0.25),
    ("twice", 0.5),
    ("decay", 0.25),
    ("decay", 0.5),
    ("radial", 0.5),
    ("radial", 1),
    ("paired", 0.5),
]:
    # Between rounds only certified votes are kept. Inside each batch select as usual.
    seq = []
    eligible = np.ones(n, bool)
    rng = np.random.RandomState(71)
    for ep in range(20):
        demand = np.ones(n)
        hits = np.zeros(n, int)
        for i in seq:
            ss = slice(ptr[i], ptr[i + 1])
            t = idx[ss]
            if mode == "slide":
                demand[t[dist[ss] <= q]] = 0
            elif mode == "once":
                demand[t] = np.minimum(demand[t], np.where(dist[ss] > q, 0.5, 0))
            elif mode in ["twice", "decay"]:
                hits[t] += 1
            elif mode == "radial":
                demand[t] *= np.minimum(1, dist[ss] ** (1 / q))
            elif mode == "paired":
                hits[t] += 1
                demand[t[dist[ss] <= q]] = 0
            else:
                demand[t] = 0
        if mode == "twice":
            demand = np.where(hits == 0, 1, np.where(hits == 1, q, 0))
        if mode == "decay":
            demand = q**hits
        if mode == "paired":
            demand[hits >= 2] = 0
        val = np.bincount(rows, weights=demand[idx], minlength=n)
        for i in range(100):
            p = rng.choice(
                np.flatnonzero(eligible & (np.abs(val - val[eligible].max()) < 1e-8))
            )
            seq.append(p)
            eligible[p] = False
            t = idx[ptr[p] : ptr[p + 1]]
            new = t[demand[t] > 0]
            for j in new:
                val[idx[ptr[j] : ptr[j + 1]]] -= demand[j]
            demand[new] = 0
        if len(seq) in (100, 200, 400, 800, 1200, 1600, 2000):
            I = np.array(seq)
            y = oracle[I]
            cc, iv = np.unique(y, return_inverse=True)
            P = s.unit(np.eye(len(cc), dtype=np.float32)[iv].T @ a[I])
            out.append(
                dict(
                    mode=mode,
                    q=q,
                    budget=len(I),
                    nn=100 * np.mean(s.classify(v, z[I], y) == truth),
                    proto=100 * np.mean(cc[(b @ P.T).argmax(1)] == truth),
                )
            )
    print(mode, q, flush=True)
d = pd.DataFrame(out)
d.to_csv(root / "soft_cover.csv", index=False)
print(d.pivot(index="budget", columns=["mode", "q"], values="proto").round(2))
print(d.pivot(index="budget", columns=["mode", "q"], values="nn").round(2))
