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
Btest = s.unit(v - z.mean(0))
graph = np.load(root / "radius_graph.npz")
ptr, idx = graph["indptr"], graph["idx"]
d = np.diff(ptr)
n = len(z)
rr = np.repeat(np.arange(n), d)


def weight(mode, seq):
    if not seq or mode == "base":
        return np.ones(n)
    labels = oracle[seq]
    cc, yi, count = np.unique(labels, return_counts=True, return_inverse=True)
    Y = np.eye(len(cc), dtype=np.float32)[yi]
    proto = s.unit(Y.T @ a[seq])
    sim = a @ proto.T
    owner = sim.argmax(1)
    assigned = np.bincount(owner, minlength=len(cc))
    if mode.startswith("var"):
        return (1 + count[owner]) ** -float(mode[3:])
    if mode.startswith("mass"):
        return ((1 + assigned[owner]) / (1 + count[owner])) ** float(mode[4:])
    if mode.startswith("learn"):
        return 1 + np.minimum(np.median(count) / count[owner], 4)
    if mode.startswith("front"):
        top = np.partition(sim, -2, axis=1)[:, -2:]
        return 1 + np.exp(-10 * (top[:, 1] - top[:, 0]))
    if mode == "side":
        variance = np.maximum(1 - ((Y.T @ a[seq] / count[:, None]) ** 2).sum(1), 0.3)
        return np.sqrt(variance[owner] / (1 + count[owner]))
    raise ValueError(mode)


out = []
for mode in [
    "base",
    "var0.5",
    "var1",
    "var2",
    "mass0.5",
    "mass1",
    "learn",
    "front",
    "side",
]:
    seen = np.zeros(n, bool)
    keep = np.ones(n, bool)
    seq = []
    rng = np.random.RandomState(71)
    for ep in range(20):
        w = weight(mode, seq)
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
        B = len(seq)
        if B in (100, 200, 400, 800, 1200, 1600, 2000):
            I = np.array(seq)
            y = oracle[I]
            pred = s.classify(v, z[I], y)
            cc, iv = np.unique(y, return_inverse=True)
            P = s.unit(np.eye(len(cc), dtype=np.float32)[iv].T @ a[I])
            pc = cc[(Btest @ P.T).argmax(1)]
            out.append(
                dict(
                    mode=mode,
                    budget=B,
                    nn=100 * np.mean(pred == truth),
                    proto=100 * np.mean(pc == truth),
                    classes=len(cc),
                )
            )
    print(mode, flush=True)
d = pd.DataFrame(out)
d.to_csv(root / "balanced_cover.csv", index=False)
print(d.pivot(index="budget", columns="mode", values="nn"))
print(d.pivot(index="budget", columns="mode", values="proto"))
