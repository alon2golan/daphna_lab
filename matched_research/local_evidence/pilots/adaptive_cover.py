from pilot_io import OUTPUT, INPUTS, train_labels
import score as s
import numpy as np, pandas as pd

root = OUTPUT
inp = INPUTS
train = np.load(inp / "train_features.npy")
test = np.load(inp / "test_features.npy")
truth = np.load(inp / "test_targets.npy")
train_truth = train_labels()
z = s.unit(train)
v = s.unit(test)
n = len(z)
radius = np.load(root / "radius_graph.npz")
rp, ri = radius["indptr"], radius["idx"]
deg = np.diff(rp)
kbar = round(deg.mean())
if not (root / "top64.npz").exists():
    near = []
    for i in range(0, n, 256):
        sim = z[i : i + 256] @ z.T
        ind = np.argpartition(sim, -64, axis=1)[:, -64:]
        sim = np.take_along_axis(sim, ind, 1)
        near.append(np.take_along_axis(ind, np.argsort(-sim, axis=1), axis=1))
    np.savez_compressed(root / "top64.npz", idx=np.concatenate(near).astype(np.int32))
nbr = np.load(root / "top64.npz")["idx"]


def graph(mode, k):
    rr = []
    cc = []
    for i in range(n):
        rad = ri[rp[i] : rp[i + 1]]
        nn = nbr[i, :k]
        if mode == "fixed":
            c = rad
        elif mode == "floor":
            c = rad if len(rad) >= k else nn
        elif mode == "cap":
            c = rad if len(rad) < k else nn
        else:
            c = nn
        rr.append(np.full(len(c), i, dtype=np.int32))
        cc.append(c)
    target = np.concatenate(rr)
    source = np.concatenate(cc)
    ptr = np.r_[0, np.cumsum(np.bincount(source, minlength=n))]
    idx = target[np.argsort(source, kind="stable")]
    tptr = np.r_[0, np.cumsum(np.bincount(target, minlength=n))]
    return ptr, idx, tptr, source


out = []
for mode, k in [
    ("fixed", kbar),
    ("floor", 2),
    ("floor", 5),
    ("floor", 13),
    ("floor", kbar),
    ("cap", kbar),
    ("knn", kbar),
    ("knn", 13),
    ("knn", 40),
]:
    ptr, idx, tptr, src = graph(mode, k)
    val = np.diff(ptr).copy()
    seen = np.zeros(n, bool)
    keep = np.ones(n, bool)
    rng = np.random.RandomState(71)
    seq = []
    for i in range(2000):
        p = rng.choice(np.flatnonzero(keep & (val == val[keep].max())))
        seq.append(p)
        keep[p] = False
        nb = idx[ptr[p] : ptr[p + 1]]
        new = nb[~seen[nb]]
        seen[new] = True
        for j in new:
            val[src[tptr[j] : tptr[j + 1]]] -= 1
    seq = np.array(seq)
    for B in (100, 200, 400, 800, 1200, 1600, 2000):
        I = seq[:B]
        y = train_truth[I]
        pred = s.classify(v, z[I], y)
        out.append(
            dict(
                mode=mode,
                k=k,
                budget=B,
                nn=100 * np.mean(pred == truth),
                classes=len(np.unique(y)),
            )
        )
    print(mode, k, flush=True)
d = pd.DataFrame(out)
d.to_csv(root / "adaptive_cover.csv", index=False)
print(d.pivot(index="budget", columns=["mode", "k"], values="nn"))
