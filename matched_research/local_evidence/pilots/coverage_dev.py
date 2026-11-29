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
gfile = root / "radius_graph.npz"
if not gfile.exists():
    rows = []
    inds = []
    for start in range(0, len(z), 256):
        A = z[start : start + 256] @ z.T
        rr, cc = np.nonzero(A > 1 - 0.65**2 / 2)
        rows.extend(np.bincount(rr, minlength=len(A)))
        inds.append(cc.astype(np.int32))
    np.savez_compressed(
        gfile, indptr=np.r_[0, np.cumsum(rows)], idx=np.concatenate(inds)
    )
g = np.load(gfile)
ptr, idx = g["indptr"], g["idx"]
d = np.diff(ptr)
print("edges", len(idx), "degrees", np.quantile(d, [0, 0.5, 0.9, 0.99, 1]), flush=True)


def order(exponent, seed):
    weights = d.astype(float) ** exponent
    val = np.add.reduceat(weights[idx], ptr[:-1])
    seen = np.zeros(len(z), bool)
    keep = np.ones(len(z), bool)
    rng = np.random.RandomState(seed)
    seq = []
    for t in range(2000):
        maxval = val[keep].max()
        i = rng.choice(np.flatnonzero(keep & (np.abs(val - maxval) < 1e-8)))
        seq.append(i)
        keep[i] = False
        neighbors = idx[ptr[i] : ptr[i + 1]]
        new = neighbors[~seen[neighbors]]
        seen[new] = True
        for j in new:
            val[idx[ptr[j] : ptr[j + 1]]] -= weights[j]
    return np.array(seq)


out = []
for power in (-1, -0.5, 0, 0.5, 1, 2):
    for seed in [71]:
        ids = order(power, seed)
        for budget in (100, 200, 400, 800, 1200, 1600, 2000):
            I = ids[:budget]
            y = train_truth[I]
            pred = s.classify(v, z[I], y)
            out.append(
                dict(
                    power=power,
                    seed=seed,
                    budget=budget,
                    nn=100 * np.mean(pred == truth),
                    mean_degree=d[I].mean(),
                    classes=len(np.unique(y)),
                )
            )
    print(power, flush=True)
f = pd.DataFrame(out)
f.to_csv(root / "coverage_dev.csv", index=False)
print(f.pivot(index="budget", columns="power", values="nn").round(2))
