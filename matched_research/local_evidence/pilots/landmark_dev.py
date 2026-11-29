import json
from pilot_io import OUTPUT, RUNS, INPUTS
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
z = s.unit(z - m)
v = s.unit(v - m)
rng = np.random.default_rng(443)
inds = rng.choice(len(z), 512, replace=False)
start = z[inds]


def centroids(z, P):
    ids = np.concatenate([(x @ P.T).argmax(1) for x in np.array_split(z, 8)])
    ids_ord = np.argsort(ids)
    unique, first = np.unique(ids[ids_ord], return_index=True)
    C = P.copy()
    C[unique] = s.unit(np.add.reduceat(z[ids_ord], first, axis=0))
    return C


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def evaluate(a, b):
    res = []
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            cc, idx = np.unique(y, return_inverse=True)
            p = np.zeros((len(cc), a.shape[1]), np.float32)
            np.add.at(p, idx, a[ids])
            q = cc[(b @ norm(p).T).argmax(1)]
            res.append(np.mean(q == truth) * 100)
    return np.array(res)


rows = []
P = start.copy()
for step in range(11):
    if step in (0, 3, 10):
        A = z @ P.T
        B = v @ P.T
        for name, pw in [
            ("pos", 1),
            ("pos2", 2),
            ("pos3", 3),
            ("pos4", 4),
            ("znorm", 1),
            ("soft", 0),
            ("resid", 0),
        ]:
            if name == "znorm":
                mu = A.mean(0)
                std = A.std(0)
                a = np.maximum((A - mu) / std, 0)
                b = np.maximum((B - mu) / std, 0)
            elif name == "soft":
                a = np.exp((A - A.max(1, keepdims=True)) * 12)
                b = np.exp((B - B.max(1, keepdims=True)) * 12)
            elif (
                name == "resid"
            ):  # pooled residual to prototypes, projected via relative cosine
                a = np.maximum(A - A.mean(1, keepdims=True), 0)
                b = np.maximum(B - B.mean(1, keepdims=True), 0)
            else:
                a = np.maximum(A, 0) ** pw
                b = np.maximum(B, 0) ** pw
            mu = a.mean(0)
            a = norm(a - mu)
            b = norm(b - mu)
            sc = evaluate(a, b)
            rows.append(
                dict(
                    step=step,
                    name=name,
                    mean=sc.mean(),
                    **{"cell" + str(i): v for i, v in enumerate(sc)},
                )
            )
        print(step, flush=True)
    if step < 10:
        P = centroids(z, P)
d = pd.DataFrame(rows)
d.to_csv(root / "landmark_dev.csv", index=False)
print(d.pivot(index="name", columns="step", values="mean").round(2))
