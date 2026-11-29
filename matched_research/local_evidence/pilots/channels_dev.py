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


def evaluate(a, b):
    vals = []
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            cc, yi = np.unique(y, return_inverse=True)
            p = np.zeros((len(cc), a.shape[1]), np.float32)
            np.add.at(p, yi, a[ids])
            vals.append(100 * np.mean(cc[(b @ norm(p).T).argmax(1)] == truth))
    return np.array(vals)


def getval(a, b, name):
    a = norm(a)
    b = norm(b)
    m = a.mean(0)
    df = a - np.concatenate([a[rr].mean(1) for rr in np.array_split(g, 50)])
    ev, B = np.linalg.eigh(df.T @ df / len(df))
    M = B * np.maximum(ev, ev.mean() * 1e-6) ** (-0.25)
    for geo, X, T in [("raw", a - m, b - m), ("local", (a - m) @ M, (b - m) @ M)]:
        scores = evaluate(norm(X), norm(T))
        rows.append(
            dict(
                name=name,
                geo=geo,
                avg=scores.mean(),
                **{"cell" + str(i): q for i, q in enumerate(scores)},
            )
        )


rows = []
for exponent in (0.5, 0.75, 1, 1.5, 2, 3):
    getval(z**exponent, v**exponent, "pow" + str(exponent))
for k in (32, 64, 128):

    def sparse(a):
        th = np.partition(a, -k, axis=1)[:, -k, None]
        return np.maximum(a - th, 0)

    getval(sparse(z), sparse(v), "top" + str(k))
mean = z.mean(0)
sd = z.std(0)
for c in (0.5, 1):
    getval(
        np.maximum(z - c * mean, 0), np.maximum(v - c * mean, 0), "meanrelu" + str(c)
    )
d = pd.DataFrame(rows)
d.to_csv(root / "channels_dev.csv", index=False)
print(d.pivot(index="name", columns="geo", values="avg").round(2))
