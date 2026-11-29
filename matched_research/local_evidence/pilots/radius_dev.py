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
rr = np.linalg.norm(train, axis=1)
localr = rr[g].mean(1)
freq = np.log1p(np.bincount(g.ravel(), minlength=len(z)))


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


rows = []
for key, pow in [("raw", 1), ("root", 0.75)]:
    a = norm(z**pow)
    b = norm(v**pow)
    m = a.mean(0)
    df = a - np.concatenate([a[q].mean(1) for q in np.array_split(g, 50)])
    ev, Q = np.linalg.eigh(df.T @ df / len(z))
    M = Q * ev ** (-0.25)
    a = norm((a - m) @ M)
    b = norm((b - m) @ M)
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            cc, yi = np.unique(y, return_inverse=True)
            Y = np.eye(len(cc), dtype=np.float32)[yi]
            X = a[ids]
            row = dict(key=key, c=cond, b=ep["budget"])
            for name, w in [
                ("unit", np.ones(len(y))),
                ("norm", rr[ids]),
                ("invnorm", 1 / rr[ids]),
                ("local", localr[ids]),
                ("relative", rr[ids] / localr[ids]),
                ("invrelative", localr[ids] / rr[ids]),
                ("hub", 1 + freq[ids]),
                ("invhub", 1 / (1 + freq[ids])),
            ]:
                for pw in (0.5, 1):
                    P = norm((Y.T * (w**pw)) @ X)
                    row[name + str(pw)] = (
                        np.mean(cc[(b @ P.T).argmax(1)] == truth) * 100
                    )
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "radius_dev.csv", index=False)
print(
    d.groupby("key")
    .mean(numeric_only=True)
    .T.sort_values("root", ascending=False)
    .round(2)
)
