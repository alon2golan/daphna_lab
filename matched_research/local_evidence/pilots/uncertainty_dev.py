import json
from pilot_io import OUTPUT, RUNS, INPUTS, GRAPH
import score as s, prototypes
import numpy as np, pandas as pd

root = OUTPUT
inp = INPUTS
train = np.load(inp / "train_features.npy")
test = np.load(inp / "test_features.npy")
truth = np.load(inp / "test_targets.npy")
g = np.load(GRAPH)["neighbors"]
banks = prototypes.feature_banks(train, test, g)
rows = []
for key in ["simple", "local"]:
    a, b = banks[key]
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            cc, yi = np.unique(y, return_inverse=True)
            Y = np.eye(len(cc), dtype=np.float32)[yi]
            N = Y.sum(0)
            p = (Y.T @ a[ids]) / N[:, None]
            n2 = (p * p).sum(1)
            score = b @ p.T
            pool = (N * (1 - n2)).sum() / np.maximum((N - 1).sum(), 1)
            adj = (N * (1 - n2) + pool) / N
            row = dict(geom=key, cond=cond, budget=ep["budget"])

            def acc(k, q):
                row[k] = 100 * np.mean(cc[q.argmax(1)] == truth)

            acc("euclidean", 2 * score - n2)
            acc("angular", score / np.sqrt(n2))
            for name, var in [("emp", adj), ("pooled", pool), ("self", 1)]:
                for weight in (0.5, 1):
                    corrected = n2 - weight * var / N
                    acc(name + str(weight), 2 * score - corrected)
                    acc(
                        name + str(weight) + "cos",
                        score / np.sqrt(np.maximum(corrected, 0.1)),
                    )
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "uncertainty_dev.csv", index=False)
print(d.groupby("geom").mean(numeric_only=True).T.round(2))
