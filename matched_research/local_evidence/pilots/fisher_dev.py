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
m = z.mean(0)
g = np.load(GRAPH)["neighbors"]
df = z - np.concatenate([z[rr].mean(1) for rr in np.array_split(g, 50)])
e, B = np.linalg.eigh(df.T @ df / len(z))
M = B * e ** (-0.25)
norm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
rows = []
for geom, (a, b) in {
    "simple": (s.unit(train - train.mean(0)), s.unit(test - train.mean(0))),
    "resid": (s.unit((z - m) @ M), s.unit((v - m) @ M)),
}.items():
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, ep)
            Z = a[ids]
            cc, yy = np.unique(y, return_inverse=True)
            Y = np.eye(len(cc), dtype=np.float32)[yy]
            N = Y.sum(0)
            P = norm(Y.T @ Z)
            row = dict(geom=geom, c=cond, b=ep["budget"])

            def score(k, logits):
                row[k] = np.mean(cc[logits.argmax(1)] == truth) * 100

            score("proto", b @ P.T)
            # Estimate local class-conditional shape with shrinkage to global. Use shared covariance across classes.
            D = Z - (Y.T @ Z / N[:, None])[yy]
            for what, E in [("within", D), ("all", Z)]:
                ev, V = np.linalg.eigh(E.T @ E / len(Z) * Z.shape[1])
                ev = np.maximum(ev, 0)
                u = b @ V
                h = P @ V
                for lam in (0.1, 0.5, 1, 2, 5):
                    sw = 1 / (lam + ev)
                    h1 = h * np.sqrt(sw)
                    proj = (u * np.sqrt(sw)) @ norm(h1).T
                    score(what + str(lam), proj)
            # Penalize a missing rival margin when the two closest class prototypes overlap.
            pc = P @ P.T
            tscore = b @ P.T
            for alp in (0.25, 0.5, 1, 2):
                eig, Q = np.linalg.eigh(pc)
                U = Q @ np.diag((alp + eig) ** (-0.5)) @ Q.T
                R = U @ P
                score("dual" + str(alp), b @ norm(R).T)
            rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "fisher_dev.csv", index=False)
print(
    d.groupby("geom")
    .mean(numeric_only=True)
    .T.sort_values("simple", ascending=False)
    .round(2)
)
