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
a = s.unit((z - m) @ M)
b = s.unit((v - m) @ M)


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


rows = []
for cond in ["clean", "sym30", "sym50", "asym30", "asym40", "asym50"]:
    run = RUNS / (cond + "_s71")
    for ep in json.loads((run / "summary.json").read_text())["cells"][::2]:
        with np.load(run / "fits" / f"{ep['budget']:05}" / "fit_inputs.npz") as f:
            ids, y, k = [
                f[n] for n in ("acquired_indices", "observed_labels", "base_keep")
            ]
        X = a[ids]
        N = len(y)
        Y = np.eye(100, dtype=np.float32)[y]
        row = dict(cond=cond, b=ep["budget"])
        I = np.eye(100, dtype=np.float32)
        r = np.arange(N)
        for name, level, joint in [
            ("unstructured", 0.5, 0),
            ("sparse", 0.5, 1),
            ("aum_transition", 0.5, 2),
        ]:
            R = Y.copy()
            mass = np.where(k, 1.0, level).astype(np.float32)
            R *= mass[:, None]
            sim = np.maximum(X @ X.T, 0)
            np.fill_diagonal(sim, 0)
            for step in range(4):
                sums = R.T @ X
                dot = X @ sums.T
                # Leave this observation's entire posterior out of every estimated prototype.
                pref = (dot - R) / np.sqrt(
                    np.maximum((sums * sums).sum(1)[None, :] - 2 * dot * R + R**2, 1e-7)
                )
                prior = R.sum(0)
                pref[:, prior < 0.01] = -1
                prop = np.exp((pref - pref.max(1, keepdims=True)) * 14)
                prop /= prop.sum(1, keepdims=True)
                prior_same = 0.85 if name == "unstructured" else 0.5

                def posterior(sel, diag):
                    C = prop[sel].T @ Y[sel]
                    np.fill_diagonal(C, 0)
                    if joint == 0:
                        C = np.ones_like(C) - I
                    else:
                        C = (C + 0.05) * (1 - I)
                    C = (
                        C / np.maximum(C.sum(1, keepdims=True), 1e-9) * (1 - diag)
                        + diag * I
                    )
                    pr = prop[sel] * C[:, y[sel]].T
                    return pr / np.maximum(pr.sum(1, keepdims=True), 1e-10)

                if joint == 2:
                    R[k] = posterior(k, 0.85)
                    R[~k] = posterior(~k, 0.35)
                else:
                    R[:] = posterior(np.ones(N, bool), prior_same)
                R = R * mass[:, None]
                p = norm(R.T @ X)
                ss = b @ p.T
                ss[:, R.sum(0) < 0.01] = -np.inf
                row[name + str(step + 1)] = (ss.argmax(1) == truth).mean() * 100
        rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(root / "noise_em.csv", index=False)
print(d.groupby("cond").mean(numeric_only=True).T.round(2))
