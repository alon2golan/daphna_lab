from pilot_io import OUTPUT, RUNS, INPUTS, GRAPH
import score as s
import numpy as np, json, pandas as pd

base = OUTPUT
inputs = INPUTS
x = np.load(inputs / "train_features.npy")
t = np.load(inputs / "test_features.npy")
truth = np.load(inputs / "test_targets.npy")
z = s.unit(x)
v = s.unit(t)
g = np.load(GRAPH)


def smooth(q):
    return np.concatenate([z[rows].mean(1) for rows in np.array_split(q, 50)])


zt = smooth(g["neighbors"])
vt = smooth(g["heldout"])
mu = z.mean(0)


def whiten(z, v, scatter, alpha):
    ev, V = np.linalg.eigh(scatter.astype(np.float64) / len(z))
    a = (V * np.maximum(ev, 1e-7) ** (-alpha)).astype(np.float32)
    return (z - mu) @ a, (v - mu) @ a


df = z - zt
mats = {
    "cos": (z, v),
    "root": (np.sqrt(x), np.sqrt(t)),
    "center": (z - mu, v - mu),
    "query_smooth": (z, vt),
    "smooth": (zt, vt),
    "blend_smooth": (z + zt, v + vt),
    "white": whiten(z, v, (z - mu).T @ (z - mu), 0.5),
    "partial_white": whiten(z, v, (z - mu).T @ (z - mu), 0.25),
    "residual_white": whiten(z, v, df.T @ df, 0.5),
    "partial_residual_white": whiten(z, v, df.T @ df, 0.25),
}
mats = {k: (s.unit(a), s.unit(b)) for k, (a, b) in mats.items()}
out = []
for cond in ["clean", "sym50", "asym40"]:
    run = RUNS / (cond + "_s71")
    for r in json.loads((run / "summary.json").read_text())["cells"][::2]:
        ids, y = s.verified_fit(run, r)
        _, cnt = np.unique(y, return_counts=True)
        row = dict(cond=cond, b=r["budget"])
        for k, (a, b) in mats.items():
            aa = a[ids]
            means = np.zeros((100, aa.shape[1]), np.float32)
            np.add.at(means, y, aa)
            means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-9)
            sim = b @ aa.T
            sim_mean = b @ means.T
            sim_mean[:, np.bincount(y, minlength=100) == 0] = -2
            row[k] = np.mean(y[sim.argmax(1)] == truth) * 100
            row[k + "_proto"] = np.mean(sim_mean.argmax(1) == truth) * 100
            # class cosine score standardized across classes, plus exemplar score
            rows = np.arange(len(b))
            classes = np.unique(y)
            maxes = np.stack([sim[:, y == cl].max(1) for cl in classes], axis=1)
            m = sim_mean[:, classes]
            n = (maxes - maxes.mean(1, keepdims=True)) / maxes.std(1, keepdims=True)
            m = (m - m.mean(1, keepdims=True)) / m.std(1, keepdims=True)
            row[k + "_mix"] = np.mean(classes[(m + n).argmax(1)] == truth) * 100
        out.append(row)
        print(cond, r["budget"], flush=True)
pd.DataFrame(out).to_csv(base / "explore.csv", index=False)
print(
    pd.DataFrame(out)
    .drop(columns=["b", "cond"])
    .mean()
    .sort_values(ascending=False)
    .round(2)
)
