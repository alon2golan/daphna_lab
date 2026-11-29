# Estimate channel variance as a function of activation using unlabeled neighbor pairs.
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


def score(a, b):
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


def geo(a, b, name):
    a = norm(a)
    b = norm(b)
    m = a.mean(0)
    df = a - np.concatenate([a[rr].mean(1) for rr in np.array_split(g, 50)])
    for kind, R in [("local", df), ("global", a - m)]:
        ev, B = np.linalg.eigh(R.T @ R / len(R))
        M = B * np.maximum(ev, ev.mean() * 1e-6) ** (-0.25)
        vals = score(norm((a - m) @ M), norm((b - m) @ M))
        rows.append(
            dict(
                name=name,
                geo=kind,
                avg=vals.mean(),
                **{"cell" + str(i): q for i, q in enumerate(vals)},
            )
        )


rows = []
# Use rank-stratified partner sampling for development. Per-channel twelve positive-mass bins.
nb = 12
for mode, ng in [
    ("neighbor", g[:, 6]),
    ("random", np.random.default_rng(941).permutation(len(z))),
]:
    a = np.zeros_like(z)
    b = np.zeros_like(v)
    beta = []
    scale = []
    for j in range(z.shape[1]):
        p = z[:, j]
        q = p[ng]
        mid = (p + q) / 2
        dif = (p - q) ** 2
        pos = mid > 0
        edges = np.unique(np.quantile(mid[pos], np.arange(1, nb) / nb))
        ix = np.searchsorted(edges, mid[pos])
        n = np.bincount(ix)
        means = np.bincount(ix, weights=mid[pos]) / n
        var = np.bincount(ix, weights=dif[pos]) / n
        # Piecewise-linear integral of inverse SD, with a finite first-bin slope.
        knots = np.r_[0, means]
        deriv = 1 / np.sqrt(np.maximum(var, var.mean() * 1e-4))
        dr = np.r_[deriv[0], deriv]
        h = np.r_[0, np.cumsum(np.diff(knots) * (dr[1:] + dr[:-1]) / 2)]

        def warp(val):
            return np.interp(val, knots, h) + np.maximum(val - knots[-1], 0) * dr[-1]

        a[:, j] = warp(p)
        b[:, j] = warp(v[:, j])
        exponent = np.polyfit(np.log(means), np.log(np.maximum(var, 1e-12)), 1)[0]
        beta.append(np.clip(1 - exponent / 2, 0.05, 1))
        scale.append(p[p > 0].mean())
    ratio = np.asarray(scale)
    beta = np.asarray(beta)
    print(mode, np.quantile(beta, [0, 0.25, 0.5, 0.75, 1]), flush=True)
    geo(a, b, "integral_" + mode)
    geo((z / ratio) ** beta, (v / ratio) ** beta, "power_fit_" + mode)
    # partial rather than complete variance stabilization, retains some magnitude information
    geo(
        (z / ratio) ** ((1 + beta) / 2),
        (v / ratio) ** ((1 + beta) / 2),
        "half_power_" + mode,
    )
for pw in (0.5, 0.75, 1):
    geo(z**pw, v**pw, "fixed" + str(pw))
d = pd.DataFrame(rows)
d.to_csv(root / "variance_dev.csv", index=False)
print(d.pivot(index="name", columns="geo", values="avg").round(2))
