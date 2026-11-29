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
m = z.mean(0)
df = z - np.concatenate(
    [z[rows].mean(1) for rows in np.array_split(g["neighbors"], 50)]
)
ev, V = np.linalg.eigh(df.T @ df / len(z))
a = (V * ev ** (-0.25)).astype(np.float32)
out = []


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


for geom, (tr, te) in {
    "simple": (s.unit(x - x.mean(0)), s.unit(t - x.mean(0))),
    "resid": (s.unit((z - m) @ a), s.unit((v - m) @ a)),
}.items():
    for cond in ["clean", "sym50", "asym40"]:
        run = RUNS / (cond + "_s71")
        for r in json.loads((run / "summary.json").read_text())["cells"][::2]:
            ids, y = s.verified_fit(run, r)
            anchors = tr[ids]
            obs = np.unique(y)
            total = np.zeros((100, tr.shape[1]), np.float32)
            np.add.at(total, y, anchors)
            proto = norm(total)
            count = np.bincount(y, minlength=100)
            sims = tr @ proto.T
            sims[:, count == 0] = -np.inf
            win = sims.argmax(1)
            pair = np.partition(sims, -2, axis=1)[:, -2:]
            margin = pair[:, 1] - pair[:, 0]
            near = np.concatenate(
                [(u @ anchors.T).argmax(1) for u in np.array_split(tr, 10)]
            )
            ny = y[near]
            competitor = sims.copy()
            competitor[np.arange(len(tr)), ny] = -np.inf
            excl = (tr * norm(total[ny] - anchors[near])).sum(1) > competitor.max(1)
            agree = ny == win
            sc = te @ proto.T
            sc[:, count == 0] = -np.inf
            row = dict(
                geom=geom,
                cond=cond,
                b=r["budget"],
                prototype=(sc.argmax(1) == truth).mean() * 100,
            )
            for name, w in [
                ("vanilla", np.ones(len(tr))),
                ("margin", margin),
                ("agree", agree),
                ("excl", excl & agree),
                ("agree_margin", margin * agree),
                ("excl_margin", margin * (agree & excl)),
                ("soft", None),
            ]:
                if name == "soft":
                    prob = np.exp(15 * (sims - sims.max(1, keepdims=True)))
                    prob /= prob.sum(1, keepdims=True)
                    b = prob.T @ tr
                else:
                    order = np.argsort(win, kind="stable")
                    keys, idx = np.unique(win[order], return_index=True)
                    b = np.zeros_like(total)
                    b[keys] = np.add.reduceat((tr * w[:, None])[order], idx, axis=0)
                b = np.where(np.linalg.norm(b, axis=1, keepdims=True) > 1e-6, b, total)
                for tag, c in [("move", norm(b)), ("blend", norm(norm(b) + proto))]:
                    cs = te @ c.T
                    cs[:, count == 0] = -np.inf
                    row[name + "_" + tag] = (cs.argmax(1) == truth).mean() * 100
            out.append(row)
            print(geom, cond, r["budget"], flush=True)
d = pd.DataFrame(out)
d.to_csv(base / "refine_dev.csv", index=False)
print(d.groupby("geom").mean(numeric_only=True).round(2).T)
