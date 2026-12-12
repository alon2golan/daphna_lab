"""Leave acquisitions fixed and compare posterior-predictive and ordinary class means."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FRESH = ROOT.parent / "prototype_asymmetric_20261211/fresh_simclr"
sys.path.insert(0, str(FRESH))
import measure as previous

KEY = ["condition", "draw", "seed", "budget", "annotation_sha256", "test_count"]


def geometric_median(rows, tolerance=1e-7):
    """Modified Weiszfeld iteration handles a current estimate on a data point."""
    loc = rows.mean(axis=0)
    for _ in range(300):
        delta = rows - loc
        distances = np.linalg.norm(delta, axis=1)
        outside = distances > 1e-10
        if not outside.any():
            return loc
        inv = 1 / distances[outside]
        residual = (inv @ delta[outside])
        denom = np.linalg.norm(residual)
        coincident = len(rows) - outside.sum()
        if denom <= coincident:
            return loc
        change = residual * ((1 - coincident / denom) / inv.sum())
        loc = loc + change
        if np.linalg.norm(change) <= tolerance:
            return loc
    return loc


def heads(x, labeled, test):
    classes, inv, count = np.unique(labeled, return_inverse=True, return_counts=True)
    observed = x.astype(np.float64)
    sums = np.zeros((len(classes), x.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, observed)
    dot = test @ sums.T
    norm2 = np.einsum("ij,ij->i", sums, sums)
    xnorm2 = np.einsum("ij,ij->i", test, test, dtype=np.float64)[:, None]
    pair_count = np.sum(count*(count-1))
    pair_similarity = (norm2.sum() - np.einsum("ij,ij->", observed, observed)) / pair_count if pair_count else 0.
    cosine = classes[np.argmax(dot / np.sqrt(np.maximum(norm2, 1e-24)), axis=1)]
    distances = xnorm2 - 2*dot/count + norm2/count**2
    preds = dict(cosine=cosine, euclidean=classes[distances.argmin(axis=1)])
    medians = np.stack([geometric_median(observed[inv == k]) for k in range(len(classes))])
    median_norm = np.linalg.norm(medians, axis=1)
    median_cos = (test @ medians.T) / np.maximum(median_norm, 1e-12)
    preds["median"] = classes[median_cos.argmax(axis=1)]
    if pair_similarity <= 0:
        preds.update(shrunken=cosine, predictive=cosine)
    else:
        rho = min(pair_similarity, 1-np.finfo(np.float64).eps)
        precision = count + (1-rho)/rho
        distance = xnorm2 - 2*dot/precision + norm2/precision**2
        inflation = 1 + 1/precision
        predictive_loss = distance/inflation + (1-rho)*np.log(inflation)
        preds.update(shrunken=classes[distance.argmin(axis=1)], predictive=classes[predictive_loss.argmin(axis=1)])
    return preds, float(pair_similarity), int(pair_count)


def self_check():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(7, 5))
    x[[1, 2, 6]] = x[[0, 0, 5]] + .1 * rng.normal(size=(3,5))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.array([0,0,0,1,2,3,3])
    p, rho, m = heads(x, y, x)
    dots = [x[a] @ x[b] for a in range(len(x)) for b in range(len(x)) if a != b and y[a] == y[b]]
    np.testing.assert_allclose(rho, np.mean(dots), atol=1e-11)
    assert len(dots) == m and 0 < rho < 1
    costs = []
    for c in np.unique(y):
        examples = x[y==c]
        prior_precision = len(examples)+(1-rho)/rho
        mu = examples.sum(axis=0)/prior_precision
        var = (1-rho)*(1+1/prior_precision)/x.shape[1]
        costs.append(((x-mu)**2).sum(axis=1)/var + x.shape[1]*np.log(var))
    np.testing.assert_array_equal(p["predictive"], np.stack(costs).argmin(axis=0))
    p, _, m = heads(x[:3], np.arange(3), x)
    np.testing.assert_array_equal(p["predictive"], p["cosine"])
    assert m == 0
    np.testing.assert_allclose(geometric_median(np.array([[0.],[2.],[2.]])), [2.], atol=1e-6)


def eval_scores():
    self_check()
    raw, test_raw, truth, ids, order, cases = previous.inputs()
    cache = Path("/private/tmp/prototype-prior-diffusion-20261212")
    meta = ROOT.parent / "prototype_prior_diffusion_20261212/inputs.json"
    if meta.is_file() and cache.is_dir() and all((cache/f"{g}_{s}.npy").is_file() for g in ("global","local") for s in ("train","test")):
        pins = json.loads(meta.read_text())["cache_files"]
        banks = {}
        for g in ("global", "local"):
            paths = [cache/f"{g}_{s}.npy" for s in ("train","test")]
            for f in paths:
                assert previous.digest(f) == pins[f.name]
            banks[g] = tuple(np.load(f, mmap_mode="r") for f in paths)
    else:
        _, banks = previous.geometry(raw, test_raw, ROOT / "geometry.json")
    old = pd.read_csv(FRESH / "accuracy.csv").set_index(["condition","budget"])
    records = []
    for g in ("local", "global"):
        x, query = banks[g]
        np.testing.assert_allclose(np.linalg.norm(x,axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(query,axis=1), 1, atol=1e-5)
        for case, (draw, pin, y) in cases.items():
            for b in previous.BUDGETS:
                ix = order[:b]
                fingerprint = previous.membership(ids[ix], y[ix])
                base = old.loc[(case, b)]
                assert base.membership_key == fingerprint and base.annotation_sha256 == pin
                preds, rho, count = heads(x[ix], y[ix], query)
                scores = {k:100*np.mean(pred == truth) for k,pred in preds.items()}
                np.testing.assert_allclose(scores["cosine"], base[g], rtol=0, atol=1e-6)
                records.append(dict(condition=case, draw=draw, seed=0, budget=b, annotation_sha256=pin,
                    test_count=len(truth), geometry=g, membership_key=fingerprint, rho=rho,
                    labeled_pairs=count//2, classes=len(np.unique(y[ix])), **scores))
            print(g, case, "14 native-label sets and cosine replays", flush=True)
    previous.store(ROOT / "accuracy.csv", records)


def summarize():
    measured = pd.read_csv(ROOT/"accuracy.csv")
    paired = pd.read_csv(FRESH/"paired.csv")
    known = measured.pivot(index=KEY, columns="geometry", values="cosine")
    point = paired[paired.reference.eq("all_with_diffusion")].set_index(KEY)
    check = known.loc[point.index]
    np.testing.assert_allclose(check.local, point.candidate_accuracy, atol=1e-6, rtol=0)
    scores = {}
    for geometry, raw in measured.groupby("geometry"):
        cells = raw.set_index(KEY)
        external = pd.concat([point.reference_accuracy, known.loc[point.index].max(axis=1)], axis=1).max(axis=1)
        matched = cells[["cosine","shrunken","euclidean","median"]].max(axis=1)
        scores[geometry] = pd.concat([cells.predictive.sub(ext).dropna().rename(name) for name, ext in {
            "cosine":cells.cosine, "shrunken":cells.shrunken, "matched":matched, "expanded":external,
            "all":np.maximum(external, matched.loc[external.index])}.items()], axis=1)
    df = pd.concat(scores, names=["geometry"]).reset_index().melt(
        id_vars=["geometry", *KEY], var_name="reference", value_name="delta_pp").dropna()
    df["delta_pp"] = df.delta_pp.round(6)
    df.to_csv(ROOT/"paired.csv", index=False, float_format="%.6f")
    df["regime"] = df.condition.str.replace(r"(sym|asym)\d+", r"\1", regex=True)
    summary = df.groupby(["geometry","reference","regime"]).delta_pp.agg(
        cells="size", wins=lambda v:int((v>0).sum()), mean_pp="mean")
    summary.to_csv(ROOT/"summary.csv", float_format="%.6f")
    print(summary.loc[(slice(None),"all",slice(None)),:].round(2).to_string(), flush=True)


if __name__ == "__main__":
    eval_scores()
    summarize()
