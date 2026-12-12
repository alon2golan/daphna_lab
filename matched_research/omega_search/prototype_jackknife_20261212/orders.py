"""Exact single-deletion instability of class prototypes as Gaussian coverage weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "graph_variance_weight_20261211"
FULL = PARENT / "portable_full"
DATA = Path("/private/tmp/gv-full-simclr-20261211")
HUMAN = Path("/private/tmp/gv-local-simclr-20261211/human")
sys.path.insert(0, str(PARENT))
from selector import gaussian_batch

CASES = ("clean", "sym20", "sym30", "sym40", "sym50", "cifar100n", "asym20", "asym30", "asym40", "asym50")
METHODS = ("jackknife", "prototype_margin")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_inputs():
    meta = json.loads((FULL / "manifest.json").read_text())
    for name, digest in meta["files"].items():
        if sha(DATA / f"{name}.npy") != digest:
            raise ValueError(f"Feature input changed: {name}")
    clean = np.load(DATA / "train_targets.npy")
    np.testing.assert_array_equal(clean, np.load(HUMAN / "clean.npy"))
    if clean.shape != (50000,) or sha(HUMAN / "human.npy") != meta["labels"]["cifar100n_0"]:
        raise ValueError("Unexpected official CIFAR-100N release")
    np.testing.assert_array_equal(np.load(HUMAN / "human.npy"), np.load(DATA / "observed_cifar100n_0.npy"))
    ids = np.load(DATA / "eligible_rows.npy")
    cases = {}
    for case in CASES:
        draw = 0 if case in ("clean", "cifar100n") else 2026121203
        digest = meta["labels"][f"{case}_{draw}"]
        path = DATA / f"observed_{case}_{draw}.npy"
        if sha(path) != digest:
            raise ValueError(f"Wrong noise draw for {case}")
        cases[case] = (draw, digest, np.load(path)[ids])
    return ids, cases


def unit(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 0)


def weights(targets, exemplars, labels, member_dots=None):
    """Only the deleted example's class can change score. Classes are in tie order."""
    classes, ix, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 2:
        return np.ones(len(targets)), np.ones(len(targets))
    totals = np.zeros((len(classes), targets.shape[1]))
    np.add.at(totals, ix, exemplars)
    numerators = totals @ targets.T
    lengths = np.linalg.norm(totals, axis=1)[:, None]
    scores = np.divide(numerators, lengths, out=np.zeros_like(numerators), where=lengths > 0)
    col = np.arange(len(targets))
    best = scores.argmax(axis=0)
    top = scores[best, col].copy()
    scores[best, col] = -np.inf
    runner = scores.argmax(axis=0)
    second = scores[runner, col]
    margin = np.clip(1 - (top - second) / 2, 0, 1)
    if member_dots is None:
        return None, margin

    flips = np.zeros(len(targets), np.int32)
    for c, count in enumerate(counts):
        originally_wins = best == c
        if count == 1:
            flips += originally_wins
            continue
        members = np.flatnonzero(ix == c)
        changed_lengths = np.linalg.norm(totals[c] - exemplars[members], axis=1)[:, None]
        other = np.where(originally_wins, second, top)
        other_class = np.where(originally_wins, runner, best)
        updated = numerators[c] - member_dots[members]
        np.divide(updated, changed_lengths, out=updated, where=changed_lengths > 0)
        updated[changed_lengths.ravel() == 0] = 0
        wins = (updated > other) | ((updated == other) & (c < other_class))
        flips += np.count_nonzero(wins != originally_wins, axis=0)
    return flips.astype(float), margin


def brute(targets, exemplars, labels):
    def predict(points, ys):
        classes = np.unique(ys)
        totals = np.stack([points[ys == c].sum(0) for c in classes])
        return classes[(targets @ unit(totals).T).argmax(1)]
    before = predict(exemplars, labels)
    count = np.zeros(len(targets), int)
    for i in range(len(labels)):
        keep = np.arange(len(labels)) != i
        count += predict(exemplars[keep], labels[keep]) != before
    return count


def formula_check():
    rng = np.random.default_rng(4921)
    for ys in [np.array([0, 2, 7]), np.array([0, 0, 5, 8, 8, 8]), rng.integers(0, 6, 31)]:
        pts = unit(rng.normal(size=(len(ys), 7)))
        targets = unit(rng.normal(size=(71, 7)))
        predicted, _ = weights(targets, pts, ys, pts @ targets.T)
        np.testing.assert_array_equal(predicted, brute(targets, pts, ys))
    pts = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.], [-1., 0.], [1., 0.]])
    ys = np.array([9, 2, 3, 3, 5, 5])
    targets = np.array([[0., 1.], [1., 0.], [-1., 0.], [0., 0.]])
    result, _ = weights(targets, pts, ys, pts @ targets.T)
    np.testing.assert_array_equal(result, brute(targets, pts, ys))


def publish(path, order, ids, labels):
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(tmp, local=order, rows=ids[order], known=labels[order])
    tmp.replace(path)


def acquire(case, method, z, kernel, edges, base, ids, labels):
    path = ROOT / "orders" / f"{case}_{method}.npz"
    selected = base[:100].copy()
    if path.is_file():
        with np.load(path) as saved:
            selected = saved["local"]
            np.testing.assert_array_equal(saved["rows"], ids[selected])
            np.testing.assert_array_equal(saved["known"], labels[selected])
            np.testing.assert_array_equal(selected[:100], base[:100])
    if len(selected) == 1400:
        return
    covered = np.zeros(len(z))
    for start in range(0, len(selected), 20):
        np.maximum(covered, kernel[selected[start:start + 20]].max(0), out=covered)
    publish(path, selected, ids, labels)
    cache = np.empty((1300, len(z))) if method == "jackknife" else None
    cached = 0
    while len(selected) < 1400:
        if cache is not None:
            cache[cached:len(selected)] = z[selected[cached:]] @ z.T
            cached = len(selected)
        flip, margin = weights(z, z[selected], labels[selected], None if cache is None else cache[:cached])
        score = flip if method == "jackknife" else margin
        if not score.any():
            score = np.ones(len(z))
        if not np.isfinite(score).all() or score.min() < 0:
            raise ValueError("Invalid target weights")
        batch = gaussian_batch(edges, covered, selected, score, 100)
        selected = np.r_[selected, batch]
        assert len(selected) == len(np.unique(selected))
        publish(path, selected, ids, labels)
    print(case, method, len(selected), flush=True)


def main():
    formula_check()
    ids, cases = checked_inputs()
    raw = np.load(DATA / "eligible.npy").astype(float)
    raw = unit(raw)
    z = unit(raw - raw.mean(0))
    del raw
    geometry = json.loads((FULL / "geometry.json").read_text())
    source_order = DATA / "orders/maxherding.npy"
    assert sha(source_order) == geometry["orders"]["maxherding"]
    base = np.load(source_order)
    kernel = np.load(DATA / "kernel.npy", mmap_mode="r")
    edges = sparse.load_npz(DATA / "unit_positive_edges.npz")
    covered = kernel[base[:100]].max(0).astype(float)
    for b in range(100, 1400, 100):
        np.testing.assert_array_equal(gaussian_batch(edges, covered, base[:b], np.ones(len(ids)), 100), base[b:b+100])
    (ROOT / "orders").mkdir(exist_ok=True)
    (ROOT / "replay.json").write_text(json.dumps(dict(parent_order_sha256=sha(source_order),
        raw_stock_first_batch=100, additional_unit_selections=1300, inspected_all_rounds=True,
        formula_matches_brute_force=True, eligible=45000, test=10000), indent=2)+"\n")
    print("Verified published baseline and analytic flip counts", flush=True)
    for case in CASES:
        for method in METHODS:
            acquire(case, method, z, kernel, edges, base, ids, cases[case][2])


if __name__ == "__main__":
    main()
