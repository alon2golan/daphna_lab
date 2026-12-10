"""ImageNet50 transfer: shared frozen representation, annotations, and classifier."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import load_npz, save_npz, vstack, csr_matrix
import torch

import study_transfer as base
from native import worker
from split_rules import acquire, METHODS, LITERAL_METHODS
from split_selector import Continuation, prepare as prepare_cache
from weight import target_weights
from weights import target_weights as bootstrap_weights

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
BANK = INPUT / "bank"
GEOM = ROOT / "geometry"
CONDS = ("clean", *(f"{kind}{rate}" for kind in ("sym", "asym") for rate in (20, 30, 40, 50)))
ORIGINAL = ("maxherding", "probcover", "uncovered_support", "inner_bootstrap_support",
            "outer_bootstrap_support", "uherding", "npc", "weighted_npc")
ARMS = ORIGINAL + METHODS + LITERAL_METHODS
BUDGETS = tuple(range(100, 2001, 100))


def features(split):
    return np.load(BANK / f"{split}_features.npy", mmap_mode="r")


def digest(path):
    return worker.a.manifests.file_hash(path)


def prepare():
    truth = np.load(BANK / "train_targets.npy")
    test = np.load(BANK / "test_targets.npy")
    for split, labels in (("train", truth), ("test", test)):
        assert features(split).shape == (len(labels), 2048)
        np.testing.assert_array_equal(np.unique(labels), np.arange(50))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(truth))
    cut = len(perm) // 10
    np.save(INPUT / "validation.npy", np.sort(perm[:cut]))
    np.save(INPUT / "eligible.npy", np.sort(perm[cut:]))
    order = rng.permutation(len(truth))
    # Symmetric labels flip uniformly among the other 49 classes. Asymmetric
    # labels use the next class in the pinned SCAN order, wrapping at 50.
    other = (truth + rng.integers(1, 50, len(truth))) % 50
    hashes = {}
    for c in CONDS:
        y = truth.copy()
        if c != "clean":
            rate = int(c[-2:]) / 100
            ix = order[:round(len(y) * rate)]
            y[ix] = other[ix] if c.startswith("sym") else (truth[ix] + 1) % 50
            assert np.count_nonzero(y != truth) == len(ix)
        path = INPUT / f"{c}.npy"
        np.save(path, y)
        hashes[c] = digest(path)
    worker.write(INPUT / "annotation_hashes.json", hashes)
    worker.write(INPUT / "bank_hashes.json", {p.name: digest(p) for p in sorted(BANK.glob("*.npy"))})


def geometry():
    eligible = np.load(INPUT / "eligible.npy")
    z = worker.a.unit_features(features("train")[eligible])
    GEOM.mkdir(exist_ok=True)
    path = GEOM / "rbf.npy"
    if not path.exists():
        worker.geometry._save_rbf(path, z, device="cuda")
    matrix = np.load(path, mmap_mode="r")
    first, _ = worker.study.query(matrix, np.empty(0, int), np.ones(len(z)))
    prepare_cache(matrix, first, GEOM / "cache", digest(path))
    unit = torch.as_tensor(z, device="cuda")
    chunks = []
    for start in range(0, len(z), 128):
        mask = torch.cdist(unit[start:start + 128], unit) < .65
        chunks.append(csr_matrix(mask.cpu().numpy(), dtype=np.int8))
    graph = vstack(chunks, format="csr")
    assert (graph.diagonal() == 1).all()
    save_npz(GEOM / "radius.npz", graph)
    np.save(GEOM / "probcover_order.npy", base.released_probcover(graph))


def config():
    cfg = worker.a.configuration(epochs=300, seed=0, workers=0)
    cfg.defrost()
    cfg.MODEL.NUM_CLASSES = 50
    cfg.MODEL.FEATURE_DIM = 2048
    return cfg


def task(i):
    return CONDS[i // len(ARMS)], ARMS[i % len(ARMS)]


def select(i):
    c, m = task(i)
    if m in ("npc", "weighted_npc"):
        raise ValueError("NPC selector supplies this trajectory")
    path = ROOT / "orders" / c / (m + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    eligible = np.load(INPUT / "eligible.npy")
    noise_path = INPUT / (c + ".npy")
    sha = json.loads((INPUT / "annotation_hashes.json").read_text())[c]
    oracle = worker.AcquiredOracle(noise_path, eligible, sha)
    def observe(ix):
        return oracle.query(eligible[ix])
    graph = load_npz(GEOM / "radius.npz")
    matrix = np.load(GEOM / "rbf.npy", mmap_mode="r")
    cache = GEOM / "cache"
    first = np.load(cache / "first.npy")
    pc = np.load(GEOM / "probcover_order.npy")
    if m in METHODS + LITERAL_METHODS:
        rows, y = acquire(matrix, graph, cache, m, pc[:100] if m.startswith("radius_") else first, observe)
    elif m == "probcover":
        rows = pc
        y = observe(rows)
    else:
        state = Continuation(cache)
        rows = first
        y = observe(first)
        if m == "uherding":
            raw = np.asarray(features("train")[eligible])
            unit = worker.a.unit_features(raw)
        for budget in BUDGETS[1:]:
            if m == "maxherding":
                weight = np.ones(len(eligible))
            elif m == "uherding":
                weight, _ = worker.evaluate.calibrated_margin(raw, unit, rows, y, config(),
                                    path.parent / f"cal_{budget-100:04d}")
            else:
                boot = bootstrap_weights(matrix, rows, y, "bootstrap") if "bootstrap" in m else None
                weight, _ = target_weights(graph, rows, y, m, classes=50, bootstrap=boot)
            new, _ = state.query(weight)
            rows = np.r_[rows, new]
            y = np.r_[y, observe(new)]
    assert len(rows) == len(np.unique(rows)) == 2000
    np.testing.assert_array_equal(np.load(noise_path)[eligible[rows]], y)
    worker.study.save_npz(path, local=rows, rows=eligible[rows], known=y)


def fit(i):
    from deep_al.vast_noisy.submission20261019 import membership, training

    c, m = task(i)
    eligible = np.load(INPUT / "eligible.npy")
    val = np.load(INPUT / "validation.npy")
    path = ROOT / "orders" / c / (m + ".npz")
    if m == "npc" and not path.exists():
        path = path.with_suffix(".partial.npz")
    with np.load(path) as history:
        rows, y = history["rows"], history["known"]
        np.testing.assert_array_equal(eligible[history["local"]], rows)
    assert not np.intersect1d(rows, val).size and len(np.unique(rows)) == len(rows)
    assert len(rows) == 2000 or (path.name.endswith(".partial.npz") and len(rows) in BUDGETS)
    noise = INPUT / (c + ".npy")
    sha = json.loads((INPUT / "annotation_hashes.json").read_text())[c]
    assert digest(noise) == sha
    np.testing.assert_array_equal(np.load(noise)[rows], y)
    raw, test = features("train"), features("test")
    truth = np.load(BANK / "test_targets.npy")
    clean_val = np.load(BANK / "train_targets.npy")[val]
    unit_test = worker.a.unit_features(test)
    folder = ROOT / "trajectories" / f"{c}_{m}"
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for b in BUDGETS:
        if b > len(rows):
            break
        key = worker.study.membership_key(rows[:b], y[:b])
        cache = ROOT / "scores" / (key + ".json")
        with worker.lock(cache.with_suffix(".lock")):
            if not cache.exists():
                xv = np.r_[raw[rows[:b]], raw[val]]
                q = np.full((len(xv), 50), .02, dtype=np.float32)
                conf = np.ones(len(xv), dtype=np.float32)
                vi = np.arange(b, len(xv))
                group = membership.make(q, conf, np.zeros(len(xv), bool), np.arange(b), y[:b], vi, "observed_ce")
                with tempfile.TemporaryDirectory() as tmp:
                    model, _ = training.fit(xv, 50, group, q, conf, vi, clean_val, test, config(), Path(tmp)/"fit", device="cuda")
                    pred = worker.evaluate.logits(model, unit_test).argmax(axis=1)
                nn, _ = worker.evaluate.one_nn(worker.a.unit_features(raw[rows[:b]]), y[:b], unit_test)
                worker.write(cache, dict(mlp=100*np.mean(pred == truth), one_nn=100*np.mean(nn == truth), test_count=len(truth)))
        result = json.loads(cache.read_text())
        assert result["test_count"] == len(truth)
        results.append(dict(condition=c, method=m, budget=b, seed=0, annotation_sha256=sha, membership_key=key, **result))
        base.write(folder/"accuracy.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "geometry", "select", "fit"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    func = globals()[args.mode]
    func() if args.index is None else func(args.index)
