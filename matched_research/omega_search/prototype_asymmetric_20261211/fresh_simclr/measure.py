"""Score frozen class prototypes on the independently reconstructed SimCLR bank."""
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1]
DATA = Path("/private/tmp/gv-full-simclr-20261211")
SOURCE = Path("/private/tmp/gv-local-simclr-20261211")
PORTABLE = LAB / "graph_variance_weight_20261211" / "portable_full"
CACHE = Path("/private/tmp/asym-prototype-full-simclr-20261212")
BUDGETS = tuple(range(100, 1401, 100))
FOUR = (100, 400, 800, 1400)
sys.path.insert(0, str(LAB / "prototype_transfer_20261211"))
import transfer


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def store(path, records):
    pending = path.with_suffix(".pending")
    with pending.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)
    pending.replace(path)


def membership(indices, labels):
    h = hashlib.sha256()
    for values in (indices, labels):
        values = np.ascontiguousarray(values, dtype=np.int64)
        h.update(str(values.shape).encode())
        h.update(values.tobytes())
    return h.hexdigest()


def inputs():
    manifest = json.loads((PORTABLE / "manifest.json").read_text())
    for key, pin in manifest["files"].items():
        assert digest(DATA / (key + ".npy")) == pin, key
    clean = np.load(DATA / "train_targets.npy")
    truth = np.load(DATA / "test_targets.npy")
    for part, labels, pin in [("train", clean, "16019d7e3df5f24257cddd939b257f8d"),
                              ("test", truth, "f0ef6b0ae62326f3e7ffdfab6717acfc")]:
        original = SOURCE / "cifar-100-python" / part
        assert digest(original, "md5") == pin
        with original.open("rb") as stream:
            np.testing.assert_array_equal(labels, pickle.load(stream, encoding="bytes")[b"fine_labels"])
    np.testing.assert_array_equal(clean, np.load(SOURCE / "human/clean.npy"))
    np.testing.assert_array_equal(clean, np.load(DATA / "observed_clean_0.npy"))
    assert digest(SOURCE / "human/human.npy") == transfer.HUMAN_SHA
    np.testing.assert_array_equal(np.load(DATA / "observed_cifar100n_0.npy"), np.load(SOURCE / "human/human.npy"))
    eligible = np.load(DATA / "eligible_rows.npy")
    assert len(np.unique(eligible)) == len(eligible) == 45000
    np.testing.assert_array_equal(np.bincount(truth), np.full(100, 100))
    train = np.load(DATA / "eligible.npy", mmap_mode="r")
    all_train = np.load(DATA / "train.npy", mmap_mode="r")
    for i in range(0, len(train), 1024):
        np.testing.assert_array_equal(train[i:i+1024], all_train[eligible[i:i+1024]])
    observations = {}
    for key, pin in manifest["labels"].items():
        path = DATA / f"observed_{key}.npy"
        assert digest(path) == pin
        case, draw = key.split("_")
        y = np.load(path)[eligible]
        assert np.sum(y != clean[eligible]) == manifest["eligible_flips"][key]
        observations[case] = (int(draw), pin, y)
    order_file = DATA / "orders/maxherding.npy"
    geometry = json.loads((PORTABLE / "geometry.json").read_text())
    assert digest(order_file) == geometry["orders"]["maxherding"] and geometry["maxherding_replay"] == 1400
    order = np.load(order_file)
    assert len(np.unique(order)) == len(order) == 1400 and np.all((0 <= order) & (order < len(train)))
    return train, np.load(DATA / "test.npy", mmap_mode="r"), truth, eligible, order, observations


def geometry(train, test, output=ROOT / "geometry.json"):
    CACHE.mkdir(exist_ok=True)
    frozen = CACHE / "frozen"
    if not frozen.exists():
        frozen.symlink_to(LAB.parent / "local_evidence", target_is_directory=True)
    transfer.ROOT = CACHE
    functions = transfer.original(False)
    near = transfer.neighbors(train)
    near_hash = hashlib.sha256(near.astype("<i4").tobytes()).hexdigest()
    banks = functions["feature_banks"](train, test, near)
    replay = json.loads((PORTABLE / "feature_replay.json").read_text())
    audit = dict(eligible=len(train), test_count=len(test), neighbors=13, neighbor_sha256=near_hash,
                 source_sha256=transfer.PINS, local_bank_replay=replay)
    output.write_text(json.dumps(audit, indent=2) + "\n")
    return functions["predict"], banks


def intervals(truth, paired, *, output=ROOT / "test_intervals.csv", reference="global"):
    names = []
    values = []
    for name, cases in [("clean", ["clean"]), ("cifar100n", ["cifar100n"]),
                        ("symmetric", [f"sym{x}" for x in (20, 30, 40, 50)]),
                        ("asymmetric", [f"asym{x}" for x in (20, 30, 40, 50)])]:
        for scope, budgets in (("four", FOUR), ("fourteen", BUDGETS)):
            gains = np.mean([paired[case, budget] for case in cases for budget in budgets], axis=0)
            names.append((name, scope, len(cases)*len(budgets)))
            values.append(gains)
    values = np.stack(values, axis=1)
    draws = 5000
    rng = np.random.default_rng(2026121208)
    replicates = np.zeros((draws, len(names)))
    for cls in np.unique(truth):
        local = values[truth == cls]
        weights = rng.multinomial(len(local), np.full(len(local), 1/len(local)), size=draws)
        replicates += weights @ local
    replicates *= 100/len(truth)
    radii = np.quantile(replicates, [0.025, 0.975], axis=0)
    records = []
    means = 100*values.mean(axis=0)
    for i, (name, scope, size) in enumerate(names):
        records.append(dict(regime=name, scope=scope, comparisons=size, reference=reference,
                           mean_pp=means[i], lo95_pp=radii[0,i], hi95_pp=radii[1,i],
                           test_images=len(truth), replicates=draws, seed=2026121208))
    store(output, records)


def run():
    train, test, truth, eligible, order, observed = inputs()
    predict, banks = geometry(train, test)
    records = []
    paired = {}
    destination = ROOT / "accuracy.csv"
    old = list(csv.DictReader(destination.open())) if destination.exists() else []
    for case, (draw, pin, labels) in observed.items():
        for budget in BUDGETS:
            ids = order[:budget]
            yy = labels[ids]
            row = dict(condition=case, draw=draw, seed=0, budget=budget, annotation_sha256=pin,
                       membership_key=membership(eligible[ids], yy), test_count=len(truth))
            hits = {}
            for method in ("local", "global", "simple"):
                hits[method] = predict(*banks[method], ids, yy, euclidean=method == "simple") == truth
                row[method] = 100 * np.mean(hits[method])
            paired[case, budget] = hits["local"].astype("i1") - hits["global"].astype("i1")
            records.append(row)
        if len(records) >= len(old):
            if old:
                for current, previous in zip(records, old):
                    assert current["membership_key"] == previous["membership_key"]
                    np.testing.assert_allclose([current[m] for m in ("local", "global", "simple")],
                                               [float(previous[m]) for m in ("local", "global", "simple")],
                                               atol=1e-8, rtol=0)
            store(destination, records)
        print(case, len(records), flush=True)
    intervals(truth, paired)


if __name__ == "__main__":
    run()
