"""Change only the target multiplier in raw-BYOL uncovered support."""
import argparse
import csv
from pathlib import Path

import numpy as np

import native
import nearest
import run as support
from native import worker
from selector import Continuation
from view_scores import check_identities, view_bonus


ROOT = Path(__file__).resolve().parent
BARLOW = native.PROJECTS / "cifar100_barlow_support_20261203"
BARLOW_RBF = "72eedd5cfc61c6a71a6eba7da3d5f4e196b6fb1554bcb36b613fd398c8452740"
BARLOW_FEAT = "dbd9248206dc68127ec7eb0665fc6d1c4c7e7d5fd09f93d98be62154465f3846"
METHODS = ("view_disagreement_support", "view_ambiguity_support")
SCREEN = (400, 800, 1200, 1600, 2000)
digest = worker.a.manifests.file_hash


def prepare():
    check_identities()
    # support.prepare checks the full BYOL and official human vectors, original
    # graph identity, eligible row order, native training settings and kernel.
    support.prepare()
    plan = worker.checked_plan(ROOT)
    raw = worker.source.read(ROOT/"inputs/provenance.json")
    auxiliary = worker.source.read(BARLOW/"inputs/provenance.json")
    proof = worker.source.read(BARLOW/"geometry/identity.json")
    for split in ("train", "test"):
        key = split+".labels"
        labels = np.load(auxiliary["files"][key])
        np.testing.assert_array_equal(labels, np.load(raw["files"][key]))
        if split == "train":
            np.testing.assert_array_equal(labels, np.load(native.HUMAN/"clean.npy"))
    if (proof["feature_sha"], auxiliary["sha256"]["train.features"], digest(auxiliary["files"]["train.features"])) != (BARLOW_FEAT,)*3:
        raise ValueError("Changed auxiliary encoder training features")
    if raw["sha256"]["train.features"] == BARLOW_FEAT:
        raise ValueError("Expected distinct training encoders")
    if proof["rbf"] != BARLOW_RBF or digest(BARLOW/"geometry/rbf.npy") != BARLOW_RBF:
        raise ValueError("Changed auxiliary Gaussian rank matrix")
    if proof["eligible_sha"] != digest(ROOT/"inputs/eligible.npy"):
        raise ValueError("Incompatible row order between encoders")
    np.testing.assert_array_equal(np.load(BARLOW/"inputs/eligible.npy"), np.load(ROOT/"inputs/eligible.npy"))
    plan.update(neural_budgets=list(SCREEN), requested_evaluations=100, requested_one_nn=400,
                auxiliary_training_features=BARLOW_FEAT, auxiliary_rbf=BARLOW_RBF)
    worker.write(ROOT/"plan.json", plan)


def select(index):
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    method, cond = task["method"], task["condition"]
    path = support.history_file(cond, method)
    if path.exists():
        support.history(cond, method, np.load(ROOT/"inputs/eligible.npy"))
        return
    byol = worker.similarity(plan)
    barlow = np.load(BARLOW/"geometry/rbf.npy", mmap_mode="r")
    eligible = np.load(ROOT/"inputs/eligible.npy")
    if byol.shape != barlow.shape or byol.shape != (len(eligible),)*2:
        raise ValueError("Mismatched target dimensions")
    with np.load(support.PC/"edges.npz") as f:
        graph = support.radius_graph(f["edges"], len(eligible))
    state = Continuation(support.SPARSE/"cache")
    selected = np.load(support.SPARSE/"cache/first.npy")
    with np.load(native.STOCK/"uniform/after_0000.npz") as first:
        np.testing.assert_array_equal(selected, first["local_indices"])
    noise = plan["noises"][cond]
    oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    observed = oracle.query(eligible[selected])
    logs = []
    for b in plan["budgets"][1:]:
        covered = np.asarray(graph[selected].sum(axis=0)).ravel() > 0
        h = np.asarray(graph @ (~covered).astype(float)).ravel()
        bonus = view_bonus(byol, barlow, selected, observed, method == METHODS[0])
        weights = h*(1+bonus) if h.any() else np.ones(len(h))
        new, gains = state.query(weights)
        if b == 200:
            original_h, _ = support.target_weights(graph, selected, observed, "uncovered_support")
            np.testing.assert_array_equal(h, original_h)
            dense, expected = worker.study.query(byol, selected, weights)
            np.testing.assert_array_equal(new, dense)
            np.testing.assert_allclose(gains/(len(eligible)-len(selected)), expected, rtol=2e-12, atol=1e-15)
        observed = np.r_[observed, oracle.query(eligible[new])]
        selected = np.r_[selected, new]
        logs.append(dict(budget=b, mean_bonus=float(bonus.mean()), mean_positive_weight=float(weights.mean())))
        print(cond, method, b, logs[-1]["mean_bonus"], flush=True)
    if len(np.unique(selected)) != 2000:
        raise ValueError("Invalid purchase history")
    worker.study.save_npz(path, local=selected, rows=eligible[selected], known=observed)
    worker.write(path.with_suffix(".json"), logs)


def collect():
    plan = worker.checked_plan(ROOT)
    with worker.lock(ROOT/"export.lock"):
        support.collect()
        nearest.collect(ROOT, plan)
        with (ROOT/"one_nn.csv").open() as f:
            nn = {(r["condition"], r["method"], int(r["budget"])): r for r in csv.DictReader(f)}
        with (ROOT/"accuracy.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = {(c,m,b) for c in native.CONDITIONS for m in METHODS for b in SCREEN}
        if len(rows) != 100 or {(r["condition"], r["method"], int(r["budget"])) for r in rows} != expected:
            raise ValueError("Incomplete native grid")
        for row in rows:
            ref = nn[row["condition"], row["method"], int(row["budget"])]
            if (ref["membership_key"],ref["annotation_sha256"]) != (row["membership_key"],row["annotation_sha256"]) or abs(float(ref["one_nn"])-float(row["one_nn"])) > .021:
                raise ValueError("Independent 1NN disagrees with native checkpoint")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "select", "fit", "nn", "collect", "export-nn"))
    cli.add_argument("index", nargs="?", type=int)
    args = cli.parse_args()
    native.ROOT = support.ROOT = ROOT
    native.METHODS = METHODS
    support.BLIND = set()
    if args.action == "prepare": prepare()
    elif args.action == "select": select(args.index)
    elif args.action == "fit": support.fit(args.index, SCREEN)
    elif args.action == "nn": nearest.replay(ROOT, worker.checked_plan(ROOT), args.index)
    elif args.action == "export-nn": nearest.collect(ROOT, worker.checked_plan(ROOT))
    else: collect()
