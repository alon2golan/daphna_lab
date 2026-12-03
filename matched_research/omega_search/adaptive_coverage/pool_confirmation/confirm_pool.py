"""Verify residual support on two fixed subpools and fresh synthetic draws."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

import native
from native import worker
from nearest import write
from subpool import Submatrix, split
from selector import Continuation
from weight import radius_graph, target_weights
from weights import target_weights as bootstrap_weights


ROOT = Path(__file__).resolve().parent
BASE = native.PROJECTS / "cifar100_broadcast_margin_20261129/sparse"
PC = native.PROJECTS / "cifar100_probcover_all_20261202"
DRAWS = native.PROJECTS / "cifar100_radius_confirmation_20261203"
POOLS = ((20261207, 101), (20261208, 202))
CASES = native.CONDITIONS
ARMS = ("maxherding", "bootstrap", "uncovered_support",
        "vote_discount_support", "sqrt_vote_discount_support")
BUDGETS = tuple(range(100, 2001, 100))


def inputs(rep):
    seed, head = POOLS[rep]
    original = worker.checked_plan(native.GRID)
    plan = worker.checked_plan(DRAWS / str(head))
    src = worker.source.read(native.GRID / "inputs/provenance.json")
    digest = worker.a.manifests.file_hash
    for key in ("train.labels", "test.labels", "train.features", "test.features"):
        if digest(src["files"][key]) != src["sha256"][key]:
            raise ValueError(f"Different input bank at {key}")
    np.testing.assert_array_equal(np.load(src["files"]["train.labels"]), np.load(native.HUMAN / "clean.npy"))
    if digest(native.HUMAN / "human.npy") != native.HUMAN_HASH or plan["noises"]["cifar100n"]["observed_sha256"] != native.HUMAN_HASH:
        raise ValueError("Unexpected CIFAR-100N fine-label vector")
    arrays, eligible, _ = worker.load_data(native.GRID, original)
    ids = split(seed, len(eligible))
    rows = eligible[ids]
    stock = BASE / "replication_40000" / str(seed)
    np.testing.assert_array_equal(np.load(stock / "eligible_training_rows.npy"), rows)
    meta = worker.source.read(stock / "inputs.json")
    bank = worker.source.read(Path(original["geometry"]) / "geometry.json")
    if (hashlib.sha256(rows.tobytes()).hexdigest() != meta["eligible_training_rows_sha256"]
            or meta["original_rbf_sha256"] != bank["files"]["rbf"]["sha256"]
            or not worker.source.read(stock / "verified_0500.json")["native_order_matched"]
            or worker.source.read(stock / "cache/cache.json") != meta["cache"]
            or len(np.intersect1d(ids, split(POOLS[1-rep][0], len(eligible)))) != 35576):
        raise ValueError("Invalid subpool or unverified sparse Gaussian cache")
    with np.load(PC / "verified.npz") as record:
        if (str(record["source_sha"]) != "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
                or str(record["edge_sha"]) != digest(PC / "edges.npz")):
            raise ValueError("Original ProbCover graph changed")
    with np.load(PC / "edges.npz") as edges:
        graph = radius_graph(edges["edges"], len(eligible))[ids][:, ids]
    return stock, rows, arrays, plan, graph, Submatrix(worker.similarity(original), ids), np.load(src["files"]["test.labels"])


def order(method, folder, stock, matrix, graph, eligible, noise, calibration=None):
    # Reuse a label-independent order across the ten conditions in one replicate.
    place = folder.parent / method if method in ("maxherding", "uncovered_support") else folder / method
    place.mkdir(parents=True, exist_ok=True)
    file = place / "order.npz"
    first = np.load(stock / "cache/first.npy")
    oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    with worker.lock(place / "order.lock"):
        if file.exists():
            with np.load(file) as saved:
                selected = saved["local"]
        elif method == "maxherding":
            selected = np.load(stock / "uniform.npy").reshape(-1)
            np.testing.assert_array_equal(eligible[selected], np.load(stock / "clean_maxherding/order.npy"))
        else:
            selected = first.copy()
            scene = Continuation(stock / "cache")
            observed = None if method == "uncovered_support" else oracle.query(eligible[first])
            for budget in BUDGETS[1:]:
                if method == "uherding":
                    if calibration is None:
                        raise ValueError("The native U-Herding calibrator needs this pool's features")
                    raw, normalized, cfg = calibration
                    omega, _ = worker.evaluate.calibrated_margin(raw, normalized, selected, observed, cfg,
                                                                place / f"calibration_{len(selected):04d}")
                elif method == "bootstrap":
                    omega = bootstrap_weights(matrix, selected, observed, method)
                elif method in ("outer_bootstrap_support", "inner_bootstrap_support"):
                    multiplier = bootstrap_weights(matrix, selected, observed, "bootstrap")
                    omega, _ = target_weights(graph, selected, observed, method, bootstrap=multiplier)
                else:
                    answers = np.zeros(len(selected), dtype=int) if observed is None else observed
                    omega, _ = target_weights(graph, selected, answers, method)
                picked, gains = scene.query(omega)
                if budget == 200:
                    dense, expected = worker.study.query(matrix, selected, omega)
                    np.testing.assert_array_equal(dense, picked)
                    np.testing.assert_allclose(gains / (len(eligible)-len(selected)), expected, rtol=2e-12, atol=1e-15)
                selected = np.r_[selected, picked]
                if observed is not None:
                    observed = np.r_[observed, oracle.query(eligible[picked])]
            if observed is not None:
                audit = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
                np.testing.assert_array_equal(observed, audit.query(eligible[selected]))
        if selected.shape != (2000,) or np.unique(selected).size != 2000 or selected.min() < 0 or selected.max() >= len(eligible):
            raise ValueError("Invalid subpool acquisition order")
        np.testing.assert_array_equal(first, selected[:100])
        if not file.exists():
            worker.study.save_npz(file, local=selected, rows=eligible[selected])
    return selected


def run(index):
    rep, ci = divmod(index, len(CASES))
    condition = CASES[ci]
    seed, _ = POOLS[rep]
    stock, eligible, arrays, plan, graph, matrix, truth = inputs(rep)
    test = worker.a.unit_features(arrays["test.features"])
    noise = plan["noises"][condition]
    folder = ROOT / str(seed) / condition
    folder.mkdir(parents=True, exist_ok=True)
    calibration = None
    if "uherding" in ARMS:
        raw = np.asarray(arrays["train.features"][eligible])
        cfg = worker.a.configuration(epochs=plan["epochs"])
        cfg.merge_from_file(str(native.STOCK / "inputs/config.yaml"))
        if cfg.RNG_SEED != 0:
            raise ValueError("Unexpected acquisition classifier seed")
        calibration = raw, worker.a.unit_features(raw), cfg
    records = []
    for method in ARMS:
        selected = order(method, folder, stock, matrix, graph, eligible, noise, calibration)
        rows = eligible[selected]
        y = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"]).query(rows)
        train = worker.a.unit_features(arrays["train.features"][rows])
        for budget in BUDGETS:
            pred, _ = worker.evaluate.one_nn(train[:budget], y[:budget], test, device="cpu")
            records.append(dict(pool_seed=seed, condition=condition, method=method, budget=budget,
                                noise_draw=noise["draw"], annotation_sha256=noise["observed_sha256"],
                                membership_key=worker.study.membership_key(rows[:budget], y[:budget]),
                                one_nn=float(np.mean(pred == truth) * 100)))
        print(seed, condition, method, records[-1]["one_nn"], flush=True)
    write(folder / "metrics.csv", records)


def collect():
    out = []
    for seed, _ in POOLS:
        for c in CASES:
            with (ROOT / str(seed) / c / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            keys = {(r["method"], int(r["budget"])) for r in rows}
            if (keys != {(arm, b) for arm in ARMS for b in BUDGETS} or len(rows) != len(keys)
                    or any((r["condition"], int(r["pool_seed"])) != (c, seed) for r in rows)
                    or len({r["membership_key"] for r in rows if int(r["budget"]) == 100}) != 1
                    or len({r["annotation_sha256"] for r in rows}) != 1):
                raise ValueError(f"Unmatched replication cell {seed} {c}")
            out.extend(rows)
    write(ROOT / "one_nn.csv", out)
    print(len(out), "matched subpool scores")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=int, nargs="?")
    cli.add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    if args.preflight:
        for rep, (seed, _) in enumerate(POOLS):
            stock, eligible, arrays, plan, graph, matrix, truth = inputs(rep)
            np.testing.assert_array_equal(np.asarray(graph.diagonal()), np.ones(len(eligible)))
            first = np.load(stock / "cache/first.npy")
            np.testing.assert_array_equal(np.load(stock / "uniform.npy")[0], first)
            np.testing.assert_array_equal(eligible[first], np.load(stock / "clean_maxherding/order.npy")[:100])
            assert len(truth) == 10000 and set(plan["noises"]) == set(CASES)
            print(seed, len(eligible), graph.nnz, "matched rows, original first purchases and labels", flush=True)
    elif args.index is None:
        collect()
    else:
        run(args.index)
