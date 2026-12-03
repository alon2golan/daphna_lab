"""Frozen local image density as the sole target weight in MaxHerding."""
import argparse
import csv
from pathlib import Path

import numpy as np
from deep_al.vast_noisy.herding20261119 import worker
from selector import Continuation
from snapshot_io import use_copied_inputs

P = Path("/cs/labs/daphna/tomn/projects")
ROOT = P / "cifar100_radius_degree_20261203"
GRID = P / "cifar100_grid_fill_20261201"
SPARSE = P / "cifar100_broadcast_margin_20261129/sparse"
PC = P / "cifar100_probcover_all_20261202"
PUBLISHED = P / "cifar100_published_controls_45k_20261129"
HUMAN = P / "cifar100n_expansion_20261129/inputs"
CONDITIONS = ("cifar100n", "clean", "sym20", "asym20", "sym30", "asym30", "sym40", "asym40", "sym50", "asym50")
METHODS = ("radius_degree", "sqrt_radius_degree")


def prepare():
    plan = worker.checked_plan(GRID)
    eligible = np.load(GRID / "inputs/eligible.npy")
    np.testing.assert_array_equal(eligible, np.load(PUBLISHED / "inputs/global_rows.npy"))
    source = worker.source.read(GRID / "inputs/provenance.json")
    check = worker.a.manifests.file_hash
    full_clean = Path(source["files"]["train.labels"])
    if check(full_clean) != source["sha256"]["train.labels"]:
        raise ValueError("Clean labels changed since feature preparation")
    np.testing.assert_array_equal(np.load(full_clean), np.load(HUMAN / "clean.npy"))
    if check(HUMAN / "human.npy") != "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319":
        raise ValueError("Unexpected CIFAR-100N human annotations")
    if plan["noises"]["cifar100n"]["observed_sha256"] != check(HUMAN / "human.npy"):
        raise ValueError("Mismatched official human annotation vector")
    if (plan["epochs"],plan["validation_count"],plan["test_count"],plan["eligible_count"],plan["seed"]) != (300,5000,10000,45000,0):
        raise ValueError("Unexpected native split or training schedule")
    if set(CONDITIONS) != set(plan["noises"]) or plan["budgets"] != list(range(100,2001,100)):
        raise ValueError("Unexpected budgets or settings")
    with np.load(PC / "verified.npz") as gate:
        if str(gate["source_sha"]) != "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92" or check(PC / "edges.npz") != str(gate["edge_sha"]):
            raise ValueError("Changed ProbCover source or edges")
    with np.load(PC / "edges.npz") as graph:
        x,y = graph["edges"].astype(np.int64)
    n = len(eligible)
    if x.min() < 0 or y.min() < 0 or x.max() >= n or y.max() >= n or np.unique(x*n+y).size != x.size:
        raise ValueError("Invalid published neighborhood")
    np.testing.assert_array_equal(np.sort(x[x==y]), np.arange(n))
    # Directed radius queries in the original GPU implementation; count each
    # other image once per center and include the center exactly once.
    degree = 1 + np.bincount(x[x!=y], minlength=n)
    np.save(ROOT / "degree.npy", degree)
    worker.write(ROOT / "geometry.json", dict(radius=.65, rows=n, edges=len(x), mean=float(degree.mean()),
                  minimum=int(degree.min()), maximum=int(degree.max()), quantiles=np.quantile(degree,[0,.25,.5,.75,.9,.99,1]).tolist(),
                  without_neighbors=int((degree==1).sum()), degree_sha256=check(ROOT/"degree.npy"), edge_sha256=check(PC/"edges.npz")))
    plan["methods"] = list(METHODS)
    plan["tasks"] = [dict(id=f"{c}_{m}", condition=c, method=m, noise_type=plan["noises"][c]["type"],
                          noise_rate=plan["noises"][c]["requested_rate"]) for c in CONDITIONS for m in METHODS]
    plan["requested_evaluations"] = len(plan["tasks"])*len(plan["budgets"])
    if not (ROOT / "inputs").exists():
        (ROOT / "inputs").symlink_to(GRID / "inputs", target_is_directory=True)
    worker.write(ROOT / "plan.json", plan)


def acquire(index):
    method = METHODS[index]
    plan = worker.checked_plan(ROOT)
    scene = Continuation(SPARSE / "cache")
    first = np.load(SPARSE / "cache/first.npy")
    with np.load(P / "cifar100_herding_20261119/study/uniform/after_0000.npz") as u:
        np.testing.assert_array_equal(u["local_indices"], first)
    if len(worker.source.read(SPARSE / "verified.json")["matched"]) != 76:
        raise ValueError("Missing archived sparse order verification")
    if worker.source.read(SPARSE / "cache/cache.json")["rbf_sha256"] != worker.source.read(Path(plan["geometry"]) / "geometry.json")["files"]["rbf"]["sha256"]:
        raise ValueError("Sparse cache differs from original Gaussian similarity")
    if worker.a.manifests.file_hash(ROOT/"degree.npy") != worker.source.read(ROOT/"geometry.json")["degree_sha256"]:
        raise ValueError("Changed radius degree vector")
    weights = np.load(ROOT / "degree.npy").astype(float)
    if method == "sqrt_radius_degree":
        weights = np.sqrt(weights)
    selected = first.copy()
    for b in plan["budgets"][1:]:
        chosen,gains = scene.query(weights)
        if b == 200:
            dense,expected = worker.study.query(worker.similarity(plan), first, weights)
            np.testing.assert_array_equal(chosen, dense)
            np.testing.assert_allclose(gains/(len(weights)-len(first)), expected, rtol=2e-12, atol=1e-15)
        selected = np.r_[selected,chosen]
        if selected.size != b or np.unique(selected).size != b:
            raise ValueError("Invalid selection")
    eligible = np.load(ROOT / "inputs/eligible.npy")
    worker.study.save_npz(ROOT/f"{method}.npz", local=selected, rows=eligible[selected])
    print(method,"acquired",len(selected),flush=True)


def purchases(method):
    eligible = np.load(ROOT/"inputs/eligible.npy")
    with np.load(ROOT/f"{method}.npz") as h:
        local, rows = h["local"], h["rows"]
    if len(local)!=2000 or np.unique(local).size != len(local) or local.min()<0 or local.max()>=len(eligible):
        raise ValueError("Invalid fixed acquisition history")
    np.testing.assert_array_equal(eligible[local],rows)
    np.testing.assert_array_equal(local[:100],np.load(SPARSE/"cache/first.npy"))
    return rows


def fit(index):
    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    arrays,eligible,_ = worker.load_data(ROOT,plan)
    rows = purchases(task["method"])
    noise = plan["noises"][task["condition"]]
    oracle = worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
    prior = worker.source.read(ROOT/"inputs/prior_fits.json")
    folder = ROOT/"trajectories"/task["id"]
    labels = np.empty(0, dtype=np.int64)
    for b in plan["budgets"]:
        selected = rows[:b]
        labels = np.r_[labels, oracle.query(rows[len(labels):b])]
        remaining = eligible[~np.isin(eligible,selected)]
        key = worker.study.membership_key(selected,labels)
        with worker.lock(ROOT/"fit_locks"/f"{key}.lock"):
            r = worker.evaluate.checkpoint(ROOT,folder/f"budget_{b:04d}",plan,task,arrays,selected,labels,remaining,prior)
        if r["membership_key"] != key or r["full_test_count"] != 10000:
            raise ValueError("Different native classifier membership or test targets")
        print(task["id"],b,r["classifier_accuracy_percent"],r["accuracy_1nn_percent"],flush=True)
    worker.write(folder/"trajectory.json",dict(task, acquisition_sha256=worker.a.manifests.file_hash(ROOT/f"{task['method']}.npz")))


def nearest(index):
    """Evaluate all fixed annotation vectors on the same ordered neighbor lookup."""
    plan = worker.checked_plan(ROOT)
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    method = METHODS[index]
    rows = purchases(method)
    feature = worker.a.unit_features(arrays["train.features"][rows])
    tests = worker.a.unit_features(arrays["test.features"])
    source = worker.source.read(ROOT / "inputs/provenance.json")
    test_path = Path(source["files"]["test.labels"])
    if worker.a.manifests.file_hash(test_path) != source["sha256"]["test.labels"]:
        raise ValueError("Changed original test labels")
    truth = np.load(test_path)
    observations = {}
    for condition in CONDITIONS:
        noise = plan["noises"][condition]
        observations[condition] = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"]).query(rows)
    records = []
    for b in plan["budgets"]:
        _, near = worker.evaluate.one_nn(feature[:b], np.arange(b), tests, device="cpu")
        for condition, labels in observations.items():
            records.append(dict(condition=condition, method=method, budget=b, one_nn=100*np.mean(labels[near]==truth),
                                seed=plan["seed"], membership_key=worker.study.membership_key(rows[:b], labels[:b]),
                                annotation_sha256=plan["noises"][condition]["observed_sha256"]))
    with (ROOT/f"one_nn_{method}.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def collect():
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    records = []
    for task in plan["tasks"]:
        folder = ROOT/"trajectories"/task["id"]
        if not folder.exists():
            continue
        rows = purchases(task["method"])
        noise = plan["noises"][task["condition"]]
        labels = worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]).query(rows)
        for f in sorted(folder.glob("budget_*/metrics.json")):
            r = worker.source.read(f)
            b = int(f.parent.name.split("_")[-1])
            key = worker.study.membership_key(rows[:b],labels[:b])
            if (r["id"],r["annotation_budget"],r["full_test_count"],r["membership_key"]) != (task["id"],b,10000,key):
                raise ValueError(f"Invalid checkpoint {f}")
            records.append(dict(condition=task["condition"],method=task["method"],budget=b,seed=plan["seed"],
                                mlp=r["classifier_accuracy_percent"],one_nn=r["accuracy_1nn_percent"],
                                membership_key=key,annotation_sha256=noise["observed_sha256"]))
    if records:
        tmp = ROOT/"accuracy.tmp"
        with tmp.open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        tmp.replace(ROOT/"accuracy.csv")
    print(len(records),"verified checkpoints",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","acquire","fit","collect","nearest"])
    p.add_argument("index",type=int,nargs="?")
    args=p.parse_args()
    if args.mode=="prepare":
        prepare()
    elif args.mode=="collect":
        collect()
    elif args.mode=="nearest":
        nearest(args.index)
    elif args.mode=="acquire":
        acquire(args.index)
    else:
        fit(args.index)
