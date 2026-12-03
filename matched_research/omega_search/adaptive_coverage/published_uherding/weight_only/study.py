"""Recompute the published U-Herding paths with only their effective weight replaced."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import run as release
from intervention import SUPPORT, UNIT, selector, weights
from run import worker
from snapshot_io import use_copied_inputs
from weight import radius_graph


ROOT = release.P / "cifar100_released_weight_only_20261203"
PC = release.P / "cifar100_probcover_all_20261202"
ADAPTER_SHA = "11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275"
FIVE = [400, 800, 1200, 1600, 2000]
ANCHORS = [(SUPPORT, "clean"), (SUPPORT, "cifar100n"), (UNIT, "clean")]


def prepare():
    release.verified_source()
    if worker.a.manifests.file_hash(Path(release.__file__)) != ADAPTER_SHA:
        raise ValueError("Changed released selector adapter")
    plan = worker.checked_plan(release.ROOT)
    source = worker.source.read(release.ROOT/"inputs/provenance.json")
    for key in ("train.labels", "test.labels"):
        if worker.a.manifests.file_hash(Path(source["files"][key])) != source["sha256"][key]:
            raise ValueError(f"Changed {key}")
    np.testing.assert_array_equal(np.load(source["files"]["train.labels"]), np.load(release.HUMAN/"clean.npy"))
    expected = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
    if worker.a.manifests.file_hash(release.HUMAN/"human.npy") != expected or plan["noises"]["cifar100n"]["observed_sha256"] != expected:
        raise ValueError("Changed human annotations")
    if not (ROOT/"inputs").exists():
        (ROOT/"inputs").symlink_to(release.ROOT/"inputs", target_is_directory=True)
    eligible = np.load(ROOT/"inputs/eligible.npy")
    np.testing.assert_array_equal(eligible, np.load(release.P/"cifar100_published_controls_45k_20261129/inputs/global_rows.npy"))
    with np.load(PC/"verified.npz") as gate:
        if str(gate["source_sha"]) != "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92" or worker.a.manifests.file_hash(PC/"edges.npz") != str(gate["edge_sha"]):
            raise ValueError("Changed published radius graph")
    tasks = [dict(t, id=f"{t['condition']}_{m}", method=m) for m in (SUPPORT, UNIT) for t in plan["tasks"]]
    plan.update(methods=[SUPPORT, UNIT], tasks=tasks, requested_evaluations=400)
    worker.write(ROOT/"plan.json", plan)
    toy = radius_graph((np.array([0,0,1,1,1,2,2,2,3,3]), np.array([0,1,0,1,2,1,2,3,2,3])), 4)
    np.testing.assert_array_equal(weights(toy,np.array([0,2,1,3]),1,SUPPORT), [0,2,1,2])
    np.testing.assert_array_equal(weights(toy,np.array([0,2,1]),1,SUPPORT), [0,1,1])
    np.testing.assert_array_equal(weights(toy,np.array([0,1]),1,SUPPORT), [0,1])
    np.testing.assert_array_equal(weights(toy,np.array([0,2,1]),1,UNIT), [0,1,1])


def order_dir(method, condition):
    return ROOT/"orders"/f"{condition}_{method}"


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data.items())


def load():
    plan = worker.checked_plan(ROOT)
    arrays, eligible, cfg = worker.load_data(ROOT, plan)
    return plan, arrays, eligible, cfg


def get_oracle(plan, condition, eligible):
    noise = plan["noises"][condition]
    return worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])


def acquire(method, condition, passthrough=False):
    plan, arrays, eligible, cfg = load()
    features = np.asarray(arrays["train.features"][eligible])
    normalized = worker.a.unit_features(features)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(normalized), torch.zeros(len(eligible),dtype=torch.long))
    base, count = release.released_selector(features)
    with np.load(PC/"edges.npz") as edges:
        graph = radius_graph(edges["edges"], len(eligible))
    local = np.empty(0, dtype=np.int64)
    known = local.copy()
    remaining = np.arange(len(eligible))
    rng = np.random.RandomState(0)
    oracle = get_oracle(plan, condition, eligible)
    full = (method, condition) in ANCHORS or passthrough
    if not full and "a5000" not in torch.cuda.get_device_name().lower():
        raise ValueError("Replay geometric certificates on an A5000, the original selection device")
    folder = ROOT/"parity" if passthrough else order_dir(method,condition)
    if not full:
        folder = ROOT/"certified"/folder.name
    for b in ([100,200] if passthrough else plan["budgets"]):
        query = folder/f"query_{b:04d}"
        query.mkdir(parents=True, exist_ok=True)
        record = query/"history.npz"
        frozen = (archive(order_dir(method,"clean")/query.name/"history.npz") if not full else None)
        common = release.ROOT/"trajectories"/f"clean_{release.METHOD}"/query.name
        if b == 100 or record.exists():
            h = archive(release.ROOT/"released_first_batch.npz" if b == 100 else record)
            candidate = rng.permutation(remaining)[:count(len(local),100,35000)]
            np.testing.assert_array_equal(candidate, h["candidate"])
            picked = h["picked"]
            width, temp = (1.,1.) if b == 100 else (h["bandwidth"],h["temperature"])
            key = "cold" if b == 100 else str(h["weight_sha"])
        else:
            if passthrough and not (query/"probe").exists():
                (query/"probe").symlink_to(common/"probe", target_is_directory=True)
            trace = {}
            cls = selector(base, graph, "margin" if passthrough else method, trace, anchor=frozen)
            picked,candidate,width,temp = release.choose(cls,count,rng,features,normalized,dataset,cfg,local,known,remaining,query)
            key = "margin" if passthrough else trace["weight_sha"]
        if len(np.unique(picked)) != 100 or not np.isin(picked,candidate).all() or np.isin(picked,local).any():
            raise ValueError("Invalid purchase batch")
        y = oracle.query(eligible[picked])
        data = dict(previous=local, picked=picked, candidate=candidate, answers=y, bandwidth=width, temperature=temp, weight_sha=key)
        if frozen is not None:
            check_same(data,frozen)
        if passthrough:
            previous = archive(common/"history.npz")
            for k in ("previous","picked","candidate","answers","bandwidth","temperature"):
                np.testing.assert_array_equal(data[k],previous[k])
        if record.exists():
            previous = archive(record)
            for k in data:
                np.testing.assert_array_equal(data[k],previous[k])
        else:
            worker.study.save_npz(record, **data)
        local = np.r_[local,picked]
        known = np.r_[known,y]
        remaining = np.setdiff1d(remaining,picked)
        torch.cuda.empty_cache()
        print(condition,method,b,"full" if full else "geometry-verified replay",flush=True)
    worker.write(folder/"complete.json", dict(method=method,condition=condition,rows=len(local),actual_release_greedy=full,
                                           device=torch.cuda.get_device_name()))


def check_same(a,b):
    for k in ("previous","picked","candidate","weight_sha"):
        np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_allclose(a["bandwidth"],b["bandwidth"],rtol=2e-6,atol=1e-7)


def check_anchors():
    for b in range(100,2001,100):
        path = Path(f"query_{b:04d}/history.npz")
        check_same(archive(order_dir(SUPPORT,"clean")/path), archive(order_dir(SUPPORT,"cifar100n")/path))
    worker.write(ROOT/"anchor_check.json", dict(rounds=20,method=SUPPORT))


def observed_history(task,plan,eligible):
    directory = order_dir(task["method"],task["condition"])
    if (task["method"],task["condition"]) not in ANCHORS:
        directory = ROOT/"certified"/directory.name
        if "a5000" not in worker.source.read(directory/"complete.json")["device"].lower():
            raise ValueError("Missing same-device geometric certificate")
    canonical = order_dir(task["method"],"clean")
    complete = worker.source.read(directory/"complete.json")
    if complete["rows"] != 2000 or not (ROOT/"anchor_check.json").exists():
        raise ValueError("Unverified release history")
    oracle = get_oracle(plan,task["condition"],eligible)
    local = np.empty(0,dtype=np.int64)
    known = local.copy()
    for b in plan["budgets"]:
        p = Path(f"query_{b:04d}/history.npz")
        h = archive(directory/p)
        check_same(h,archive(canonical/p))
        np.testing.assert_array_equal(h["previous"], local)
        picked = h["picked"]
        y = oracle.query(eligible[picked])
        np.testing.assert_array_equal(y,h["answers"])
        local = np.r_[local,picked]
        known = np.r_[known,y]
    if len(np.unique(local)) != 2000:
        raise ValueError("Repeated purchases")
    return eligible[local], known


def write_table(path,rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as handle:
        out = csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def evaluate(index, run_all=False):
    plan, arrays, eligible, _ = load()
    task = plan["tasks"][index]
    c,m = task["condition"],task["method"]
    rows,y = observed_history(task,plan,eligible)
    prior = worker.source.read(ROOT/"inputs/prior_fits.json")
    if run_all:
        cold = release.ROOT/"trajectories"/f"{c}_{release.METHOD}"/"budget_0100/metrics.json"
        archived = worker.source.read(cold)
        key = worker.study.membership_key(rows[:100],y[:100])
        if (archived["membership_key"],archived["annotation_budget"],archived["full_test_count"]) != (key,100,10000):
            raise ValueError("Published cold checkpoint differs from the promoted path")
        prior[key] = archived["classifier_result"]
    directory = ROOT/"trajectories"/task["id"]
    descriptor = worker.source.read(ROOT/"inputs/provenance.json")
    truth = np.load(descriptor["files"]["test.labels"])
    train = worker.a.unit_features(arrays["train.features"][rows])
    test = worker.a.unit_features(arrays["test.features"])
    records = []
    for b in plan["budgets"]:
        pred,nearest = worker.evaluate.one_nn(train[:b],y[:b],test,device="cpu")
        key = worker.study.membership_key(rows[:b],y[:b])
        if len(truth)!=10000:
            raise ValueError("Unexpected original test size")
        rec = dict(condition=c,method=m,budget=b,seed=0,one_nn=float(100*np.mean(pred==truth)),membership_key=key,
                   annotation_sha256=plan["noises"][c]["observed_sha256"])
        if b in FIVE or run_all:
            with worker.lock(ROOT/"fit_locks"/f"{key}.lock"):
                r = worker.evaluate.checkpoint(ROOT,directory/f"budget_{b:04d}",plan,task,arrays,rows[:b],y[:b],
                                               eligible[~np.isin(eligible,rows[:b])],prior)
            if (r["id"],r["membership_key"],r["annotation_budget"],r["full_test_count"]) != (task["id"],key,b,10000):
                raise ValueError("Native classifier fit failed membership audit")
            with np.load(r["predictions_1nn"]) as cached:
                np.testing.assert_array_equal(cached["test_sample_ids"],arrays["test.sample_ids"])
                index = {row:i for i,row in enumerate(rows[:b])}
                native = np.array([index[row] for row in cached["nearest_train_rows"]])
                np.testing.assert_array_equal(cached["predictions"],y[native])
            diff = native != nearest
            if diff.any():
                # Recompute both winners' cosines in float64. Accept only near ties.
                gap = np.einsum("ij,ij->i",test[diff].astype(float),
                                train[native[diff]].astype(float)-train[nearest[diff]].astype(float))
                if np.max(np.abs(gap)) > 2e-5:
                    raise ValueError("CPU and native 1NN chose different non-tied neighbors")
            np.testing.assert_allclose(100*np.mean(y[native]==truth),r["accuracy_1nn_percent"],rtol=0,atol=1e-8)
            np.testing.assert_allclose(rec["one_nn"],r["accuracy_1nn_percent"],rtol=0,atol=.02000001)
            worker.write(directory/f"budget_{b:04d}/nn_check.json",dict(near_tied_owners=int(diff.sum()),
                         native_accuracy=r["accuracy_1nn_percent"],cpu_accuracy=rec["one_nn"]))
        records.append(rec)
    write_table(directory/"one_nn.csv",records)


def collect():
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT/"inputs/eligible.npy")
    fitted,nn = [],[]
    for t in plan["tasks"]:
        directory = ROOT/"trajectories"/t["id"]
        rows,y = observed_history(t,plan,eligible)
        with (directory/"one_nn.csv").open() as f:
            records = list(csv.DictReader(f))
        if [int(r["budget"]) for r in records] != plan["budgets"]:
            raise ValueError("Missing a cosine 1NN checkpoint")
        for r in records:
            b = int(r["budget"])
            key = worker.study.membership_key(rows[:b],y[:b])
            if r["membership_key"]!=key or r["annotation_sha256"]!=plan["noises"][t["condition"]]["observed_sha256"]:
                raise ValueError("Changed observation vector or classifier membership")
            nn.append(r)
            metrics = directory/f"budget_{b:04d}/metrics.json"
            if b not in FIVE and not metrics.exists():
                continue
            fit = worker.source.read(metrics)
            if (fit["membership_key"],fit["id"],fit["full_test_count"],fit["annotation_budget"]) != (key,t["id"],10000,b):
                raise ValueError("Changed exported fit")
            audit = worker.source.read(directory/f"budget_{b:04d}/nn_check.json")
            np.testing.assert_allclose(audit["native_accuracy"],fit["accuracy_1nn_percent"],rtol=0,atol=1e-8)
            np.testing.assert_allclose(audit["cpu_accuracy"],float(r["one_nn"]),rtol=0,atol=1e-8)
            fitted.append(dict(r,one_nn=audit["native_accuracy"],mlp=fit["classifier_accuracy_percent"]))
    write_table(ROOT/"one_nn.csv",nn)
    write_table(ROOT/"accuracy.csv",fitted)
    print("Audited checkpoints",len(fitted),len(nn),flush=True)


if __name__ == "__main__":
    use_copied_inputs(worker.evaluate.inputs)
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode", choices=["prepare","parity","anchors","check","certify","evaluate","extended","collect"])
    args.add_argument("index",type=int,nargs="?",default=0)
    arg = args.parse_args()
    if arg.mode=="prepare": prepare()
    elif arg.mode=="parity": acquire("margin","clean",True)
    elif arg.mode=="anchors": acquire(*ANCHORS[arg.index])
    elif arg.mode=="check": check_anchors()
    elif arg.mode=="certify":
        task=worker.checked_plan(ROOT)["tasks"][arg.index]
        if (task["method"],task["condition"]) not in ANCHORS:
            acquire(task["method"],task["condition"])
    elif arg.mode=="collect": collect()
    else: evaluate(arg.index,run_all=arg.mode=="extended")
