"""Score frozen calibrated and balanced ProbCover orders with archived native heads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from native import worker, HUMAN, HUMAN_HASH
from snapshot_io import use_copied_inputs

PROJECT = Path("/cs/labs/daphna/tomn/projects")
CAMPAIGN = PROJECT/"covherding_balanced_coverage_20261211"
ARCHIVE = {"byol":PROJECT/"cifar100_uncertain_uncovered_20261203",
           "simclr":PROJECT/"cifar100_covsplit_20261208/simclr",
           "imagenet50":PROJECT/"imagenet50_covsplit_20261208"}
ARMS = ("pc_calibrated", "pc_balanced_coverage")
CONDITIONS = ("clean", "sym20", "sym30", "sym40", "sym50", "asym40")
BUDGETS = (100, 400, 800, 1400)
IMAGE_GRID_HASH = "9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"


def tasks(bank):
    conditions = CONDITIONS if bank == "imagenet50" else (*CONDITIONS, "cifar100n")
    return [(c, m) for c in conditions for m in ARMS]


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def order(bank, arm, eligible):
    path = CAMPAIGN/bank/"orders"/(arm+".npz")
    with np.load(path, allow_pickle=False) as f:
        local, rows = f["local"], f["rows"]
    assert local.dtype.kind in "iu" and len(np.unique(local)) == len(local) == 1400
    assert local.min() >= 0 and local.max() < len(eligible)
    np.testing.assert_array_equal(eligible[local], rows)
    return local, rows


def prepare(bank):
    src = ARCHIVE[bank]
    root = CAMPAIGN/bank/"evaluation"
    root.mkdir(exist_ok=True, parents=True)
    dest = root/"inputs"
    if not dest.exists():
        dest.symlink_to((src/"inputs").resolve(), target_is_directory=True)
    assert dest.resolve() == (src/"inputs").resolve()
    if bank == "imagenet50":
        assert worker.a.manifests.file_hash(dest/"eligible.npy") == "1177350899915a39aeb691ff6b823873f9dcd4ed9bfeaae149427eb245570f3e"
        assert worker.a.manifests.file_hash(dest/"validation.npy") == "0e6ef6df9cd7c9f1c61f7cc8c0c3364bffa4638d33f5b40d068f7dfba62293aa"
        for name, sha in read(dest/"bank_hashes.json").items():
            assert worker.a.manifests.file_hash(dest/"bank"/name) == sha
        noise_paths = {c:(dest/f"{c}.npy",h) for c,h in read(dest/"annotation_hashes.json").items()}
    else:
        plan = worker.checked_plan(src)
        assert (plan["seed"],plan["epochs"],plan["eligible_count"],plan["test_count"]) == (0,300,45000,10000)
        provenance = read(dest/"provenance.json")
        for k in ("train.features","train.labels","test.features","test.labels"):
            assert worker.a.manifests.file_hash(provenance["files"][k]) == provenance["sha256"][k]
        np.testing.assert_array_equal(np.load(provenance["files"]["train.labels"]), np.load(HUMAN/"clean.npy"))
        assert plan["noises"]["cifar100n"]["observed_sha256"] == worker.a.manifests.file_hash(HUMAN/"human.npy") == HUMAN_HASH
        noise_paths = {c:(Path(v["observed_path"]),v["observed_sha256"]) for c,v in plan["noises"].items()}

    eligible = np.load(dest/"eligible.npy")
    for c,m in tasks(bank):
        local, rows = order(bank,m,eligible)
        noise, sha = noise_paths[c]
        assert worker.a.manifests.file_hash(noise) == sha
        known = np.load(noise)[rows]
        out = root/"orders"/c/(m+".npz")
        out.parent.mkdir(exist_ok=True,parents=True)
        worker.study.save_npz(out,local=local,rows=rows,known=known)
    print(bank, len(tasks(bank)), "aligned trajectories", flush=True)


def fit(bank, index):
    src = ARCHIVE[bank]
    root = CAMPAIGN/bank/"evaluation"
    c, m = tasks(bank)[index]
    folder = root/"trajectories"/f"{c}_{m}"
    with np.load(root/"orders"/c/(m+".npz")) as h:
        rows, known = h["rows"], h["known"]
    np.testing.assert_array_equal(rows, order(bank,m,np.load(root/"inputs/eligible.npy"))[1])
    if bank == "imagenet50":
        import grid
        raw = Path(grid.__file__).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == IMAGE_GRID_HASH
        check = "assert len(rows) == 2000 or"
        assert raw.decode().count(check) == 1
        namespace = dict(grid.__dict__)
        exec(compile(raw.decode().replace(check,"assert len(rows) == 1400 or"),grid.__file__,"exec"),namespace)
        namespace.update(ROOT=root, BUDGETS=BUDGETS, task=lambda i:tasks(bank)[i])
        namespace["fit"](index)
        return

    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(src)
    arrays, eligible, cfg = worker.load_data(src,plan)
    assert cfg.OPTIM.MAX_EPOCH == 300 and cfg.RNG_SEED == 0
    noise = plan["noises"][c]
    verify_y = worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]).query(rows)
    np.testing.assert_array_equal(known, verify_y)
    task = dict(id=f"{c}_{m}",method=m,condition=c,noise_type=noise["type"],noise_rate=noise["requested_rate"])
    results = []
    for b in BUDGETS:
        selected, y = rows[:b], known[:b]
        key = worker.study.membership_key(selected,y)
        with worker.lock(root/"fit_locks"/(key+".lock")):
            score = worker.evaluate.checkpoint(root,folder/f"budget_{b:04d}",plan,task,arrays,selected,y,
                                               eligible[~np.isin(eligible,selected)],{})
        assert score["membership_key"] == key and score["full_test_count"] == 10000
        results.append(dict(condition=c,method=m,budget=b,seed=0,annotation_sha256=noise["observed_sha256"],
                            membership_key=key,mlp=score["classifier_accuracy_percent"],
                            one_nn=score["accuracy_1nn_percent"],test_count=10000))
        save_csv(folder/"accuracy.csv",results)


def collect(bank):
    root = CAMPAIGN/bank/"evaluation"
    all_rows = []
    for c,m in tasks(bank):
        with np.load(root/"orders"/c/(m+".npz")) as data:
            ids, y = data["rows"],data["known"]
        with (root/"trajectories"/f"{c}_{m}"/"accuracy.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["budget"]) for r in rows] == list(BUDGETS)
        for r,b in zip(rows,BUDGETS):
            assert (r["method"],r["condition"],r["seed"]) == (m,c,"0")
            assert r["membership_key"] == worker.study.membership_key(ids[:b],y[:b])
            assert int(r["test_count"]) == (2500 if bank == "imagenet50" else 10000)
            all_rows.append(dict(bank=bank,**r))
    save_csv(root.parent/"accuracy.csv", all_rows)
    indexed={(r["condition"],r["method"],r["budget"]):r for r in all_rows}
    pairs=[]
    for r in all_rows:
        if r["method"] == ARMS[1]:
            a = indexed[r["condition"],ARMS[0],r["budget"]]
            assert a["annotation_sha256"] == r["annotation_sha256"]
            pairs.append(dict(bank=bank,condition=r["condition"],budget=r["budget"],seed=0,reference=ARMS[0],method=ARMS[1],
                              mlp=float(r["mlp"]),reference_mlp=float(a["mlp"]),mlp_gain=float(r["mlp"])-float(a["mlp"]),
                              one_nn=float(r["one_nn"]),reference_one_nn=float(a["one_nn"]),one_nn_gain=float(r["one_nn"])-float(a["one_nn"])))
    save_csv(root.parent/"paired.csv",pairs)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("bank",choices=ARCHIVE)
    cli.add_argument("stage",choices=("prepare","fit","collect"))
    cli.add_argument("index",type=int,nargs="?")
    a=cli.parse_args()
    fit(a.bank,a.index) if a.stage == "fit" else globals()[a.stage](a.bank)
