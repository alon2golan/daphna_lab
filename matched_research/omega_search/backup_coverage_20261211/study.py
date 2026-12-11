"""Cold-start two-representative facility location with frozen laboratory implementations."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

PROJECT = Path("/cs/labs/daphna/tomn/projects")
ROOT = Path(__file__).resolve().parent
BANKS = ("byol", "simclr", "imagenet50")
CASES = ("clean", "sym20", "sym30", "sym40", "sym50")
METHOD = "two_representative"
KERNEL_SHA = {"byol": "31f8c13336b52bd31cca6c21abf9dc4ecc39d13283243d4dc6581a8206fffb4f",
              "simclr": "aeb9b37305ee7f156c8b873f46237b7830b7fc21d2a99a539915645547692bea",
              "imagenet50": "db88b0df5597073d953f1d72a7375c11a4d3b63aa8bb613854d340f650593516"}
SELECTOR_SHA = "e0e8fd4928f586b7e67205992d2c0684859f0b8f6cd548cc4ae5a5afab8ca0d7"
EVALUATOR_SHA = "2fb1fd8ecc383dd378cbed428e41db0714bf082d23617c15fbe802e9093782d3"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tiny_replay(greedy):
    rng = np.random.default_rng(17)
    for matrix in (rng.uniform(.2,1,(17,17)), rng.integers(0,4,(14,14)).astype(float), np.ones((6,6))):
        for weight in (0., .5):
            picked = []
            for _ in range(len(matrix)):
                scores = []
                for candidate in range(len(matrix)):
                    padded = np.vstack((np.zeros((2,len(matrix))), matrix[picked+[candidate]]))
                    top = np.sort(padded, axis=0)[-2:]
                    scores.append(-np.inf if candidate in picked else (top[1]+weight*top[0]).sum())
                picked.append(int(np.argmax(scores)))
            np.testing.assert_array_equal(greedy(matrix, [], len(matrix), weight), picked)


def acquire(bank):
    import dense_backup
    if digest(dense_backup.__file__) != SELECTOR_SHA:
        raise ValueError("Changed exact selector")
    tiny_replay(dense_backup.greedy)
    archive = PROJECT / "imagenet50_covsplit_20261208" if bank == "imagenet50" else PROJECT / "cifar100_covsplit_20261208" / bank
    if bank == "byol":
        matrix_path = Path(json.loads((archive/"plan.json").read_text())["geometry"]) / "rbf.npy"
        reference = np.load(PROJECT / "cifar100_broadcast_margin_20261129/sparse/cache/first.npy")
    else:
        matrix_path = archive / "geometry/rbf.npy"
        condition = "clean" if bank == "imagenet50" else "geometry"
        with np.load(archive / "orders" / condition / "maxherding.npz") as ref:
            reference = ref["local"][:100]
    if digest(matrix_path) != KERNEL_SHA[bank]:
        raise ValueError("Changed full-pool native Gaussian matrix")
    matrix = np.load(matrix_path, mmap_mode="r")
    eligible = np.load(archive / "inputs/eligible.npy")
    if matrix.shape != (len(eligible),len(eligible)) or matrix.dtype != np.float32:
        raise ValueError("Wrong training geometry")
    unit = dense_backup.greedy(matrix, [], 100, 0.)
    np.testing.assert_array_equal(unit, reference)
    print(bank, "all 100 MaxHerding reference purchases reproduced", flush=True)
    order = dense_backup.greedy(matrix, [], 1400, .5, progress=True)
    if unit[0] != order[0] or len(np.unique(order)) != 1400:
        raise ValueError("Invalid empty-start two-representative order")
    root = ROOT / bank
    target = root / "orders" / f"{METHOD}.npz"
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, local=order, rows=eligible[order])
    if target.exists():
        with np.load(target) as old:
            np.testing.assert_array_equal(old["local"],order)
            np.testing.assert_array_equal(old["rows"],eligible[order])
    os.replace(tmp,target)
    (root/"order_audit.json").write_text(json.dumps(dict(bank=bank,n=len(eligible),kernel_sha256=KERNEL_SHA[bank],
        selector_sha256=SELECTOR_SHA,maximum_reference_replay=100,first_purchase=int(order[0]),
        first_100_overlap=len(set(order[:100])&set(unit)),order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()),indent=2)+"\n")


def task_list(bank):
    return [(c,METHOD) for c in (CASES if bank=="imagenet50" else (*CASES,"cifar100n"))]


def evaluate(bank,stage,index):
    import evaluation as native
    if digest(native.__file__) != EVALUATOR_SHA:
        raise ValueError("Changed native pilot evaluator")
    native.CAMPAIGN = ROOT
    native.tasks = task_list
    if stage=="prepare":
        native.prepare(bank)
    elif stage=="fit":
        native.fit(bank,index)
    else:
        root = ROOT/bank/"evaluation"
        results = []
        for case,method in task_list(bank):
            with np.load(root/"orders"/case/f"{method}.npz") as h:
                rows, known = h["rows"],h["known"]
            with (root/"trajectories"/f"{case}_{method}"/"accuracy.csv").open() as f:
                cells = list(csv.DictReader(f))
            if [int(r["budget"]) for r in cells] != list(native.BUDGETS):
                raise ValueError("Missing budget")
            for r,b in zip(cells,native.BUDGETS):
                if (r["method"],r["condition"],int(r["seed"]),r["membership_key"],int(r["test_count"])) != (
                    method,case,0,native.worker.study.membership_key(rows[:b],known[:b]),2500 if bank=="imagenet50" else 10000):
                    raise ValueError("Changed native checkpoint")
                results.append(dict(bank=bank,**r))
        native.save_csv(root.parent/"accuracy.csv",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",choices=BANKS)
    parser.add_argument("stage",choices=("order","prepare","fit","export"))
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    acquire(args.bank) if args.stage=="order" else evaluate(args.bank,args.stage,args.index)
