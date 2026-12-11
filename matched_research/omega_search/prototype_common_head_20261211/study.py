"""Score the identical frozen local-prototype classifier across genuine acquisitions."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
P = Path("/cs/labs/daphna/tomn/projects")
MAX = P / "prototype_maxherding_20261211"
sys.path[:0] = [str(MAX), str(MAX / "confirmation")]
from fresh import fixed_orders
from maxhead import PROTO, membership, read_order, t, write_csv


def released_order(bank, case, eligible, observed):
    if bank == "byol":
        folder = P / "cifar100_published_uherding_byol_20261203/trajectories" / (case+"_released_uherding_byol")
        previous = []
        for budget in t.BUDGETS:
            with np.load(folder / f"query_{budget:04d}/history.npz") as rows:
                np.testing.assert_array_equal(rows["previous"], previous)
                selected = rows["picked"]
                np.testing.assert_array_equal(rows["answers"], observed[selected])
                previous.extend(selected.tolist())
        return np.asarray(previous)
    path = P / "prototype_paper_controls_20261211" / bank / "orders" / case / "released_uherding.npz"
    with np.load(path) as rows:
        picked = rows["local"]
        np.testing.assert_array_equal(rows["rows"], eligible[picked])
        np.testing.assert_array_equal(rows["known"], observed[picked])
    return picked


def score(bank):
    _, src, _, eligible, annotations, observations, truth = t.archive(bank)
    frozen = t.original(False)
    folder = MAX / bank / "geometry" if bank == "imagenet50" else PROTO / "confirmation" / bank / "geometry"
    certificate = t.read(folder / "manifest.json")["files"]
    files = [folder / ("local_" + kind + ".npy") for kind in ("train","test")]
    for path in files:
        assert t.sha(path) == certificate[path.name]
    train, test = [np.load(path, mmap_mode="r") for path in files]
    fixed = fixed_orders(bank, src, eligible)
    records = []
    for case, labels in observations.items():
        orders = {**fixed, "uherding":read_order(bank, src, case, "uherding", eligible),
                  "released_uherding":released_order(bank, case, eligible, labels)}
        for method, order in orders.items():
            assert len(np.unique(order)) == len(order) == 1400 and order.min() >= 0 and order.max() < len(train)
            for budget in t.BUDGETS:
                ids = order[:budget]
                predicted = frozen["predict"](train, test, ids, labels[ids])
                records.append(dict(bank=bank, condition=case, budget=budget, seed=0,
                                    annotation_sha256=annotations[case][1], method=method,
                                    membership_key=membership(eligible[ids], labels[ids]), test_count=len(truth),
                                    accuracy=100*np.mean(predicted == truth)))
    out = ROOT / bank
    out.mkdir(exist_ok=True)
    write_csv(out / "accuracy.csv", records)


if __name__ == "__main__":
    score(sys.argv[1])
