"""Rerun the actual released greedy selector on fresh, ordinarily purchased annotations."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

import study as intervention


ROOT = Path(__file__).resolve().parent
SOURCE = intervention.ROOT
METHODS = (intervention.SUPPORT, intervention.UNIT)
DRAWS = (20261231, 20270101)
TASKS = [(method, "asym40", ROOT/method/"primary"/str(draw)) for method in METHODS for draw in DRAWS]
TASKS.append((intervention.UNIT, "cifar100n", ROOT/intervention.UNIT/"human_geometry"))


def run(index):
    for name, digest in {
        "study.py": "06f473c5c38825526e3a9ece7f651cd6b327e0abf392c670f18abeba9618446b",
        "intervention.py": "ec1a62880f1ca91c283f4de86d8473c5a9e0f1fa98842c51c8d415f94f3b4b47",
    }.items():
        if hashlib.sha256((Path(intervention.__file__).resolve().parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed published weight-only runner {name}")
    intervention.release.verified_source()
    method, condition, dest = TASKS[index]
    intervention.ROOT = dest
    intervention.ANCHORS = [(method, condition)]
    intervention.acquire(method, condition)
    folder = intervention.order_dir(method, condition)
    if not intervention.worker.source.read(folder/"complete.json")["actual_release_greedy"]:
        raise ValueError("The full released greedy selector must run on this fold")
    rows = []
    for b in range(100, 2001, 100):
        p = Path(f"query_{b:04d}/history.npz")
        new = intervention.archive(folder/p)
        anchor = intervention.archive(SOURCE/"orders"/f"clean_{method}"/p)
        intervention.check_same(new, anchor)
        rows.append(dict(method=method, condition=condition, fold=dest.name, budget=b,
                         candidates=len(new["candidate"]), bandwidth=float(new["bandwidth"]),
                         temperature=float(new["temperature"]),
                         new_batch_sha256=hashlib.sha256(np.asarray(new["picked"], dtype="<i8").tobytes()).hexdigest(),
                         weight_sha256=str(new["weight_sha"])))
    intervention.write_table(dest/"recomputed_geometry.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(TASKS)))
    run(parser.parse_args().index)
