"""Run the preregistered local learning-progress vote on independent annotations."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
LIB = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from progress import check, pool_weights
sys.path.insert(0, str(LIB / "directional_label_weight_20261212/fresh_simclr"))

ARMS = ["progress_pc", "permuted_progress_pc"]


def acquire(arm):
    from acquire_local import CACHE, DATA, ORDERED, checked_inputs, gaussian_batch, publish, sha
    check()
    rows, cases = checked_inputs()
    audit = json.loads((LIB/"directional_label_weight_20261212/fresh_simclr/replay.json").read_text())
    parent = DATA/"orders/probcover.npy"
    assert audit["parents"]["probcover"]["matching_selections"] == 1400
    assert sha(parent) == audit["parents"]["probcover"]["order_sha256"]
    assert sha(CACHE/"balls.npz") == audit["ball_sha256"]
    edges = sparse.load_npz(CACHE/"balls.npz")
    kernel = np.load(DATA/"kernel.npy",mmap_mode="r")
    first = np.load(parent)[:100]
    (HERE/"orders").mkdir(exist_ok=True)
    for case in ORDERED:
        labels = cases[case][2]
        dest = HERE/"orders"/f"{case}_{arm}.npz"
        ids = first.copy()
        if dest.exists():
            with np.load(dest) as saved:
                ids = saved["local"]
                np.testing.assert_array_equal(saved["rows"],rows[ids])
                np.testing.assert_array_equal(saved["known"],labels[ids])
        np.testing.assert_array_equal(ids[:100],first)
        assert len(ids) == len(np.unique(ids)) and len(ids)%100 == 0
        covered = (edges[ids].getnnz(axis=0) > 0).astype(float)
        while len(ids)<1400:
            weight = pool_weights(kernel,ids,labels[ids],arm=="permuted_progress_pc")
            new = np.asarray(gaussian_batch(edges,covered,ids.tolist(),weight,100))
            assert len(np.unique(new)) == 100 and not np.intersect1d(new,ids).size
            ids = np.r_[ids,new]
            publish(dest,ids,rows,labels)
        print(case,arm,len(ids),flush=True)


def report():
    import score_local as scoring
    paths = list(HERE.glob("*_scores.csv"))
    if not paths:
        return
    rows = scoring.wide(pd.concat(pd.read_csv(path) for path in paths))
    refs = scoring.wide(scoring.native.original_checks("cifar"))
    pairs = scoring.compare(rows,refs,ARMS[:1],{ARMS[0]:ARMS[1:]})
    if len(pairs):
        scoring.write(pairs,HERE/"paired.csv")
        scoring.write(scoring.summarize(pairs),HERE/"summary.csv")
    print(rows.mlp.count(),"native and",rows.one_nn.count(),"nearest-neighbor scores")


if __name__=="__main__":
    command, *args = sys.argv[1:]
    if command=="report":
        report()
    else:
        arm, = args
        if arm not in ARMS or command not in ("acquire","score"):
            raise ValueError((command,arm))
        if command=="acquire":
            acquire(arm)
        else:
            import score_local as scoring
            scoring.HERE=HERE
            scoring.assess(arm)
