"""Independently replay the first differing selection using only training features."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
sys.path[:0] = [str(HERE.parent), str(PROJECT / "covherding_balanced_coverage_20261211")]
from geometry import source, sha
from weight import score


def explain(bank):
    dest = HERE / bank
    meta = json.loads((dest / "order_audit.json").read_text())
    _, feature, eligible, graph_path, graph, _ = source(bank)
    assert meta["feature_sha256"] == feature
    assert meta["eligible_sha256"] == sha(eligible)
    assert meta["ball_sha256"] == sha(graph_path)
    rows = np.load(eligible)
    near_path = PROJECT / "npc_region_agreement_20261212" / bank / "neighbors.npy"
    assert sha(near_path) == meta["neighbors_sha256"]
    near = np.load(near_path)
    orders = {}
    for m in ["unit", "shared_pc"]:
        with np.load(dest / "orders" / f"{m}.npz") as history:
            np.testing.assert_array_equal(rows[history["local"]], history["rows"])
            assert hashlib.sha256(history["rows"].astype("<i8").tobytes()).hexdigest() == meta["arms"][m]["order_sha256"]
            orders[m] = history["local"]
    pos = int(np.flatnonzero(orders["unit"] != orders["shared_pc"])[0])
    start = pos//100*100
    prefix = orders["unit"][:pos]
    np.testing.assert_array_equal(orders["shared_pc"][:pos], prefix)
    covered = np.zeros(len(rows), dtype=bool)
    covered[graph[prefix[:start]].indices] = True
    omega = score(graph, covered, prefix[:start], near)
    covered[graph[prefix[start:]].indices] = True
    count = graph @ (~covered).astype(np.int64)
    votes = graph @ (omega * ~covered)
    report = []
    for name, gains in [("unit", count), ("shared_pc", votes)]:
        chosen = int(orders[name][pos])
        assert np.isclose(gains[chosen], gains.max(), atol=1e-10, rtol=0)
        targets = graph[chosen].indices
        targets = targets[~covered[targets]]
        assert len(targets) == count[chosen]
        np.testing.assert_allclose(omega[targets].sum(), votes[chosen], rtol=0, atol=1e-9)
        report.append(dict(bank=bank, selection=pos+1, method=name, image_id=int(rows[chosen]),
                           newly_covered=int(count[chosen]), weighted_gain=float(votes[chosen]),
                           tied_at_best=int(np.isclose(gains, gains.max(), atol=1e-10, rtol=0).sum())))
    print(report, flush=True)
    with (dest/"first_choice.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(report[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(report)


if __name__ == "__main__":
    for bank in ("simclr", "byol", "imagenet50"):
        explain(bank)
