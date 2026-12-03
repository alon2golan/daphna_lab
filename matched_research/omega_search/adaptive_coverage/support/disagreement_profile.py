"""Measure whether disputed neighboring purchases repeatedly name the same rival."""
import argparse

import numpy as np

import run
from nearest import write
from rivals import count_pairs, overlapping_pairs, repeat_probability
from weight import radius_graph


def measure(graph, selected, labels):
    # A center pair that reaches 30 shared targets contributes exactly once.
    left, right = overlapping_pairs(graph, selected)
    counts, disagree = count_pairs(left, right, labels, 100)
    rate = repeat_probability(counts)
    halves = []
    for parity in (0,1):
        mask = (left%2==parity) & (right%2==parity)
        table, _ = count_pairs(left[mask], right[mask], labels, 100)
        halves.append(table)
    first, second = halves
    a, b = first.sum(1), second.sum(1)
    shared = (a>0) & (b>0)
    weight = np.minimum(a[shared], b[shared])
    agreement = (first[shared] * second[shared]).sum(1) / (a[shared]*b[shared])
    cross = float(np.average(agreement, weights=weight)) if weight.size else np.nan
    return dict(pairs=len(left), disputed=disagree, dispute_fraction=disagree/max(1,len(left)),
                rival_collision=rate, split_rival_collision=cross,
                split_classes=int(shared.sum()), split_pair_weight=int(weight.sum()))


def collect():
    plan = run.worker.checked_plan(run.ROOT)
    eligible = np.load(run.ROOT / "inputs/eligible.npy")
    with np.load(run.PC / "edges.npz") as archive:
        graph = radius_graph(archive["edges"], len(eligible))
    results = []
    for condition in run.CASES:
        noise = plan["noises"][condition]
        for method in (run.HARD, run.SOFT):
            with np.load(run.history_file(condition,method)) as data:
                local, rows = data["local"], data["rows"]
                np.testing.assert_array_equal(eligible[local], rows)
            labels = run.worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"]).query(rows)
            for b in (400, 800, 1200, 1600, 2000):
                results.append(dict(condition=condition, method=method, budget=b,
                                    annotation_sha256=noise["observed_sha256"],
                                    **measure(graph, local[:b], labels[:b])))
    write(run.ROOT / "disagreement_profile.csv", results)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
