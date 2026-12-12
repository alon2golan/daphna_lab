"""Compare a centered class-indicator prototype with its frozen ordinary parent."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from measure import BUDGETS, FOUR, geometry, inputs, intervals, membership, store


def class_vectors(features, labels, total_classes):
    classes, inverse = np.unique(labels, return_inverse=True)
    sums = np.zeros((len(classes), features.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, features)
    centered = sums - features.sum(axis=0, dtype=np.float64) / total_classes
    norms = np.linalg.norm(centered, axis=1)
    if np.any(norms == 0):
        raise ValueError("An observed centered class has zero norm")
    return classes, centered / norms[:, None]


def check_formula():
    vectors = np.array([[1., 0.], [0., 1.], [1., 1.]])
    labels = np.array([0, 0, 2])
    c, scores = class_vectors(vectors, labels, 3)
    np.testing.assert_array_equal(c, [0, 2])
    direct = (np.equal(labels[:, None], c) - 1/3).T @ vectors
    np.testing.assert_allclose(scores, direct / np.linalg.norm(direct, axis=1)[:, None])
    for eta in (0., .3, .5):
        transition = np.full((3, 3), eta/2)
        np.fill_diagonal(transition, 1-eta)
        np.testing.assert_allclose(transition-1/3, (1-eta-eta/2)*(np.eye(3)-1/3), atol=1e-15)


def measure():
    check_formula()
    train, test, truth, eligible, order, seen = inputs()
    predict, banks = geometry(train, test, ROOT / "geometry.json")
    assert (ROOT / "geometry.json").read_bytes() == (ROOT.parent / "geometry.json").read_bytes()
    support, query = banks["local"]
    old = pd.read_csv(ROOT.parent / "accuracy.csv").set_index(["condition", "budget"])
    assert len(old) == 140
    stats, differences = [], {}
    for case, (draw, noise_hash, labels) in seen.items():
        for budget in BUDGETS:
            ids = order[:budget]
            yy = labels[ids]
            key = membership(eligible[ids], yy)
            previous = old.loc[(case, budget)]
            assert key == previous.membership_key and noise_hash == previous.annotation_sha256
            parent = predict(support, query, ids, yy)
            parent_hits = parent == truth
            np.testing.assert_allclose(100*parent_hits.mean(), previous.local, atol=1e-8, rtol=0)
            classes, directions = class_vectors(support[ids], yy, 100)
            candidate = classes[(query @ directions.T).argmax(1)]
            new_hits = candidate == truth
            differences[case, budget] = new_hits.astype("i1") - parent_hits.astype("i1")
            stats.append(dict(condition=case, draw=draw, seed=0, budget=budget, annotation_sha256=noise_hash,
                              membership_key=key, test_count=len(truth), accuracy=100*new_hits.mean(),
                              local=100*parent_hits.mean(), changed=int(np.sum(candidate != parent)),
                              helped=int(np.sum(new_hits & ~parent_hits)), hurt=int(np.sum(parent_hits & ~new_hits))))
    store(ROOT / "accuracy.csv", stats)
    intervals(truth, differences, output=ROOT / "test_intervals.csv", reference="local")


def report():
    key = ["condition", "draw", "seed", "budget", "annotation_sha256", "test_count"]
    own = pd.read_csv(ROOT / "accuracy.csv")
    previous = pd.read_csv(ROOT.parent / "paired.csv")
    assert not previous.duplicated(key + ["reference"]).any()
    merged = previous.merge(own[key + ["accuracy", "local"]], on=key, validate="many_to_one")
    assert len(merged) == len(previous)
    np.testing.assert_allclose(merged.candidate_accuracy, merged.local, rtol=0, atol=1e-6)
    result = merged[key + ["accuracy", "reference", "reference_accuracy", "winning_reference", "local"]].copy()
    extra = [own[key + ["accuracy", "local"]].assign(reference="local", reference_accuracy=own.local,
                                                     winning_reference="local")]
    for original, name in [("all_with_diffusion", "complete_with_parent"), ("heads_with_diffusion", "heads_with_parent")]:
        frame = result[result.reference.eq(original)].copy()
        parent_best = frame.local.gt(frame.reference_accuracy)
        frame.loc[parent_best, "winning_reference"] = "local"
        frame.loc[parent_best, "reference_accuracy"] = frame.loc[parent_best, "local"]
        extra.append(frame.assign(reference=name))
    result = pd.concat([result, *extra], ignore_index=True).drop(columns="local")
    result["delta_pp"] = (result.accuracy - result.reference_accuracy).round(6)
    assert not result.duplicated(key + ["reference"]).any()
    result.to_csv(ROOT / "paired.csv", index=False, float_format="%.6f")
    tabs = []
    for code, budgets in [("four", FOUR), ("fourteen", BUDGETS)]:
        part = result[result.budget.isin(budgets)]
        by_noise = part[part.condition.str.match("^(sym|asym)")]
        grouped = pd.concat([part.assign(regime=part.condition), by_noise.assign(
            regime=np.where(by_noise.condition.str.startswith("sym"), "symmetric", "asymmetric"))])
        tab = grouped.groupby(["regime", "reference"]).delta_pp.agg(comparisons="size", wins=lambda v:v.gt(0).sum(),
                                                                   ties=lambda v:v.eq(0).sum(), mean_pp="mean").reset_index()
        expected = tab.regime.map(lambda c: len(budgets)*(4 if c in ("symmetric", "asymmetric") else 1))
        tabs.append(tab.assign(scope=code, expected=expected, complete=tab.comparisons.eq(expected)))
    summary = pd.concat(tabs)
    summary.to_csv(ROOT / "summary.csv", index=False, float_format="%.6f")
    pivot = summary.set_index(["regime", "reference", "scope"]).sort_index()
    passing = []
    for case in own.condition.unique():
        a = pivot.loc[(case, "local", "fourteen")]
        b = pivot.loc[(case, "complete_with_parent", "four")]
        assert a.complete and b.complete
        if a.wins >= 12 and a.mean_pp >= .5 and b.wins >= 3 and b.mean_pp >= .5:
            passing.append(case)
    advance = ("clean" in passing or any(sum(c.startswith(family) for c in passing) >= 3 for family in ("sym", "asym")))
    (ROOT / "decision.json").write_text(json.dumps(dict(passing_conditions=passing, advance=advance), indent=2) + "\n")


if __name__ == "__main__":
    measure()
    report()
