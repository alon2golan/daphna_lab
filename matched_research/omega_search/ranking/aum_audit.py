"""Compare broadcast uncertainty with released AUM on the very same purchased NPC labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import BUDGETS, PROJECTS, core, margin, worker


PUBLISHED = PROJECTS / "cifar100_published_controls_45k_20261129"


def audit(root, condition, output):
    inputs = PUBLISHED / "inputs"
    source = json.loads((inputs / "inputs.json").read_text())
    expected = source["annotations"][condition]
    ids = np.load(inputs / "global_rows.npy")
    observed_pool = np.load(inputs / f"{condition}.npy")
    for name, fingerprint in (("global_rows", source["eligible_sha256"]),
                              (condition, expected["subset_sha256"]),
                              ("train_targets", source["bank_sha256"]["train_targets"])):
        if hashlib.sha256((inputs / f"{name}.npy").read_bytes()).hexdigest() != fingerprint:
            raise ValueError(f"Changed NPC inputs: {name}")
    plan = worker.reference.checked_plan(PROJECTS / "cifar100_js_followup_20261120/study")
    original = PROJECTS / "cifar100_herding_20261119/study/inputs/eligible.npy"
    np.testing.assert_array_equal(ids, np.load(original))
    graph = worker.geometry.load(plan["geometry"], "teacher")
    truth = np.load(inputs / "train_targets.npy")
    rows = []
    for budget in BUDGETS:
        fit = root / "fits" / f"{budget:05}"
        if not (fit / "paired_metrics.json").exists():
            continue
        base = json.loads((fit / "baseline_result.json").read_text())
        snapshot = fit / "fit_inputs.npz"
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != base["fit_inputs_sha256"]:
            raise ValueError("Changed NPC detector snapshot")
        with np.load(snapshot) as saved:
            points = saved["acquired_indices"]
            y = saved["observed_labels"]
            scores = {"aum": -saved["aum_scores"].astype(float)}
        if len(points) != budget or len(set(points)) != budget or scores["aum"].shape != y.shape:
            raise ValueError("Invalid detector alignment")
        np.testing.assert_array_equal(observed_pool[points], y)
        folds = np.random.default_rng(0).permutation(budget) % 5
        for name in ("broadcast_js", "assigned_mean", "assigned_worst"):
            scores[name] = np.empty(budget)
        for fold in range(5):
            hold = folds == fold
            train = points[~hold]
            labels = y[~hold]
            p, q = [core.propagate(graph, train, labels, 100, 3, variant)[0][points[hold]]
                    for variant in ("observed", "soft")]
            scores["broadcast_js"][hold] = core.pairwise_js(p, q)
            scores["assigned_mean"][hold] = -margin((p + q) / 2, y[hold])
            scores["assigned_worst"][hold] = -np.minimum(margin(p, y[hold]), margin(q, y[hold]))
        errors = y != truth[points]
        for name, values in scores.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Missing detector scores at {budget}: {name}")
            rows.append(dict(condition=condition, budget=budget, score=name, annotation_error=errors.mean(),
                             auroc=roc_auc_score(errors,values), average_precision=average_precision_score(errors,values),
                             fit_inputs_sha256=base["fit_inputs_sha256"]))
    if rows:
        temp = output.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(output)
    print(condition, len(rows), "released AUM and graph audit rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(PUBLISHED / "runs" / args.condition / "npc", args.condition, args.output)
