"""Twenty successive standalone uncertainty purchases on the original 45k pool."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ranking


METHODS = ("broadcast_js", "robust_margin", "midpoint_margin", "entropy", "random", "split_js")


def query(method, graph, history, acquired_labels, available, rng):
    # The callback receives only labels bought on previous rounds.
    order = rng.permutation(available)
    if method == "random":
        return order[:100]
    if method == "split_js":
        from committee import split_views
        p, q, _, _ = split_views(ranking.core, graph, history, acquired_labels, 100)
    else:
        initial = ranking.core.adapters.seed_evidence(graph, history, acquired_labels, 100)
        p, _ = ranking.core._propagate_seeded(graph, initial, history, acquired_labels, 3, "observed")
        q, _ = ranking.core._propagate_seeded(graph, initial, history, acquired_labels, 3, "soft")
    mean = (p + q) / 2
    leader = mean.argmax(axis=1)
    if method in ("broadcast_js", "split_js"):
        score = ranking.core.pairwise_js(p, q)
    elif method == "robust_margin":
        score = -np.minimum(ranking.margin(p, leader), ranking.margin(q, leader))
    elif method == "midpoint_margin":
        score = -ranking.margin(mean, leader)
    elif method == "entropy":
        score = ranking.entropy(mean)
    else:
        raise ValueError(method)
    return order[np.argsort(-score[order], kind="stable")[:100]]


def run(condition, method, output):
    arrays, pool, graph, annotation_pool, _, reference, features = ranking.load_pool(condition)
    history = reference[:100].copy()
    test = ranking.adapters.unit_features(arrays["test.features"])
    measured = []
    for budget in range(100, 2001, 100):
        if len(history) != budget or np.unique(history).size != budget:
            raise ValueError("Unpaired or duplicated query")
        answers = annotation_pool[history]
        prediction, _ = ranking.evaluate.one_nn(features[history], answers, test, device="cpu")
        accuracy = 100 * np.mean(prediction == arrays["test.labels"])
        measured.append(dict(condition=condition, method=method, budget=budget, one_nn=accuracy,
                             test_count=len(prediction), membership_key=ranking.worker.study.membership_key(pool[history], answers)))
        pd.DataFrame(measured).to_csv(output.with_suffix(".tmp"), index=False)
        output.with_suffix(".tmp").replace(output)
        if budget < 2000:
            available = np.setdiff1d(np.arange(len(pool)), history)
            bought = query(method, graph, history, answers, available, np.random.default_rng(budget))
            history = np.r_[history, bought]
    np.save(output.with_suffix(".rows.npy"), pool[history])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(len(METHODS) * len(ranking.CONDITIONS)))
    args = parser.parse_args()
    method, condition = METHODS[args.task // 8], ranking.CONDITIONS[args.task % 8]
    run(condition, method, Path(f"direct_{condition}_{method}.csv"))
