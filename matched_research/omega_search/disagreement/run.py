"""Paired uncertainty rules. All queries and fits use the archived JS worker."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


METHODS = ("robust_margin", "midpoint_margin", "rank_broadcast", "split_js")
CONDITIONS = ("clean", "sym20", "sym30", "sym50", "asym20", "asym30", "asym50", "cifar100n")
BASE = Path("/cs/labs/daphna/tomn/projects")
ORIGINAL = BASE / "cifar100_js_followup_20261120/study"
HUMAN = BASE / "cifar100n_expansion_20261129/herding/js"
OUTPUT = BASE / "cifar100_broadcast_margin_20261129"


def margin_for_class(p, predicted):
    rows = np.arange(len(p))
    rivals = p.copy()
    rivals[rows, predicted] = -np.inf
    return p[rows, predicted] - rivals.max(axis=1)


def uncertainty(fixed, soft, method):
    if method == "split_js":
        from deep_al.vast_noisy.herding_js_followup20261120 import core
        return core.pairwise_js(fixed, soft) / np.log(2)
    if method == "rank_broadcast":
        from deep_al.vast_noisy.herding_js_followup20261120 import core
        from scipy.stats import rankdata
        score = core.pairwise_js(fixed, soft)
        return (rankdata(score, method="average") - 1) / max(1, len(score) - 1)
    mean = (fixed + soft) / 2
    predicted = mean.argmax(axis=1)
    if method == "robust_margin":
        margin = np.minimum(margin_for_class(fixed, predicted), margin_for_class(soft, predicted))
    elif method == "midpoint_margin":
        margin = margin_for_class(mean, predicted)
    else:
        raise ValueError(method)
    return (1 - margin.astype(np.float64)) / 2


def weights(graph, labeled, observed, classes, task):
    from deep_al.vast_noisy.herding_js_followup20261120 import core
    if not len(labeled):
        return np.ones(graph.shape[0]), {"uniform": True}
    if task["method"] == "split_js":
        from committee import split_views
        p, q, p_log, q_log = split_views(core, graph, labeled, observed, classes)
    else:
        initial = core.adapters.seed_evidence(graph, labeled, observed, classes)
        p, p_log = core._propagate_seeded(graph, initial, labeled, observed, 3, "observed")
        q, q_log = core._propagate_seeded(graph, initial, labeled, observed, 3, "soft")
    score = uncertainty(p, q, task["method"])
    if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
        raise ValueError("Unexpected uncertainty")
    return 1 + score, {"weight": task["method"], "rounds": 3, "observed": p_log, "soft": q_log,
                       "mean_uncertainty": float(score.mean())}


def run(index, stop):
    from deep_al.vast_noisy.herding_js_followup20261120 import worker
    from snapshot_io import use_copied_inputs
    use_copied_inputs(worker.evaluate.inputs)
    condition, method = CONDITIONS[index % len(CONDITIONS)], METHODS[index // len(CONDITIONS)]
    base = HUMAN if condition == "cifar100n" else ORIGINAL
    plan = worker.reference.checked_plan(base)
    if condition == "cifar100n":
        labels = BASE / "cifar100n_expansion_20261129/inputs"
        clean_train = Path(json.loads((base / "inputs/provenance.json").read_text())["files"]["train.labels"])
        np.testing.assert_array_equal(np.load(clean_train), np.load(labels / "clean.npy"))
        assert hashlib.sha256((labels / "human.npy").read_bytes()).hexdigest() == plan["noises"][condition]["observed_sha256"]
    ref = next(t for t in plan["tasks"] if t["method"] == "broadcast_js" and t["condition"] == condition)
    task = dict(ref, id=condition + "_" + method, method=method, weight=method)
    root = OUTPUT / task["id"]
    root.mkdir(parents=True, exist_ok=True)
    for name in ("inputs", "prior_fits.json"):
        path = root / name
        if not path.is_symlink():
            path.symlink_to(base / name)
        if path.resolve() != (base / name).resolve():
            raise ValueError("Wrong common input")
    (root / "task.json").write_text(json.dumps(task, indent=2))
    worker.core.acquisition_weights = weights
    worker.run(root, plan, task, stop=stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(CONDITIONS) * len(METHODS)))
    parser.add_argument("--stop", type=int, choices=range(100, 2001, 100), default=2000)
    args = parser.parse_args()
    run(args.index, args.stop)
