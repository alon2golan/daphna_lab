"""Buy exactly 100 labels by pure uncertainty from each shared MaxHerding history."""
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def nearest(test, train):
    similarity, positions = [], []
    for start in range(0, len(test), 512):
        value, position = (test[start:start + 512] @ train.T).max(dim=1)
        similarity.append(value.numpy())
        positions.append(position.numpy())
    return np.concatenate(similarity), np.concatenate(positions)


def fork_observer(output, archive):
    rows = []
    test = None
    def observe(condition, size, labeled, scores, features, annotations, test_features, test_labels, history):
        nonlocal test
        if size > 1600:
            return
        if test is None:
            test = torch.as_tensor(archive.adapters.unit_features(test_features), dtype=torch.float32)
        bank = torch.as_tensor(features, dtype=torch.float32)
        before_sim, nearest_before = nearest(test, bank[labeled])
        before = annotations[labeled][nearest_before]
        available = np.setdiff1d(np.arange(len(features)), labeled)
        # Fixed independent tie-break, identical across rules and annotation conditions.
        order = np.random.default_rng(size).permutation(available)
        purchases = {method: order[np.argsort(-score[order], kind="stable")[:100]]
                     for method, score in scores.items()}
        purchases["random"] = order[:100]
        purchases["maxherding"] = history[size:size+100]
        reference = archive.HUMAN if condition == "cifar100n" else archive.STOCK
        metrics = reference / "trajectories" / (condition+"_maxherding") / f"budget_{size:04d}" / "metrics.json"
        before_accuracy = 100 * (before == test_labels).mean()
        if metrics.exists():
            import json
            expected = json.loads(metrics.read_text())["accuracy_1nn_percent"]
            if abs(expected - before_accuracy) > .021:
                raise ValueError(f"Unexpected starting accuracy {before_accuracy} vs {expected}")
        for method, chosen in purchases.items():
            if len(np.unique(chosen)) != 100 or np.intersect1d(chosen, labeled).size:
                raise ValueError("A purchase contains a duplicate or previously bought label")
            new_sim, new_nearest = nearest(test, bank[chosen])
            after = np.where(new_sim > before_sim, annotations[chosen][new_nearest], before)
            after_accuracy = 100 * (after == test_labels).mean()
            rows.append(dict(condition=condition, start=size, end=size+100, method=method,
                             test_count=len(after), before_accuracy=round(before_accuracy, 4),
                             after_accuracy=round(after_accuracy, 4), delta_pp=round(after_accuracy-before_accuracy, 4),
                             changed_predictions=int(np.sum(after != before))))
        tmp = output.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(output)
    return observe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("--ranking", type=Path, default=Path(__file__).resolve().parents[1] / "ranking/evaluate.py")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("archived_ranking", args.ranking)
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    condition = archive.CONDITIONS[args.index]
    args.directory.mkdir(parents=True, exist_ok=True)
    archive.run(condition, args.directory / f"ranking_{condition}.csv",
                observer=fork_observer(args.directory / f"fork_{condition}.csv", archive))
