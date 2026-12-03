"""Class-stratified paired test-image intervals for the original released-code screen."""
from pathlib import Path

import numpy as np

from native import HUMAN, HUMAN_HASH, PROJECTS, worker
from paired_intervals import correct, records, stratified_interval, write


FIVE = (400, 800, 1200, 1600, 2000)
LONG = tuple(range(400, 2001, 100))
PAPER = PROJECTS / "cifar100_published_uherding_byol_20261203"
WEIGHTS = PROJECTS / "cifar100_released_weight_only_20261203"
H, UNIT, U = "released_uherding_support", "released_uherding_unit", "released_uherding_byol"


def main():
    plan = worker.checked_plan(PAPER)
    source = worker.source.read(PAPER / "inputs/provenance.json")
    digest = worker.a.manifests.file_hash
    for field in ("test.sample_ids", "test.labels", "train.labels"):
        if digest(source["files"][field]) != source["sha256"][field]:
            raise ValueError(f"Changed native evaluation input {field}")
    np.testing.assert_array_equal(np.load(source["files"]["train.labels"]), np.load(HUMAN / "clean.npy"))
    if digest(HUMAN / "human.npy") != HUMAN_HASH or plan["noises"]["cifar100n"]["observed_sha256"] != HUMAN_HASH:
        raise ValueError("Unexpected human annotation vector")
    ids = np.load(source["files"]["test.sample_ids"])
    truth = np.load(source["files"]["test.labels"])
    if len(np.unique(ids)) != 10000 or not np.array_equal(np.bincount(truth), np.full(100, 100)):
        raise ValueError("Expected 100 original clean test images in each of 100 classes")
    table = records(PAPER / "accuracy.csv") | records(WEIGHTS / "accuracy.csv")
    output = []
    for label, budgets in (("five", FIVE), ("full", LONG)):
        curves = {}
        for c, noise in plan["noises"].items():
            if any((m, c, b) not in table for m in (H, UNIT, U) for b in budgets):
                if label == "five":
                    raise ValueError(f"Missing original screening measurement for {c}")
                continue
            for m in (H, UNIT, U):
                folder = (PAPER if m == U else WEIGHTS) / "trajectories" / f"{c}_{m}"
                hits = []
                for budget in budgets:
                    row = table[m, c, budget]
                    if int(row["seed"]) != 0 or row["annotation_sha256"] != noise["observed_sha256"]:
                        raise ValueError("Mismatched evaluation seed or annotations")
                    hits.append(correct(folder, row, truth, ids)[0])
                curves[c, m] = np.stack(hits)
        available = {c for c, m in curves}
        domains = {c: [c] for c in sorted(available)}
        domains.update({"all_asymmetric": [f"asym{r}" for r in (20, 30, 40, 50)],
                        "all_symmetric": [f"sym{r}" for r in (20, 30, 40, 50)],
                        "all_ten": sorted(plan["noises"])})
        for domain, settings in domains.items():
            if not set(settings).issubset(available):
                continue
            for ref in (UNIT, U):
                delta = np.mean([curves[c, H] - curves[c, ref] for c in settings], axis=0)
                mean, lo, hi = stratified_interval(delta, truth)
                output.append(dict(window=label, condition=domain, reference=ref, method=H, metric="mlp",
                                   budgets=len(budgets), settings=len(settings), test_images=len(truth),
                                   mean_pp=mean, lower_95_pp=lo, upper_95_pp=hi))
    write(Path(__file__).with_name("test_intervals.csv"), output)
    print(len(output), "paired neural test-image intervals")


if __name__ == "__main__":
    main()
