"""Pair the same test image across budgets and evaluation heads on fixed annotations."""
from pathlib import Path

import numpy as np

from native import GRID, PROJECTS, worker
from paired_intervals import correct, records, stratified_interval, write


ROOT = Path(__file__).resolve().parent
OUTER = "outer_bootstrap_support"
HARD = "uncovered_support"
PC = "probcover"
BUDGETS = (400, 800, 1200, 1600, 2000)
ORIGINAL = {
    OUTER: ("cifar100_uncertain_uncovered_20261203", "accuracy.csv"),
    HARD: ("cifar100_residual_support_20261203", "accuracy.csv"),
    PC: ("cifar100_probcover_heads_20261202", "probcover_native.csv"),
}
FRESH = {OUTER:"cifar100_uncertain_support_draws_20261203", HARD:"cifar100_support_head_confirm_20261203",
         PC:"cifar100_fresh_plain_pc_20261203"}


def main():
    plan = worker.checked_plan(GRID)
    source = worker.source.read(GRID / "inputs/provenance.json")
    for key in ("test.labels", "test.sample_ids"):
        if worker.a.manifests.file_hash(source["files"][key]) != source["sha256"][key]:
            raise ValueError("Changed clean test bank")
    truth, ids = (np.load(source["files"][key]) for key in ("test.labels", "test.sample_ids"))
    if len(np.unique(ids)) != 10000 or np.unique(truth, return_counts=True)[1].tolist() != [100]*100:
        raise ValueError("Expected the original balanced clean test set")
    deltas, output, memberships = {}, [], {}
    for seed in (0, 101, 202):
        for c in ("clean", "cifar100n"):
            predictions = {}
            for method in (OUTER, HARD, PC):
                dirname, filename = ORIGINAL[method]
                root = PROJECTS / dirname if seed == 0 else PROJECTS / FRESH[method] / "five" / str(seed)
                table = records(root / (filename if seed == 0 else c + ".csv"))
                folder = root / "trajectories" / f"{c}_{method}"
                curve = []
                for budget in BUDGETS:
                    record = table[method, c, budget]
                    key = (method, c, budget)
                    hashed = memberships.setdefault(key, record["membership_key"])
                    if (record["membership_key"], record["annotation_sha256"], int(record["seed"])) != (
                            hashed, plan["noises"][c]["observed_sha256"], seed):
                        raise ValueError("Expected identical purchased observations for the three neural head seeds")
                    curve.append(correct(folder, record, truth, ids)[0])
                predictions[method] = np.stack(curve)
            for method, ref in ((OUTER, PC), (OUTER, HARD), (HARD, PC)):
                deltas[seed, c, method, ref] = predictions[method] - predictions[ref]
    for c in ("clean", "cifar100n", "human_minus_clean"):
        for method, ref in ((OUTER, PC), (OUTER, HARD), (HARD, PC)):
            curves = []
            for seed in (0, 101, 202):
                delta = (deltas[seed, "cifar100n", method, ref]-deltas[seed, "clean", method, ref]
                         if c == "human_minus_clean" else deltas[seed, c, method, ref])
                curves.append(delta)
            for label, data in zip(("0", "101", "202", "three_heads"), [*curves, np.mean(curves, axis=0)]):
                mean, lo, hi = stratified_interval(data, truth)
                output.append(dict(head=label, condition=c, method=method, reference=ref, metric="mlp",
                                   budgets=len(BUDGETS), test_images=len(truth), mean_pp=mean,
                                   lower_95_pp=lo, upper_95_pp=hi))
    write(ROOT / "fixed_label_intervals.csv", output)
    print(len(output), "paired comparisons on the same five budgets and fixed human or clean annotations")


if __name__ == "__main__":
    main()
