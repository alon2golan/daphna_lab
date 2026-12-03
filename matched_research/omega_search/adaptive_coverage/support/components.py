"""Read the four existing matches in the neighborhood by open-demand factorial."""
from pathlib import Path

import numpy as np

from native import GRID, PROJECTS, worker
from paired_intervals import BUDGETS, baseline_folder, correct, records, stratified_interval, write


OUTPUT = Path(__file__).resolve().parent
METHODS = ("maxherding", "radius_degree", "open_target", "uncovered_support")
SOURCES = [PROJECTS / p for p in ("cifar100_support_pool_confirm_20261203", "cifar100_radius_degree_20261203",
                                   "cifar100_saturation_weights_20261203", "cifar100_residual_support_20261203")]


def main():
    tables = [records(path / "accuracy.csv") for path in SOURCES]
    plan = worker.checked_plan(GRID)
    provenance = worker.source.read(GRID / "inputs/provenance.json")
    for key in ("test.labels", "test.sample_ids"):
        if worker.a.manifests.file_hash(provenance["files"][key]) != provenance["sha256"][key]:
            raise ValueError("Changed original test set")
    truth, ids = (np.load(provenance["files"][key]) for key in ("test.labels","test.sample_ids"))
    if np.unique(ids).size != 10000 or np.unique(truth, return_counts=True)[1].tolist() != [100]*100:
        raise ValueError("Expected the balanced 10,000-image test bank")
    curves, effects, overall = [], [], {}
    for c, noise in plan["noises"].items():
        first = {table[method,c,100]["membership_key"] for table,method in zip(tables,METHODS)}
        if len(first) != 1:
            raise ValueError(f"Cold starts differ for {c}")
        preds = []
        for table, source, method in zip(tables, SOURCES, METHODS):
            folder = (baseline_folder(c, method) if method=="maxherding"
                      else source / "trajectories" / f"{c}_{method}")
            case = []
            for budget in BUDGETS:
                row = table[method,c,budget]
                if int(row["seed"]) != 0 or row["annotation_sha256"] != noise["observed_sha256"]:
                    raise ValueError(f"Unmatched head or training annotations for {c} at {budget}")
                case.append(correct(folder, row, truth, ids))
            preds.append(np.stack(case))
        all_self, all_neighbors, open_self, open_neighbors = preds
        comparisons = {
            "H_minus_Max":open_neighbors-all_self,
            "degree_minus_Max":all_neighbors-all_self,
            "open_self_minus_Max":open_self-all_self,
            "H_minus_degree":open_neighbors-all_neighbors,
            "H_minus_open_self":open_neighbors-open_self,
            "interaction":(open_neighbors-open_self)-(all_neighbors-all_self),
        }
        for metric_index, metric in enumerate(("mlp","one_nn")):
            for idx,budget in enumerate(BUDGETS):
                curves.append(dict(condition=c, metric=metric, budget=budget,
                                   **{m:100*z[idx,metric_index].mean() for m,z in zip(METHODS,preds)}))
            for label, values in comparisons.items():
                delta = values[:, metric_index]
                means = delta.mean(axis=1)
                overall.setdefault((metric,label),[]).append(delta)
                avg, low, high = stratified_interval(delta, truth)
                effects.append(dict(condition=c, metric=metric, contrast=label, budgets=len(means),
                                    mean_pp=avg, lower_95_pp=low, upper_95_pp=high,
                                    wins=int((means>0).sum()), ties=int((means==0).sum())))
    for (metric,label), blocks in overall.items():
        delta = np.concatenate(blocks)
        means = delta.mean(axis=1)
        avg, low, high = stratified_interval(delta, truth)
        effects.append(dict(condition="all_ten", metric=metric, contrast=label, budgets=len(means),
                            mean_pp=avg, lower_95_pp=low, upper_95_pp=high,
                            wins=int((means>0).sum()), ties=int((means==0).sum())))
    write(OUTPUT/"component_curves.csv", curves)
    write(OUTPUT/"component_effects.csv", effects)
    print(len(curves), "matched factorial checkpoints and", len(effects), "test-image contrasts")


if __name__ == "__main__":
    main()
