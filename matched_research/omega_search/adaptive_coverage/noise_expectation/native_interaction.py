"""How much of a fixed geometric selector's neural lead is already present on clean labels?"""
from pathlib import Path

import numpy as np

from native import GRID, PROJECTS, STOCK, worker
from paired_intervals import BUDGETS, baseline_folder, correct, records, stratified_interval, write


ROOT = Path(__file__).resolve().parent
HARD = "uncovered_support"
MAX = "maxherding"
PC = "probcover"
HISTORY = PROJECTS / "cifar100_residual_support_20261203"
ORIGINAL_PC = PROJECTS / "cifar100_probcover_heads_20261202"
FRESH = PROJECTS / "cifar100_asym40_confirmation_20261202"
FRESH_H = PROJECTS / "cifar100_support_head_confirm_20261203/primary"
FRESH_PC = PROJECTS / "cifar100_fresh_plain_pc_20261203/primary"
ORIGINAL_CONTROL = PROJECTS / "cifar100_support_pool_confirm_20261203/accuracy.csv"
DRAWS = (20261231, 20270101)


def curve(table, folder, method, condition, ordered, noise, truth, ids):
    observed = np.load(noise["observed_path"], mmap_mode="r")
    predictions = []
    for b in BUDGETS:
        row = table[method, condition, b]
        if (int(row["seed"]) != 0 or row["annotation_sha256"] != noise["observed_sha256"]
                or row["membership_key"] != worker.study.membership_key(ordered[:b], observed[ordered[:b]])):
            raise ValueError(f"Ordered purchases, annotation vector or head differs at {folder}, {b}")
        predictions.append(correct(folder, row, truth, ids))
    return np.stack(predictions)


def main():
    provenance = worker.source.read(GRID/"inputs/provenance.json")
    for key in ("test.labels", "test.sample_ids"):
        if worker.a.manifests.file_hash(provenance["files"][key]) != provenance["sha256"][key]:
            raise ValueError("Changed test set")
    truth, ids = (np.load(provenance["files"][key]) for key in ("test.labels", "test.sample_ids"))
    if len(np.unique(ids)) != 10000 or np.unique(truth,return_counts=True)[1].tolist() != [100]*100:
        raise ValueError("Expected the original class-balanced clean test set")
    eligible = np.load(GRID/"inputs/eligible.npy")
    with np.load(HISTORY/"geometry_uncovered_support.npz") as hard:
        np.testing.assert_array_equal(eligible[hard["local"]], hard["rows"])
        fixed_h = hard["rows"]
    with np.load(PROJECTS/"cifar100_probcover_all_20261202/verified.npz") as pc:
        fixed_pc = eligible[pc["local_indices"]]
    fixed = {HARD:fixed_h, PC:fixed_pc, MAX:np.load(STOCK/"trajectories/clean_maxherding/selected_indices.npy")}
    for order in fixed.values():
        if len(order) != 2000 or np.unique(order).size != 2000 or not np.isin(order, eligible).all():
            raise ValueError("Incomplete fixed geometric order")
    original = {MAX:records(ORIGINAL_CONTROL), HARD:records(HISTORY/"accuracy.csv"),
                PC:records(ORIGINAL_PC/"probcover_native.csv")}
    folders = {HARD:HISTORY, PC:ORIGINAL_PC}
    predictions = {}
    noises = worker.checked_plan(GRID)["noises"]
    for condition, noise in noises.items():
        cells = {}
        for method, order in fixed.items():
            directory = (baseline_folder(condition, method) if method==MAX else
                         folders[method]/"trajectories"/f"{condition}_{method}")
            cells[method] = curve(original[method], directory, method, condition, order, noise, truth, ids)
        predictions["original",condition] = cells
    for draw in DRAWS:
        base = FRESH/str(draw)
        noise = worker.checked_plan(base)["noises"]["asym40"]
        cells = {}
        for method, directory, file in ((MAX,base,"native.csv"), (HARD,FRESH_H/str(draw),"asym40.csv"),
                                       (PC,FRESH_PC/str(draw),"asym40.csv")):
            if method == PC and not (directory/file).is_file():
                continue
            cells[method] = curve(records(directory/file), directory/"trajectories"/f"asym40_{method}",
                                  method, "asym40", fixed[method], noise, truth, ids)
        predictions[str(draw),"asym40"] = cells
    both = [predictions[str(draw),"asym40"] for draw in DRAWS]
    predictions["two_fixed_draws","asym40"] = {
        method:(both[0][method]+both[1][method]) / 2 for method in both[0].keys() & both[1].keys()}
    clean = predictions["original","clean"]
    output = []
    for (panel, condition), noisy in predictions.items():
        if condition == "clean":
            continue
        for method, ref in ((HARD,MAX), (PC,MAX), (HARD,PC)):
            if method not in noisy or ref not in noisy:
                continue
            for k, metric in enumerate(("mlp","one_nn")):
                before = clean[method][:,k] - clean[ref][:,k]
                after = noisy[method][:,k] - noisy[ref][:,k]
                gain, low, high = stratified_interval(after - before, truth)
                output.append(dict(panel=panel, condition=condition, method=method, reference=ref, metric=metric,
                                   budgets=len(BUDGETS), test_images=len(truth), clean_gap_pp=100*before.mean(),
                                   noisy_gap_pp=100*after.mean(), extra_gain_pp=gain, lower_95_pp=low, upper_95_pp=high))
    write(ROOT/"native_interaction.csv",output)
    print(len(output), "noise-versus-clean paired contrasts on verified identical purchase orders")


if __name__ == "__main__":
    main()
