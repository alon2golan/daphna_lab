"""Distinguish geometric improvement from a favorable shared annotation draw."""
from pathlib import Path

import numpy as np

import native
from deep_al.vast_noisy import adapters as noise_adapters
from native import worker
from moments import independent, symmetric
from nearest import write


ROOT = Path(__file__).resolve().parent
P = native.PROJECTS
STUDY = P/"cifar100_residual_support_20261203"
PC = P/"cifar100_probcover_all_20261202"
BUDGETS = range(400, 2001, 100)


def purchases(eligible):
    partition = P/"cifar100_partition_weights_20261203/acquisitions/runs/clean/partition_population/history.npz"
    with np.load(partition) as src:
        shares = src["global_rows"]
        np.testing.assert_array_equal(eligible[src["local_indices"]], shares)
    with np.load(PC/"verified.npz") as src:
        plain = eligible[src["local_indices"]]
    arms = dict(maxherding=np.load(native.STOCK/"trajectories/clean_maxherding/selected_indices.npy"),
                probcover=plain, partition_population=shares)
    paths = dict(uncovered_support=STUDY/"geometry_uncovered_support.npz",
                 sqrt_uncovered_support=P/"cifar100_root_support_20261203/geometry_sqrt_uncovered_support.npz",
                 gaussian_tie_probcover=P/"cifar100_probcover_ties_20261203/gaussian_tie_probcover.npz",
                 rising_coverage_slope=P/"cifar100_agreement_slope_20261203/geometry_rising_coverage_slope.npz")
    for method, path in paths.items():
        with np.load(path) as src:
            arms[method] = src["rows"]
            np.testing.assert_array_equal(eligible[src["local"]], arms[method])
    for method, rows in arms.items():
        if len(rows)!=2000 or np.unique(rows).size!=2000 or not np.isin(rows,eligible).all():
            raise ValueError(f"Incomplete frozen order for {method}")
        warm = plain if method in ("probcover", "gaussian_tie_probcover") else arms["maxherding"]
        np.testing.assert_array_equal(rows[:100], warm[:100])
    return arms


def summarize(counts, selected, bank_size, clean, observations, transitions, pair, budget):
    rows = []
    labels = clean[selected]
    index = np.arange(len(selected))
    for condition, observed in observations.items():
        measured = float(counts[index, observed[selected]].sum())
        mean, sd = measured, 0.
        if condition.startswith("sym"):
            mean, sd = symmetric(counts, labels, int(condition[3:])/100, bank_size)
        elif condition.startswith("asym"):
            mean, sd = independent(counts, labels, transitions[condition])
        rows.append(dict(method=pair[0], reference=pair[1], condition=condition, budget=budget,
                         original_pp=measured, expected_pp=mean, draw_sd_pp=sd))
    return rows


def main():
    plan = worker.checked_plan(STUDY)
    source = worker.source.read(STUDY/"inputs/provenance.json")
    for key in ("test.labels","train.labels","test.sample_ids"):
        if worker.a.manifests.file_hash(source["files"][key]) != source["sha256"][key]:
            raise ValueError("Changed original feature-bank labels or test order")
    clean = np.load(source["files"]["train.labels"])
    # Confirm full human label alignment before the first acquisition subsetting.
    np.testing.assert_array_equal(clean, np.load(native.HUMAN/"clean.npy"))
    if worker.a.manifests.file_hash(native.HUMAN/"human.npy") != native.HUMAN_HASH:
        raise ValueError("Changed official human labels")
    arrays, eligible, _ = worker.load_data(STUDY,plan)
    target = np.load(source["files"]["test.labels"])
    np.testing.assert_array_equal(arrays["test.sample_ids"], np.load(source["files"]["test.sample_ids"]))
    if len(clean)!=50000 or len(target)!=10000:
        raise ValueError("Wrong bank or test size")
    observations, transitions = {}, {}
    for c, info in plan["noises"].items():
        path = Path(info["observed_path"])
        if worker.a.manifests.file_hash(path) != info["observed_sha256"]:
            raise ValueError(f"Changed original draw for {c}")
        observations[c] = np.load(path)
        if c=="cifar100n" and info["observed_sha256"] != native.HUMAN_HASH:
            raise ValueError("Human vector mismatch")
        if c.startswith("asym"):
            groups = P/"cifar100_published_controls_45k_20261129/inputs/superclasses.json"
            transition = noise_adapters.transition("asym",info["requested_rate"],100,"cifar100",str(groups)).astype(float)
            transitions[c] = transition/transition.sum(axis=1,keepdims=True)
            if np.any(transitions[c][clean,observations[c]]<=0):
                raise ValueError("The stored observations violate the specified transitions")
    np.testing.assert_array_equal(observations["clean"],clean)
    test = worker.a.unit_features(arrays["test.features"])
    orders = purchases(eligible)
    owners = {}
    for arm, rows in orders.items():
        features = worker.a.unit_features(arrays["train.features"][rows])
        owners[arm] = {}
        for b in BUDGETS:
            _, local = worker.evaluate.one_nn(features[:b], np.arange(b), test, device="cpu")
            owners[arm][b] = rows[local]
    pairs = [(m,r) for m in orders if m not in ("maxherding","probcover") for r in ("maxherding","probcover")]
    pairs += [("probcover","maxherding"),("sqrt_uncovered_support","uncovered_support")]
    per_budget, curves = [], []
    for m,r in pairs:
        selected = np.union1d(orders[m], orders[r])
        cumulative = np.zeros((len(selected),100))
        for b in BUDGETS:
            def class_counts(arm):
                key = np.searchsorted(selected,owners[arm][b])*100+target
                return np.bincount(key,minlength=cumulative.size).reshape(cumulative.shape)
            delta = (class_counts(m)-class_counts(r))*(100/len(target))
            cumulative += delta
            per_budget.extend(summarize(delta,selected,len(clean),clean,observations,transitions,(m,r),b))
        curves.extend(summarize(cumulative/len(BUDGETS),selected,len(clean),clean,observations,transitions,(m,r),"400-2000"))
    write(ROOT/"budgets.csv",per_budget)
    write(ROOT/"curves.csv",curves)
    print(len(per_budget),len(curves),"conditional noise-draw comparisons",flush=True)


if __name__ == "__main__":
    main()
