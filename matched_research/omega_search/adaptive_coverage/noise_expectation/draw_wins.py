"""Estimate full-curve win probabilities on shared redraws for geometry-only arms."""
from pathlib import Path

import numpy as np

import evaluate as geometry
from moments import independent, symmetric
from nearest import write


ROOT = Path(__file__).resolve().parent
P = geometry.P
WORKER = geometry.worker
DRAWS = 4096
BUDGETS = tuple(geometry.BUDGETS)


def orders(eligible):
    archived = geometry.purchases(eligible)
    result = {key: archived[key] for key in ("maxherding", "probcover", "uncovered_support")}
    paths = {
        "projected_radius_gain": P/"cifar100_projected_coverage_20261203",
        "initial_density_then_unit": P/"cifar100_cold_support_20261203",
        "uncovered_support_from_empty": P/"cifar100_cold_support_20261203",
    }
    for method, folder in paths.items():
        with np.load(folder/f"geometry_{method}.npz") as saved:
            rows = saved["rows"]
            np.testing.assert_array_equal(rows, eligible[saved["local"]])
            if len(np.unique(rows)) != 2000 or len(rows) != 2000 or saved["known"].size:
                raise ValueError(f"Expected geometry-only purchases for {method}")
            with np.load(folder/"uniform/after_0000.npz") as first:
                np.testing.assert_array_equal(saved["local"][:100], first["local_indices"])
        result[method] = rows
    return result


def labels_for_draws(rng, clean, size, condition, transition, count):
    rate = int(condition.removeprefix("asym").removeprefix("sym"))/100
    labels = np.tile(clean, (count, 1))
    if condition.startswith("sym"):
        total = int(rate*size)
        flips = rng.hypergeometric(total, size-total, len(clean), size=count)
        for row, num in zip(labels, flips):
            selected = rng.choice(len(clean), size=num, replace=False)
            replacement = rng.integers(99, size=num)
            row[selected] = replacement + (replacement >= clean[selected])
    else:
        for category in np.unique(clean):
            group = np.flatnonzero(clean == category)
            labels[:, group] = rng.choice(100, size=(count, len(group)), p=transition[category])
    return labels


def original_panel(eligible):
    acquisitions = orders(eligible)
    pairs = [(method, ref) for method in acquisitions for ref in ("maxherding", "probcover") if method != ref]
    pairs += [("initial_density_then_unit", "uncovered_support"),
              ("uncovered_support_from_empty", "uncovered_support"),
              ("uncovered_support_from_empty", "initial_density_then_unit")]
    return acquisitions, pairs


def run_panel(panel, destination):
    plan = WORKER.checked_plan(geometry.STUDY)
    source = WORKER.source.read(geometry.STUDY/"inputs/provenance.json")
    clean = np.load(source["files"]["train.labels"])
    truth = np.load(source["files"]["test.labels"])
    np.testing.assert_array_equal(clean, np.load(geometry.native.HUMAN/"clean.npy"))
    digest = WORKER.a.manifests.file_hash
    if (len(clean) != 50000 or len(truth) != 10000
            or digest(source["files"]["train.labels"]) != source["sha256"]["train.labels"]
            or plan["noises"]["cifar100n"]["observed_sha256"] != geometry.native.HUMAN_HASH
            or digest(geometry.native.HUMAN/"human.npy") != geometry.native.HUMAN_HASH
            or digest(source["files"]["test.labels"]) != source["sha256"]["test.labels"]):
        raise ValueError("Changed official annotation or test labels")
    arrays, eligible, _ = WORKER.load_data(geometry.STUDY, plan)
    acquisitions, pairs = panel(eligible)
    union = np.unique(np.concatenate(list(acquisitions.values())))
    labels = clean[union]
    test = WORKER.a.unit_features(arrays["test.features"])
    scale = 100/len(truth)
    counts, positions = {}, {}
    for method, bought in acquisitions.items():
        positions[method] = np.searchsorted(union, bought)
        features = WORKER.a.unit_features(arrays["train.features"][bought])
        votes = np.zeros((len(bought), 100, len(BUDGETS)), dtype=np.uint16)
        for column, budget in enumerate(BUDGETS):
            _, owner = WORKER.evaluate.one_nn(features[:budget], np.arange(budget), test, device="cpu")
            indices = owner*100+truth
            votes[:, :, column] = np.bincount(indices, minlength=2000*100).reshape(2000,100)
        if np.any(votes.sum(axis=(0,1)) != len(truth)):
            raise ValueError("Incomplete nearest-neighbor assignments")
        counts[method] = votes

    summary, original = [], []
    for condition, noise in sorted(plan["noises"].items()):
        annotation = Path(noise["observed_path"])
        if digest(annotation) != noise["observed_sha256"]:
            raise ValueError("Changed observed annotation vector")
        fixed = np.load(annotation)[union][None, :]
        transition = None
        if condition.startswith("asym"):
            groups = P/"cifar100_published_controls_45k_20261129/inputs/superclasses.json"
            transition = geometry.noise_adapters.transition("asym", noise["requested_rate"], 100,
                                                           "cifar100", str(groups)).astype(float)
            transition /= transition.sum(axis=1, keepdims=True)
        synthetic = condition.startswith(("sym", "asym"))
        seed = 20261203 + (1000 if condition.startswith("asym") else 0)
        if synthetic:
            seed += int(noise["requested_rate"]*100)
        rng = np.random.default_rng(seed)
        results = {method: [] for method in acquisitions}
        for block in range(1 + (DRAWS//32 if synthetic else 0)):
            batch = fixed if block == 0 else labels_for_draws(rng, labels, len(clean), condition, transition, 32)
            for method, table in counts.items():
                current = np.arange(len(table))[None, :]
                hits = table[current, batch[:, positions[method]]].sum(axis=1, dtype=np.int32)
                results[method].append(hits * scale)
        results = {method: np.concatenate(values) for method, values in results.items()}
        for method, ref in pairs:
            delta = results[method]-results[ref]
            for budget, actual in zip(BUDGETS, delta[0]):
                original.append(dict(method=method, reference=ref, condition=condition, budget=budget,
                                     actual_pp=actual))
            sampled = delta[1:] if synthetic else delta
            means = sampled.mean(axis=1)
            wins = (sampled > 1e-7).sum(axis=1)
            keep = (means >= 0.5-1e-10) & (wins >= 14)
            coeff = np.zeros((len(union),100))
            for arm, sign in ((method, 1), (ref, -1)):
                coeff[positions[arm]] += sign * counts[arm].mean(axis=2) * scale
            if condition.startswith("sym"):
                expected, sd = symmetric(coeff, labels, noise["requested_rate"], len(clean))
            elif condition.startswith("asym"):
                expected, sd = independent(coeff, labels, transition)
            else:
                expected, sd = delta[0].mean(), 0.
            if abs(means.mean()-expected) > 7*sd/np.sqrt(len(means)) + 1e-8:
                raise ValueError(f"Draws and exact expectation disagree: {condition} {method} {ref}")
            summary.append(dict(method=method, reference=ref, condition=condition, draws=len(wins),
                                original_pp=delta[0].mean(), exact_mean_pp=expected, exact_draw_sd=sd,
                                sampled_mean_pp=means.mean(), low_05=np.quantile(means,.05),
                                high_95=np.quantile(means,.95), average_wins=wins.mean(),
                                prob_14_wins=(wins>=14).mean(), prob_pass=keep.mean()))
        print(condition, "scored", len(sampled), "shared draws", flush=True)
    write(destination/"draw_probabilities.csv", summary)
    write(destination/"draw_observed.csv", original)


if __name__ == "__main__":
    run_panel(original_panel, ROOT)
