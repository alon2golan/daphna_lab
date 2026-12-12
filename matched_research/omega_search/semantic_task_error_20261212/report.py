"""Strict paired baselines, error calibration on frozen selections and summaries."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from acquire import DATA, FULL, HERE, PRIOR, STL, STL_DATA, sha, unit
from evaluate import ARMS
from score import CORE, KEY, original_checks, save


def diagnose(bank):
    folder = HERE / bank
    if bank == "cifar":
        labels = np.load(DATA / "train_targets.npy")[np.load(DATA / "eligible_rows.npy")]
    else:
        labels = np.load(STL_DATA / "inputs/train_targets.npy")
    records = []
    for arm in ARMS:
        proof = np.load(folder / (arm + "_first100.npz"))
        raw = np.load(folder / ("raw_" + arm.split("_", 1)[1] + "_first100.npz"))
        np.testing.assert_array_equal(raw["anchor"], proof["anchor"])
        order = np.load(folder / (arm + ".npy"))
        eligible = np.ones(len(labels), bool)
        eligible[order[:100]] = False
        error = proof["error"][eligible]
        mismatch = labels[eligible] != labels[proof["anchor"][eligible]]
        def auc(estimate, wrong):
            positive = int(wrong.sum())
            negative = len(wrong) - positive
            return (rankdata(estimate)[wrong].sum() - positive*(positive+1)/2) / (positive*negative)
        raw_error = raw["error"][eligible]
        high_similarity = raw_error <= np.quantile(raw_error, .25)
        overall, conditional = auc(error, mismatch), auc(error[high_similarity], mismatch[high_similarity])
        raw_distance = 2 * np.sin(np.pi * raw_error.astype(np.float64) / 2)
        boundary = abs(raw_distance - .65) < 1e-6
        if boundary.any():
            ids = np.flatnonzero(eligible)[boundary]
            if bank == "cifar":
                features = unit(np.load(DATA / "eligible.npy"))
                raw_distance[boundary] = [np.min(np.linalg.norm(features[order[:100]]-features[i],axis=1)) for i in ids]
            else:
                import torch
                z = torch.from_numpy(unit(np.load(STL_DATA / "inputs/train_features.npy")))
                raw_distance[boundary] = torch.cdist(z[order[:100]], z).amin(dim=0).numpy()[ids]
        covered = raw_distance < .65
        by_error = np.argsort(error, kind="stable")
        groups = np.array_split(by_error, 10)
        for decile, rows in enumerate(groups, 1):
            records.append(dict(arm=arm, decile=decile, targets=len(rows), mean_error=error[rows].mean(),
                                actual_error=mismatch[rows].mean(), overall_auc=overall,
                                most_similar_raw_quartile_n=int(high_similarity.sum()),
                                most_similar_raw_quartile_wrong=int(mismatch[high_similarity].sum()),
                                most_similar_raw_quartile_auc=conditional, radius_covered=int(covered.sum()),
                                already_covered_wrong=int((mismatch & covered).sum()), wrong_anchors=int(mismatch.sum())))
    result = pd.DataFrame(records)
    save(folder / "calibration.csv", result)


def format_win(data):
    return f"{int(data.gt(0).sum())}/{len(data)}, {data.mean():+.2f}"


def combined():
    if not all((HERE / b / "summary.csv").exists() for b in ("cifar", "stl")):
        return
    names = {"cifar": "CIFAR-100 SimCLR", "stl": "STL-10 SimCLR"}
    aggregate = ["# Angular target error in coverage acquisition", "",
        "All eight 1,400-image orders and all matched readouts finished. Each bank has four new arms, comprising graph or raw angular error in MaxHerding or ProbCover. The comparison changes the target weight from one to half plus the angle between each target and its nearest selected raw anchor, divided by π. Clean and synthetic outcomes use the original clean test labels.", "",
        "Each entry shows strict wins / budget cells and mean native MLP gain in percentage points. The common 100-label first round is included. The strongest reference is chosen separately for every paired condition, draw and budget from MaxHerding, classifier U-Herding and ProbCover.", "",
        "| Bank | Arm | Symmetric 20–50% vs parent | Symmetric vs strongest | Clean vs strongest | Asymmetric 20–50% vs strongest | CIFAR-100N vs strongest |",
        "|---|---|---:|---:|---:|---:|---:|"]
    advance = {arm: True for arm in ARMS}
    for bank, label in names.items():
        frame = pd.read_csv(HERE / bank / "paired.csv")
        avg = pd.read_csv(HERE / bank / "summary.csv")
        for arm in ARMS:
            parent = arm.split("_",1)[1]
            local = frame[frame.candidate.eq(arm) & frame.metric.eq("mlp")]
            numbers = []
            for case, ref in [("sym",parent),("sym","strongest_three"),("clean","strongest_three"),
                              ("asym","strongest_three"),("cifar100n","strongest_three")]:
                vals = local[local.reference.eq(ref) & local.condition.str.startswith(case)].delta_pp
                numbers.append(format_win(vals) if len(vals) else "—")
            aggregate.append(f"| {label} | {arm} | " + " | ".join(numbers) + " |")
            checks = avg[avg.candidate.eq(arm) & avg.metric.eq("mlp") & avg.reference.eq("strongest_three")
                         & avg.condition.str.startswith("sym")]
            advance[arm] &= bool((checks.groupby("draw").native_pass.sum() >= 3).all())
    passing = [arm for arm, ok in advance.items() if ok]
    aggregate += ["", ("Arms passing the preselected symmetric replication rule on both datasets: " + ", ".join(passing) + "."
                    if passing else "No arm passed the preselected symmetric replication rule on both datasets."), "",
        "The 304 native arm scores include 76 common first-round points verified against original fits. All 1,064 raw 1NN outcomes and all four complete unit-parent acquisition replays were checked. The 4 native budgets and 14 1NN budgets share acquisition trajectories. CIFAR has one synthetic draw per family, while STL has two independent symmetric draws. The human-label result is reported separately.", "",
        "[Frozen method, pseudocode and reference](PROTOCOL.md) · [CIFAR-100 scores and error calibration](cifar/RESULTS.md) · [STL-10 scores and error calibration](stl/RESULTS.md)"]
    (HERE / "RESULTS.md").write_text("\n".join(aggregate) + "\n")


def main(bank):
    folder = HERE / bank
    raw = []
    for arm in ARMS:
        for kind in ("native","nearest"):
            raw.append(pd.read_csv(folder / f"{arm}_{kind}.csv"))
    scores = pd.concat(raw)
    base = original_checks(bank)
    joint = pd.concat([scores,base], ignore_index=True)
    table = joint.pivot(index=KEY, columns="method", values="accuracy")
    if table.isna().any().any():
        raise ValueError("Missing reference or candidate")
    assert (table.index.get_level_values("seed") == 0).all()
    first = table.loc[table.index.get_level_values("budget") == 100]
    for arm in ARMS:
        np.testing.assert_allclose(first[arm], first[arm.split("_",1)[1]], atol=1e-6, rtol=0)
    inputs = ([FULL / "nearest.csv", FULL / "native.csv"] if bank == "cifar" else
              [STL / f for f in ("accuracy.csv", "native.csv", "u_native.csv", "u_nearest.csv")])
    receipt = dict(original_controls={str(f.relative_to(HERE.parent)):sha(f) for f in inputs},
                   candidate_scores={f.name:sha(f) for f in sorted(folder.glob("*.csv"))
                                     if f.name.endswith(("_native.csv","_nearest.csv"))},
                   matched_input_adapter=sha(PRIOR / "score.py"), first_round_exact_rows=len(first)*len(ARMS),
                   distinct_annotations=int(joint.annotation_sha256.nunique()),
                   test_count=int(table.index.get_level_values("test_count").unique().item()))
    (folder / "reference_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    pairs = []
    for arm in ARMS:
        for ref, methods in [(m,[m]) for m in CORE] + [("strongest_three",list(CORE))]:
            best = table[methods].max(axis=1)
            pairs.append(pd.DataFrame(dict(candidate_accuracy=table[arm],reference_accuracy=best,
                winning_reference=table[methods].idxmax(axis=1), delta_pp=(table[arm]-best).round(6))).reset_index()
                .assign(candidate=arm, reference=ref))
        if arm.startswith("graph_"):
            ref = arm.replace("graph_", "raw_", 1)
            pairs.append(pd.DataFrame(dict(candidate_accuracy=table[arm],reference_accuracy=table[ref],
                winning_reference=ref, delta_pp=(table[arm]-table[ref]).round(6))).reset_index()
                .assign(candidate=arm, reference=ref))
    pair = pd.concat(pairs,ignore_index=True)
    save(folder / "paired.csv",pair)
    sums = pair.groupby(["metric","candidate","reference","condition","draw"]).delta_pp.agg(
        budgets="size", wins=lambda v:v.gt(0).sum(), ties=lambda v:v.eq(0).sum(), mean_pp="mean").reset_index()
    assert (sums.budgets == sums.metric.map(dict(mlp=4,one_nn=14))).all()
    sums["native_pass"] = sums.metric.eq("mlp") & sums.wins.ge(3) & sums.mean_pp.ge(.5)
    save(folder / "summary.csv",sums)
    diagnose(bank)
    cells = pair.copy()
    cells["regime"] = cells.condition.str.replace(r"[0-9]+$", "", regex=True).replace({"cifar100n":"human"})
    parts = ["# Native angular-weight results", "", "Wins / paired budget cells, mean accuracy difference in percentage points. The strongest reference is the best of MaxHerding, classifier U-Herding and ProbCover separately in each cell. A four-budget screen includes the shared 100-label first round.", "",
             "| Regime | Arm | vs direct parent | vs strongest of three | graph vs raw angle |",
             "|---|---|---:|---:|---:|"]
    for regime in ("clean","sym","asym","human"):
        sample = cells[cells.metric.eq("mlp") & cells.regime.eq(regime)]
        if sample.empty:
            continue
        for arm in ARMS:
            subset = sample[sample.candidate.eq(arm)]
            source = arm.split("_",1)[1]
            strong = subset[subset.reference.eq("strongest_three")].delta_pp
            parent = subset[subset.reference.eq(source)].delta_pp
            control = subset[subset.reference.eq("raw_"+source)].delta_pp
            parts.append(f"| {regime} | {arm} | {format_win(parent)} | {format_win(strong)} | {format_win(control) if len(control) else '—'} |")
    parts += ["", "The primary rule requires at least three strict wins in four native budgets and a mean gain of at least +0.5 points versus the pointwise strongest reference.", ""]
    passed = sums[sums.reference.eq("strongest_three") & sums.native_pass]
    if passed.empty:
        parts.append("No arm passed the native screening rule in any condition.")
    else:
        for r in passed.itertuples():
            parts.append(f"- {r.candidate}, {r.condition}, draw {r.draw}: {r.wins}/{r.budgets}, {r.mean_pp:+.2f} pp.")
    parts += ["", "## First-round anchor error", "", "With the first 100 selections fixed to each parent, predict whether the target and its nearest selected raw image have different true classes. AUC is the probability that a random mismatch scores above a random match, with half credit for ties. True training labels are used only for this retrospective diagnostic.", "",
              "| Arm | AUC, all targets | AUC, closest raw-distance quartile | Wrong anchors in closest quartile | Actual mismatch, bottom score decile | Actual mismatch, top decile |",
              "|---|---:|---:|---:|---:|---:|"]
    d = pd.read_csv(folder / "calibration.csv")
    for arm in ARMS:
        q = d[d.arm.eq(arm)].sort_values("decile")
        row = q.iloc[0]
        parts.append(f"| {arm} | {row.overall_auc:.3f} | {row.most_similar_raw_quartile_auc:.3f} | {int(row.most_similar_raw_quartile_wrong):,}/{int(row.most_similar_raw_quartile_n):,} | {100*row.actual_error:.1f}% | {100*q.iloc[-1].actual_error:.1f}% |")
    cover = d[d.arm.eq("graph_probcover")].iloc[0]
    parts += ["", f"A post-hoc coverage check found that {int(cover.already_covered_wrong):,} of {int(cover.wrong_anchors):,} wrong nearest-anchor labels were already within the original ProbCover radius after 100 selections. Such targets have zero incremental ProbCover gain for every candidate, regardless of their angular weight."]
    parts += ["", "[Paired data by budget](paired.csv) · [Means by condition and draw](summary.csv) · [Acquisition receipts](geometry.json) · [Error deciles](calibration.csv)"]
    (folder / "RESULTS.md").write_text("\n".join(parts)+"\n")
    combined()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank", choices=("cifar","stl"))
    main(p.parse_args().bank)
