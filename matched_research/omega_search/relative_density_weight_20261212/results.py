"""Summarize complete paired curves and their predeclared pass decisions."""
import json

import pandas as pd

from orders import ROOT
from score import checked_history, data, membership

LABEL = {"relative_maxherding": "Weighted MaxHerding", "relative_probcover": "Weighted ProbCover"}
REGIMES = ["clean", "symmetric", "asymmetric", "CIFAR-100N"]
BANKS = {"cifar": "CIFAR-100 SimCLR, 45,000 eligible images", "stl": "STL-10 SimCLR, 5,000 eligible images"}


def regime(case):
    if case.startswith("asym"):
        return "asymmetric"
    if case.startswith("sym"):
        return "symmetric"
    return "CIFAR-100N" if case == "cifar100n" else "clean"


def score(values):
    return f"{int(values.gt(0).sum())}/{len(values)}, {values.mean():+.2f}"


def render():
    text = ["# Relative-density coverage results", "",
        "A target receives its local reachability density divided by the mean local reachability density "
        "of its 13 nearest other training images. An image gets less influence when it is isolated relative "
        "to its own neighborhood. Each arm uses its original Gaussian gain or fixed-radius ball. "
        "All acquired labels train the original classifier.", "",
        "Each entry gives strict wins, total paired checkpoints and mean test-accuracy gain in percentage points. "
        "The strongest reference is the best of MaxHerding, full-pool classifier U-Herding and fixed ProbCover "
        "at each budget. Sums across budgets share training and test examples.", ""]
    for bank, title in BANKS.items():
        p = ROOT / bank
        d = pd.read_csv(p / "paired.csv")
        s = pd.read_csv(p / "summary.csv")
        if not s.complete.all() or len(d[d.reference.eq("strongest_three")]) != (360 if bank == "cifar" else 324):
            raise ValueError(f"Incomplete {bank} readouts")
        ids, _, _, truth, cases = data(bank)
        scores = pd.concat([pd.read_csv(p / file) for file in ("nearest.csv", "native.csv")])
        for name, group in scores.groupby("method"):
            order = checked_history(bank, name.removeprefix("relative_"))
            for r in group.itertuples():
                obs, digest = cases[r.condition, r.draw]
                selected = order[:r.budget]
                assert r.annotation_sha256 == digest and r.membership_key == membership(ids[selected], obs[selected])
                assert r.seed == 0 and r.test_count == len(truth)
        d["regime"] = d.condition.map(regime)
        text += ["## " + title, "",
                 "| Acquisition and evaluator | Labels | vs its own parent | vs strongest of three |",
                 "|---|---|---:|---:|"]
        for metric, name in [("mlp", "native MLP"), ("one_nn", "raw 1NN")]:
            for arm in LABEL:
                for label in REGIMES:
                    row = d[d.candidate.eq(arm) & d.metric.eq(metric) & d.regime.eq(label)]
                    if row.empty:
                        continue
                    parent = arm.removeprefix("relative_")
                    text.append(f"| {LABEL[arm]}, {name} | {label} | {score(row[row.reference.eq(parent)].delta_pp)} "
                                f"| {score(row[row.reference.eq('strongest_three')].delta_pp)} |")
        eligible = s[s.metric.eq("mlp") & s.reference.eq("strongest_three") & s.native_pass]
        passes = ", ".join(f"{LABEL[r.candidate]} {r.condition} (draw {r.draw})" for r in eligible.itertuples())
        decision = ("The following conditions met the predefined native rule. " + passes + "."
                    if passes else "No condition met the predefined four-budget native rule.")
        text += ["", decision, ""]
        geom = json.loads((p / "geometry.json").read_text())
        text += [f"At 1,400 labels, weighted MaxHerding shared {geom['maxherding']['overlap']['1400']:,} selections "
                 f"with MaxHerding. Weighted ProbCover shared {geom['probcover']['overlap']['1400']:,} with ProbCover. "
                 f"The target weights' 1st and 99th percentiles were {geom['percentiles']['1']:.3f} and "
                 f"{geom['percentiles']['99']:.3f}.", ""]
        if (p / "neighbor_purity.csv").is_file():
            purity = pd.read_csv(p / "neighbor_purity.csv")
            text += [f"Among 250 images sampled in each weight decile, a target shared its true class with "
                     f"{100*purity.same_class_share.iloc[0]:.1f}% of its 13 neighbors in the bottom decile and "
                     f"{100*purity.same_class_share.iloc[-1]:.1f}% in the top decile. This uses true labels only "
                     f"after every selection was frozen. [Decile counts]({bank}/neighbor_purity.csv)", ""]
        text += [f"[Every paired comparison]({bank}/paired.csv) · [Every condition and draw]({bank}/summary.csv) "
                 f"· [Exact unit replay and design diagnostics]({bank}/geometry.json)", ""]
    text += ["CIFAR has one previously established synthetic annotation draw per family. STL has two symmetric "
             "draws, which must pass separately. The local compute backend reproduces the same-bank original "
             "orders and clean 100-label classifier exactly. [Study design and original LOF paper](PROTOCOL.md)"]
    (ROOT / "RESULTS.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    render()
