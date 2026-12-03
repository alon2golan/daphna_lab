"""Pair the five-budget geometric ablations with H and all original references."""
import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SCREENS = {
    "per_pick_support": "per_pick_uncovered_support",
    "integrated_support": "integrated_uncovered_support",
    "shared_support": "shared_uncovered_support",
    "budget_radius": "budget_radius_support",
    "equal_mass": "equal_mass_support",
}
PRIMARY = ["uncovered_support", "maxherding", "uherding", "bootstrap"]
BUDGETS = [400, 800, 1200, 1600, 2000]
CONDITIONS = ["clean", "cifar100n", *[f"{kind}{rate}" for kind in ["sym", "asym"] for rate in [20, 30, 40, 50]]]
KEY = ["seed", "condition", "budget", "annotation_sha256"]
HUMAN = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"


def score(screen):
    candidate = SCREENS[screen]
    new_controls = {"budget_radius": ["fixed_mean_radius_support"],
                    "equal_mass": ["global_equal_edges_support"]}.get(screen, [])
    required = PRIMARY + new_controls
    sources = {
        ROOT/screen/"accuracy.csv": [candidate, *new_controls],
        ROOT/"support/accuracy.csv": [PRIMARY[0]],
        ROOT.parent/"results/accuracy.csv": PRIMARY[1:],
        ROOT/"published_uherding/accuracy.csv": ["released_uherding_byol"],
        ROOT.parent/"all_label/probcover_native.csv": ["probcover"],
    }
    frames = []
    for path, methods in sources.items():
        data = pd.read_csv(path)
        part = data[data.method.isin(methods) & data.budget.isin(BUDGETS)]
        if len(part) != len(methods)*len(CONDITIONS)*len(BUDGETS) or not part.seed.eq(0).all():
            raise ValueError(f"Expected complete seed-zero native observations in {path}")
        frames.append(part)
    pair = pd.concat(frames, ignore_index=True)
    if (set(pair.condition) != set(CONDITIONS) or pair.groupby("condition").annotation_sha256.nunique().ne(1).any()
            or not pair.loc[pair.condition.eq("cifar100n"),"annotation_sha256"].eq(HUMAN).all()):
        raise ValueError("Condition or annotation mismatch")
    output = []
    for metric in ("mlp", "one_nn"):
        wide = pair.pivot(index=KEY, columns="method", values=metric)
        if wide.isna().any().any():
            raise ValueError("Missing matched result")
        cells = {"all_ten": wide, **dict(tuple(wide.groupby(level="condition")))}
        for condition, data in cells.items():
            refs = [*required, "released_uherding_byol", "probcover"]
            diffs = data[refs].rsub(data[candidate], axis=0).round(7)
            joint = int(diffs[PRIMARY].gt(0).all(axis=1).sum())
            passes = ((diffs[PRIMARY].mean().ge(.5-1e-9) & diffs[PRIMARY].gt(0).sum().ge(4)).all()
                      if condition != "all_ten" else None)
            additional = {}
            if new_controls:
                margins = diffs[required].mean().ge(.5-1e-9)
                majorities = diffs[required].gt(0).sum().ge(4)
                additional = dict(joint_wins_five=int(diffs[required].gt(0).all(axis=1).sum()),
                                  passes_all_five=(margins & majorities).all() if condition != "all_ten" else None)
            for ref in refs:
                d = diffs[ref]
                output.append(dict(method=candidate, condition=condition, metric=metric, reference=ref,
                                   candidate_accuracy=data[candidate].mean(), reference_accuracy=data[ref].mean(),
                                   mean_pp=d.mean(), wins=d.gt(0).sum(), ties=d.eq(0).sum(), n=len(d),
                                   joint_wins_four=joint, passes_all_four=passes, **additional))
    pd.DataFrame(output).to_csv(ROOT/screen/"summary.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", choices=SCREENS)
    score(parser.parse_args().screen)
