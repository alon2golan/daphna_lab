"""Pair the fully crossed raw/root and uncovered/vote-discounted studies."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RAW = ("uncovered_support", "vote_discount_support")
NEW = ["sqrt_" + arm for arm in RAW]
PRIMARY = ["maxherding", "uherding", "bootstrap"]
CONTEXT = ["js", "broadcast_js", "released_uherding_byol", "probcover", "typiclust", "npc", "weighted_npc"]
KEY = ["condition", "budget", "seed", "annotation_sha256"]
HUMAN = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"


def main():
    fits = pd.read_csv(HERE/"accuracy.csv")
    replay = pd.read_csv(HERE/"one_nn.csv")
    matched = fits.merge(replay, on=[*KEY, "method", "membership_key"], validate="one_to_one", suffixes=("", "_cpu"))
    if len(matched) != 400 or len(fits) != 400 or len(replay) != 400 or (matched.one_nn-matched.one_nn_cpu).abs().max() > .021:
        raise ValueError("Missing or inconsistent native and 1NN replays")
    sources = [(BASE/"support/accuracy.csv", RAW), (BASE.parent/"results/accuracy.csv", [*PRIMARY, "js", "broadcast_js"]),
               (BASE/"published_uherding/accuracy.csv", ["released_uherding_byol"]),
               (BASE/"partition/published_typiclust/accuracy.csv", ["typiclust"]),
               (BASE/"published_npc/accuracy.csv", ["npc", "weighted_npc"]),
               (BASE.parent/"all_label/probcover_native.csv", ["probcover"])]
    frames = [fits]
    for path, arms in sources:
        rows = pd.read_csv(path)
        frames.append(rows[rows.method.isin(arms)])
    data = pd.concat(frames, ignore_index=True)
    if (not data.seed.eq(0).all() or data.groupby("condition").annotation_sha256.nunique().ne(1).any()
            or not data.loc[data.condition.eq("cifar100n"), "annotation_sha256"].eq(HUMAN).all()):
        raise ValueError("Reference or annotation mismatch")
    rows = []
    for metric in ("mlp", "one_nn"):
        wide = data[data.budget >= 400].pivot(index=KEY, columns="method", values=metric)
        if len(wide) != 170 or wide.isna().any().any():
            raise ValueError("Expected ten conditions and 17 budgets for all arms")
        for domain, part in {"all_ten": wide, **dict(tuple(wide.groupby(level="condition")))}.items():
            for method, raw in zip(NEW, RAW):
                refs = list(dict.fromkeys([raw, "uncovered_support", *PRIMARY, *CONTEXT]))
                deltas = part[refs].rsub(part[method], axis=0).round(7)
                joint = deltas[PRIMARY].gt(0).all(axis=1).sum()
                for ref in refs:
                    d = deltas[ref]
                    rows.append(dict(method=method, condition=domain, metric=metric, reference=ref,
                                     candidate_accuracy=part[method].mean(), reference_accuracy=part[ref].mean(),
                                     mean_pp=d.mean(), wins=d.gt(0).sum(), ties=d.eq(0).sum(), n=len(d),
                                     joint_wins_herding=joint))
    pd.DataFrame(rows).to_csv(HERE/"summary.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
