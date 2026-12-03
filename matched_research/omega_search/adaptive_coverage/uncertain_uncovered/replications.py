"""Report matched absolute performance and gains across noise draws and subpools."""
from pathlib import Path

import pandas as pd


STUDY = Path(__file__).resolve().parents[1]
CANDIDATE = "outer_bootstrap_support"
REFERENCES = ("maxherding", "uherding", "bootstrap", "uncovered_support", "inner_bootstrap_support", "probcover")
KEY = ["condition", "budget", "seed", "annotation_sha256"]


def read(path, metric):
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path, dtype={"annotation_sha256": str})
    if metric not in frame:
        raise ValueError(f"Missing {metric} in {path}")
    return frame[frame.budget >= 400]


def comparisons(candidate, baseline, metric, group, expected):
    rows = []
    if candidate.empty or baseline.empty:
        return rows
    mask = baseline.method.isin(REFERENCES)
    baseline = baseline.loc[mask]
    for (fold, condition), part in candidate.groupby([group, "condition"]):
        for name in REFERENCES:
            control = baseline[(baseline.method == name) & (baseline[group] == fold)]
            paired = part.merge(control, on=KEY, suffixes=("_candidate", "_control"), validate="one_to_one")
            if paired.empty:
                continue
            difference = paired[f"{metric}_candidate"] - paired[f"{metric}_control"]
            sample = len(paired)
            needed = 14 if expected == 17 else 4
            wins = int((difference > 0.000001).sum())
            rows.append(dict(fold=fold, condition=condition, reference=name, metric=metric,
                             budgets=sample, expected=expected, candidate=paired[f"{metric}_candidate"].mean(),
                             control=paired[f"{metric}_control"].mean(), gain_pp=difference.mean(), wins=wins,
                             passes=bool(difference.mean() >= 0.5-1e-10 and wins >= needed) if sample == expected else None))
    return rows


def main():
    pool_dir = STUDY / "uncertain_pool_confirmation"
    pool = read(pool_dir / "one_nn.csv", "one_nn")
    if not pool.empty:
        pool["seed"] = pool.pool_seed
        candidates = pool[pool.method == CANDIDATE]
        rows = comparisons(candidates, pool, "one_nn", "pool_seed", 17)
        pd.DataFrame(rows).to_csv(pool_dir / "paired_summary.csv", index=False, float_format="%.6f")

    draw_dir = STUDY / "uncertain_draw_confirmation"
    rows = []
    for metric, file in (("one_nn", "one_nn.csv"), ("mlp", "accuracy.csv")):
        candidates = read(draw_dir / file, metric)
        if candidates.empty:
            continue
        hard = read(STUDY / "support_confirmation" / file, metric)
        archived = read(STUDY.parent / "backup_consensus/asym40_validation/accuracy.csv", metric)
        # Those archived heads have the same seed zero on both primary draws.
        archived = archived[archived.condition == "asym40"].copy()
        archived["replicate"] = archived.noise_draw.astype(str).map({"20261231": 1, "20270101": 2})
        if archived.replicate.isna().any():
            raise ValueError("Unexpected primary noise draw")
        additional = read(STUDY / "density/confirmation" / file, metric)
        probcover = read(STUDY / "fresh_probcover" / file, metric)
        for scope, count, baseline in (("primary", 17, archived), ("five", 5, additional)):
            if not hard.empty:
                baseline = pd.concat([baseline, hard[hard.scope == scope]], ignore_index=True)
            if not probcover.empty:
                baseline = pd.concat([baseline, probcover[probcover.scope == scope]], ignore_index=True)
            group_rows = comparisons(candidates[candidates.scope == scope], baseline, metric, "replicate", count)
            rows.extend(dict(scope=scope, **r) for r in group_rows)
    if rows:
        pd.DataFrame(rows).to_csv(draw_dir / "paired_summary.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
