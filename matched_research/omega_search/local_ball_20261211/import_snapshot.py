"""Validate a Phoenix snapshot against archived controls and export matched gains."""
import argparse
from pathlib import Path

import pandas as pd

from score import BUDGETS, KEYS, REFERENCES, score

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent/"adaptive_coverage/split_20261208/exports"
CONTROL = "radius_outer_bootstrap"
METHODS = {"local_ball", "density_vote", CONTROL+"_exp", CONTROL+"_log"}


def publish(source):
    data = pd.read_csv(source)
    keys = ["bank", "condition", "budget", "method", "seed"]
    assert len(data) and not data.duplicated(keys).any()
    assert set(data.method) <= METHODS and set(data.budget) <= BUDGETS
    assert data.seed.eq(0).all() and data.membership_key.str.fullmatch("[a-f0-9]{64}").all()
    ordered = data.set_index(keys).sort_index()
    dest = ROOT/"candidate_accuracy.csv"
    if dest.exists():
        old = pd.read_csv(dest).set_index(keys).sort_index()
        pd.testing.assert_frame_equal(old, ordered.loc[old.index, old.columns])
    summaries = []
    for bank, candidate in data.groupby("bank"):
        archive = pd.read_csv(ARCHIVE/bank/"accuracy.csv")
        refs = archive[archive.method.isin(REFERENCES)]
        paired = candidate.merge(refs[refs.method.eq("maxherding")][KEYS], on=KEYS, validate="many_to_one")
        assert len(paired) == len(candidate)
        curves = candidate[candidate.method.str.startswith(CONTROL+"_")]
        if len(curves):
            linear = archive[archive.method.eq(CONTROL)]
            joined = curves.merge(linear, on=KEYS, suffixes=("", "_ref"), validate="many_to_one")
            assert len(joined) == len(curves)
            first = joined[joined.budget.eq(100)]
            assert first.membership_key.eq(first.membership_key_ref).all()
        report = score(pd.concat([refs, candidate]), bank)
        if len(curves):
            # Budget 100 is the identical acquisition for all three uncertainty shapes.
            later = joined[joined.budget.gt(100)]
            for metric in ("mlp", "one_nn"):
                delta = (later[metric] - later[metric+"_ref"]).round(6)
                direct = later.assign(d=delta, win=delta.gt(0)).groupby(["method","condition","seed"]).agg(
                    linear_paired=("d","count"), linear_pp=("d","mean"), linear_wins=("win","sum"))
                for key, row in direct.iterrows():
                    ix = report.metric.eq(metric) & report.method.eq(key[0]) & report.condition.eq(key[1]) & report.seed.eq(key[2])
                    report.loc[ix, row.index] = row.to_numpy()
        summaries.append(report)
    for table, path in [(ordered.reset_index(), dest), (pd.concat(summaries), ROOT/"candidate_screen.csv")]:
        temp = path.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        temp.replace(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("snapshot", type=Path)
    publish(cli.parse_args().snapshot)
