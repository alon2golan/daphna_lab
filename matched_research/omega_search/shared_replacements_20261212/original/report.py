"""Compare only matched histories, retaining unobserved native fits as missing."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LIB = HERE.parent.parent
sys.path.insert(0, str(LIB))
from paired_acquisition_scores import KEY, compare, summarize, write


def report():
    controls = pd.read_csv(LIB / "graph_variance_weight_20261211/accuracy.csv")
    frames = []
    for bank in ("byol", "simclr", "imagenet50"):
        folder = HERE / bank
        if not (folder / "candidate_nn.csv").exists():
            continue
        rows = pd.read_csv(folder / "candidate_nn.csv")
        assert rows.bank.eq(bank).all() and rows.seed.eq(0).all()
        assert rows.test_count.eq(2500 if bank == "imagenet50" else 10000).all()
        assert set(rows.method) == {"shared_pc", "independent_pc"}
        cases = {"clean", *(f"{s}{r}" for s in ("sym", "asym") for r in (20, 30, 40, 50))}
        if bank != "imagenet50":
            cases.add("cifar100n")
        assert set(rows.condition) == cases
        assert all(sorted(x) == list(range(100, 1401, 100))
                   for x in rows.groupby(["method", "condition"]).budget.agg(list))
        assert len(rows) == 2 * len(cases) * 14
        paths = sorted((folder / "native").glob("*.csv"))
        if paths:
            native = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
            on = KEY + ["method", "membership_key", "test_count"]
            rows = rows.merge(native[on + ["mlp"]], how="left", on=on, validate="one_to_one")
            assert native.mlp.between(0, 100).all() and rows.mlp.count() == len(native)
        else:
            rows["mlp"] = np.nan
        frames.append(rows)
    if not frames:
        print("Awaiting the first verified 1NN export.")
        return
    raw = pd.concat(frames, ignore_index=True)
    first = raw[raw.budget.eq(100)].merge(
        controls[controls.method.eq("probcover")], on=KEY, validate="many_to_one", suffixes=("", "_ref"))
    assert len(first) == raw.budget.eq(100).sum()
    assert first.membership_key.eq(first.membership_key_ref).all()
    for metric in ("one_nn", "mlp"):
        done = first[metric].notna()
        np.testing.assert_allclose(first.loc[done, metric], first.loc[done, metric+"_ref"], atol=1e-6)
    pairs = compare(raw, controls, ["shared_pc", "independent_pc"], {"shared_pc": ["independent_pc"]})
    summary = summarize(pairs)
    write(raw, HERE / "accuracy.csv")
    write(pairs, HERE / "paired.csv")
    write(summary, HERE / "summary.csv")
    print("Verified", int(raw.mlp.count()), "native and", len(raw), "1NN scores.")
    print(summary.query('candidate=="shared_pc" and metric=="mlp" and reference in ["best_three", "independent_pc"]').to_string(index=False))


if __name__ == "__main__":
    report()
