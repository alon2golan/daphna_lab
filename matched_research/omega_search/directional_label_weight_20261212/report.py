"""Join original trajectories and native fits using the exact ordered labeled membership."""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_acquisition_scores import KEY, compare, summarize, write

BANKS = ("byol", "simclr", "imagenet50")
CHECKS = (100, 400, 800, 1400)
CASES = ("clean", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50", "cifar100n")


def parent(method):
    return "probcover" if method.endswith("_pc") else "maxherding"


def verify_start(rows, controls):
    start = rows.loc[rows.budget == 100].copy()
    start["method"] = start.method.map(parent)
    check = start.merge(controls, on=KEY + ["method"], validate="many_to_one", suffixes=("", "_ref"))
    assert len(check) == len(start) and check.membership_key.eq(check.membership_key_ref).all()
    for metric in ("mlp", "one_nn"):
        measured = check[metric].notna()
        assert (check[metric] - check[metric + "_ref"])[measured].abs().lt(1e-5).all()


def decisions(folder, pairs, comparisons):
    native = pairs[(pairs.metric == "mlp") & pairs.budget.isin(CHECKS) & (pairs.reference == "best_three")]
    entries = []
    for arm in comparisons:
        for bank in BANKS:
            for condition in (CASES[:-1] if bank == "imagenet50" else CASES):
                g = native[(native.candidate == arm) & (native.bank == bank) & (native.condition == condition)]
                delta = g.delta_pp
                passed = delta.gt(0).sum() >= 3 and delta.mean() >= 0.5
                entries.append(dict(bank=bank, candidate=arm, condition=condition, cells=len(g),
                    wins=delta.gt(0).sum(), mean_pp=delta.mean(),
                    gate="pending" if len(g) != 4 else "pass" if passed else "fail"))
    write(pd.DataFrame(entries), folder / "native_gate.csv")


def report(folder=HERE, comparisons=None, pair_name="paired.csv"):
    counts = sorted(folder.glob("*/counts/*.csv"))
    if not counts:
        return
    rows = pd.concat([pd.read_csv(p) for p in counts], ignore_index=True)
    for (bank, method, case), group in rows.groupby(["bank", "method", "condition"]):
        assert sorted(group.budget) == list(range(100, 1401, 100))
        assert group.test_count.eq(2500 if bank == "imagenet50" else 10000).all()
    key = [*KEY, "method", "test_count", "membership_key"]
    assert not rows.duplicated(KEY+["method"]).any() and rows.seed.eq(0).all()
    assert rows.membership_key.str.fullmatch(r"[a-f0-9]{64}").all()
    files = sorted(folder.glob("*/native/*.csv"))
    if files:
        fits = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        assert fits.mlp.between(0, 100).all()
        rows = rows.merge(fits[key+["mlp"]], how="left", on=key, validate="one_to_one")
        assert rows.mlp.count() == len(fits), "Native score has no paired acquisition receipt"
    else:
        rows["mlp"] = float("nan")
    controls = pd.read_csv(folder.parent / "graph_variance_weight_20261211/accuracy.csv")
    verify_start(rows, controls)
    write(rows, folder / "accuracy.csv")
    if comparisons is None:
        comparisons = {f"directional_{parent}": [f"shuffled_{parent}"] for parent in ("pc", "max")}
    pairs = compare(rows, controls, comparisons, comparisons)
    if len(pairs):
        write(pairs, folder / pair_name)
        write(summarize(pairs), folder / "summary.csv")
        decisions(folder, pairs, comparisons)
    print(f"{len(rows)} 1NN checkpoints, {rows.mlp.count()} native fits")


if __name__ == "__main__":
    report()
