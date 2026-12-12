"""Join original trajectories and native fits using the exact ordered labeled membership."""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_acquisition_scores import KEY, compare, summarize, write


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
        rows = rows.merge(fits[key+["mlp"]], how="left", on=key, validate="one_to_one")
        assert rows.mlp.count() == len(fits), "Native score has no paired acquisition receipt"
    else:
        rows["mlp"] = float("nan")
    write(rows, folder / "accuracy.csv")
    controls = pd.read_csv(folder.parent / "graph_variance_weight_20261211/accuracy.csv")
    if comparisons is None:
        comparisons = {f"directional_{parent}": [f"shuffled_{parent}"] for parent in ("pc", "max")}
    pairs = compare(rows, controls, comparisons, comparisons)
    if len(pairs):
        write(pairs, folder / pair_name)
        write(summarize(pairs), folder / "summary.csv")
    print(f"{len(rows)} 1NN checkpoints, {rows.mlp.count()} native fits")


if __name__ == "__main__":
    report()
