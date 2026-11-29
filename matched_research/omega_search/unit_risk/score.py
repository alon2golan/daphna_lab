"""Pair the risk-only measurements against original max and bootstrap histories."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIMARY = (400, 800, 1200, 1600, 2000)
SEEDS = (20261129, 20261130, 20261201)


def paired(replication=False):
    if replication:
        rows = pd.concat([pd.read_csv(ROOT / f"replicate_{s}.csv") for s in (20261202, 20261203)])
        cells = 2 * 10 * 20
    else:
        risk = pd.concat([pd.read_csv(ROOT / f"pilot_{seed}.csv") for seed in SEEDS])
        controls = pd.concat([pd.read_csv(ROOT.parent / "gain" / f"pilot_{seed}.csv") for seed in SEEDS])
        rows = pd.concat([risk, controls[controls.method.isin(["maxherding", "bootstrap"])]])
        cells = len(SEEDS) * 8 * 20
    keys = ["pool_seed", "pool_sha256", "condition", "budget"]
    grid = rows.pivot(index=keys, columns="method", values="one_nn").reset_index()
    if len(grid) != cells or grid.isna().any().any():
        raise ValueError("Incomplete paired experiment")
    first = rows[rows.budget == 100]
    if not first.groupby("pool_seed").acquired_order_sha256.nunique().eq(1).all():
        raise ValueError("Different initial 100 per seed")
    grid = grid[grid.budget.isin(PRIMARY)].copy()
    grid["domain"] = grid.condition.str.replace(r"^(sym|asym)\d+$", r"\1", regex=True)
    for ref in ("maxherding", "bootstrap"):
        grid[f"vs_{ref}"] = grid.risk_only - grid[ref]
    return grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication", action="store_true")
    grid = paired(parser.parse_args().replication)
    for dims in (["condition"], ["domain"], ["domain", "pool_seed"]):
        for group, part in grid.groupby(dims):
            print(group, len(part), end=" ")
            for ref in ("maxherding", "bootstrap"):
                d = part[f"vs_{ref}"]
                print(f"  vs {ref}: {d.mean():+.3f}, wins {(d>1e-8).sum()}",end="")
            print()
