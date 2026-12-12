"""Verify the common spectral start and compare later checkpoints separately."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_acquisition_scores import KEY, compare, summarize, write

ARMS = ["seed_pc", "seed_shared_pc"]


def collect():
    controls = pd.read_csv(HERE.parent / "graph_variance_weight_20261211/accuracy.csv")
    spectral = controls.query("method=='spectral_direct'")
    shared = pd.read_csv(HERE.parent/"shared_replacements_20261212/original/accuracy.csv").query("method=='shared_pc'")
    frames = []
    for bank in ("byol", "simclr", "imagenet50"):
        out = HERE / bank
        rows = pd.read_csv(out/"local_nn.csv")
        assert rows.bank.eq(bank).all() and set(rows.method) == set(ARMS)
        assert (rows.different > 0).all() and set(rows.budget) == set(range(100,1401,100))
        assert len(rows) == 28 * (9 if bank == "imagenet50" else 10)
        keys = KEY + ["membership_key", "test_count", "method"]
        if (out/"candidate_nn.csv").is_file():
            remote = pd.read_csv(out/"candidate_nn.csv")
            check = rows.merge(remote, on=keys, validate="one_to_one")
            assert len(check) == len(rows) == len(remote)
            np.testing.assert_allclose(check.one_nn_x, check.one_nn_y, atol=1e-5, rtol=0)
        fits = sorted((out/"native").glob("*.csv"))
        if fits:
            native = pd.concat([pd.read_csv(p) for p in fits], ignore_index=True)
            assert native.mlp.between(0,100).all()
            rows = rows.merge(native[keys+["mlp"]], on=keys, how="left", validate="one_to_one")
            assert rows.mlp.count() == len(native)
        else:
            rows["mlp"] = np.nan
        start = rows.query("budget==100")
        check = start.merge(spectral, on=KEY+["membership_key"], validate="many_to_one")
        assert len(check) == len(start)
        for metric in ("one_nn","mlp"):
            valid = check[metric+"_x"].notna() & check[metric+"_y"].notna()
            np.testing.assert_allclose(check.loc[valid,metric+"_x"], check.loc[valid,metric+"_y"], atol=1e-5,rtol=0)
        frames.append(rows)
    data = pd.concat(frames,ignore_index=True)
    pairs = compare(pd.concat([data, spectral, shared],ignore_index=True), controls, ARMS,
        {"seed_pc":["spectral_direct"], "seed_shared_pc":["shared_pc","spectral_direct","seed_pc"]})
    write(data,HERE/"accuracy.csv")
    write(pairs,HERE/"paired.csv")
    summary = pd.concat([summarize(sub).assign(phase=phase) for phase,sub in [
        ("initial",pairs.query("budget==100")), ("later",pairs.query("budget>100")), ("all",pairs)]])
    write(summary,HERE/"summary.csv")
    print(summary.query("phase=='later' and regime=='clean' and reference=='best_three'").round(3).to_string(index=False))


if __name__ == "__main__":
    collect()
