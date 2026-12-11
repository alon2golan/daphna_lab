"""Pair the native pilot with the archived full-pool references and preserve completed rows."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["bank","condition","budget","seed","annotation_sha256"]
REFS = ["maxherding","probcover","uherding"]
ARMS = ["pc_calibrated","pc_balanced_coverage","gaussian_balanced_coverage"]


def paired(source):
    new = pd.read_csv(source)
    assert not new.duplicated(KEY+["method"]).any()
    assert new.method.isin(ARMS).all() and new.budget.isin([100,400,800,1400]).all()
    assert new.bank.isin(["byol","simclr","imagenet50"]).all() and new.seed.eq(0).all()
    assert new.condition.isin(["clean","sym20","sym30","sym40","sym50","asym40","cifar100n"]).all()
    assert not (new.bank.eq("imagenet50") & new.condition.eq("cifar100n")).any()
    assert new[["mlp","one_nn"]].notna().all().all()
    pieces = [new]
    for bank, cells in new.groupby("bank"):
        archive = pd.read_csv(ROOT.parent / "adaptive_coverage/split_20261208/exports" / bank / "accuracy.csv")
        hits = cells[KEY].drop_duplicates().merge(archive[archive.method.isin(REFS)].assign(bank=bank),on=KEY)
        assert len(hits) == len(cells[KEY].drop_duplicates()) * len(REFS)
        pieces.append(hits[new.columns])
    return pd.concat(pieces, ignore_index=True).sort_values(KEY+["method"])


def publish(source):
    dest = ROOT / "pilot_accuracy.csv"
    table = paired(source)
    if dest.exists():
        prior = pd.read_csv(dest)
        if len(prior):
            keys = KEY+["method"]
            old = prior.set_index(keys).sort_index()
            current = table.set_index(keys)
            pd.testing.assert_frame_equal(old, current.loc[old.index,old.columns])
    temp = dest.with_suffix(".tmp")
    table.to_csv(temp,index=False)
    temp.replace(dest)
    print(f"{len(table[table.method.isin(ARMS)])}/240 native checkpoints paired")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source",type=Path)
    publish(cli.parse_args().source)
