"""Pair a single support change with its frozen classifier and matched external panel."""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
LIB = HERE.parent
sys.path.insert(0, str(LIB))
from paired_acquisition_scores import write

KEY = ["bank", "draw", "condition", "budget", "seed", "annotation_sha256"]
HEAD_KEY = [*KEY, "method", "head"]


def external():
    src = LIB / "prototype_prior_diffusion_20261212"
    original = pd.read_csv(src / "original/paired.csv").assign(draw=0)
    fresh = pd.read_csv(src / "paired.csv").assign(bank="fresh_simclr")
    panels = [df[df.candidate.eq(arm) & df.reference.eq("full_external")]
              for df, arm in [(original, "global_prior"), (fresh, "primary")]]
    return pd.concat(panels)[KEY + ["reference_accuracy", "winning_reference"]]


def replay(rows):
    files = []
    for folder in ["prototype_asymmetric_20261211", "prototype_maxherding_20261211"]:
        for path in (LIB / folder).glob("*/accuracy.csv"):
            df = pd.read_csv(path)
            if path.parent.name == "fresh_simclr":
                df = df.assign(bank="fresh_simclr")
            elif "sample" in df:
                df = df[df["sample"].eq("official_test")].assign(draw=0)
                df = df.assign(simple=df.simple_overall, local=df.local_overall)
            else:
                continue
            if not set(KEY) <= set(df):
                continue
            files.append(df.assign(method="maxherding").melt(
                id_vars=KEY+["method", "membership_key"], value_vars=["simple", "local"],
                var_name="head", value_name="archived"))
    for path in (LIB / "agreement_common_classifier_20261212").glob("*/0/*.csv"):
        df = pd.read_csv(path)
        files.append(df[df.method.eq("probcover")].assign(head="local", archived=df.local))
    controls = pd.concat(files)[HEAD_KEY + ["membership_key", "archived"]].drop_duplicates()
    joined = rows.merge(controls, on=HEAD_KEY, suffixes=("", "_archive"), validate="one_to_one")
    assert joined.membership_key.eq(joined.membership_key_archive).all()
    joined["difference_pp"] = (joined.anchor - joined.archived).round(6)
    assert joined.difference_pp.abs().lt(1e-5).all(), joined.loc[joined.difference_pp.abs().ge(1e-5)]
    return joined[HEAD_KEY + ["membership_key", "anchor", "archived", "difference_pp"]]


def report():
    rows = pd.concat([pd.read_csv(p) for p in sorted(HERE.glob("*/*/accuracy.csv"))], ignore_index=True)
    assert not rows.duplicated(HEAD_KEY).any()
    counts = rows.bank.map(lambda name: 2500 if name == "imagenet50" else 10000)
    assert rows.test_count.eq(counts).all() and rows.membership_key.str.fullmatch("[0-9a-f]{64}").all()
    assert rows[["anchor","cell","half","resultant"]].apply(lambda v: v.between(0,100).all()).all()
    checked = replay(rows)
    rows = rows.merge(external(), on=KEY, how="left", validate="many_to_one")
    assert rows.reference_accuracy.notna().all()
    pieces = []
    for baseline in ["anchor","cell","half","best_fixed","external"]:
        if baseline == "external":
            value, name = rows.reference_accuracy, rows.winning_reference
        elif baseline == "best_fixed":
            alternatives = rows[["anchor","cell","half"]]
            value, name = alternatives.max(axis=1), alternatives.idxmax(axis=1)
        else:
            value, name = rows[baseline], baseline
        pieces.append(rows[HEAD_KEY+["membership_key"]].assign(
            candidate="resultant", reference=baseline, candidate_accuracy=rows.resultant,
            reference_accuracy=value, winning_reference=name, delta_pp=(rows.resultant-value).round(6)))
    paired = pd.concat(pieces, ignore_index=True)
    summary = paired.assign(regime=paired.condition.str.replace(r"^(a?sym)\d+$",r"\1",regex=True)).groupby(
        ["bank","method","head","regime","reference"]).delta_pp.agg(
        cells="size",wins=lambda x:(x>0).sum(),ties=lambda x:(x==0).sum(),mean_pp="mean").reset_index()
    write(checked,HERE/"replay.csv")
    write(paired,HERE/"paired.csv")
    write(summary,HERE/"summary.csv")
    print(len(rows),"measured classifier checkpoints;",len(checked),"archive replays")


if __name__ == "__main__":
    report()
