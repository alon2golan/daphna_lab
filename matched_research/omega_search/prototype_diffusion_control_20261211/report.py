from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MAX = ROOT.parent / "prototype_maxherding_20261211"
STL = ROOT.parent / "prototype_stl10_20261211"
KEY = ["bank","draw","condition","budget","seed","annotation_sha256"]
MATCH = [*KEY,"membership_key","test_count"]


def readout_inputs(bank):
    if bank == "stl10":
        raw = pd.concat([pd.read_csv(p) for p in (STL/"authors_readouts").glob("heads*.csv")])
        raw = raw[raw.method.isin(["local","global"])].rename(columns={"noise_draw":"draw"}).pivot(
            index=MATCH,columns="method",values="accuracy").reset_index()
        tables = [pd.read_csv(STL/name) for name in ("screen_paired.csv","all_paired.csv") if (STL/name).is_file()]
        panel = pd.concat(tables).rename(columns={"noise_draw":"draw"}).assign(seed=0).drop_duplicates(KEY+["reference"], keep="last")
        return raw, panel[panel.reference.eq("best_available")]
    orig = pd.read_csv(MAX/bank/"accuracy.csv").assign(draw=0)
    fresh = [pd.read_csv(path) for path in (MAX/"confirmation").glob(f"20*/{bank}/readouts.csv")]
    raw = pd.concat([orig[orig["sample"].eq("official_test")],*fresh])
    panel = pd.read_csv(MAX/"paired.csv").assign(draw=0)
    panel = panel[panel["sample"].eq("official_test") & panel.reference.eq("best_available")]
    new = pd.read_csv(MAX/"confirmation/paired.csv")
    extra = new[new.reference.isin(["best_available_with_readouts","best_with_imagenet_npc","best_full_native_panel",
                                    "best_full_plus_npc_readouts"])].copy()
    extra = extra.sort_values("reference_accuracy").drop_duplicates(KEY,keep="last")
    return raw, pd.concat([panel,extra])


def report():
    parts = []
    for file in sorted(ROOT.glob("*/accuracy.csv")):
        bank = file.parent.name
        raw, panel = readout_inputs(bank)
        graph = pd.read_csv(file).rename(columns={"accuracy":"reference_accuracy"})
        assert not graph.duplicated(KEY).any()
        pair = graph.merge(raw[MATCH+["local"]],on=MATCH,how="inner",validate="one_to_one").rename(columns={"local":"candidate_accuracy"})
        assert len(pair)==len(graph), (bank,len(pair),len(graph))
        pair = pair.assign(candidate="maxherding_local",reference="frozen_diffusion",winning_reference="frozen_diffusion")
        pair["delta_pp"] = (pair.candidate_accuracy-pair.reference_accuracy).round(6)
        parts.append(pair)
        overlap = pair.merge(panel[KEY+["candidate_accuracy","reference_accuracy","winning_reference"]],on=KEY,suffixes=("","_panel"),validate="one_to_one")
        np.testing.assert_allclose(overlap.candidate_accuracy,overlap.candidate_accuracy_panel,atol=1e-6,rtol=0)
        use_panel = overlap.reference_accuracy_panel.gt(overlap.reference_accuracy)
        overlap.loc[use_panel,"reference_accuracy"] = overlap.loc[use_panel,"reference_accuracy_panel"]
        overlap.loc[use_panel,"winning_reference"] = overlap.loc[use_panel,"winning_reference_panel"]
        overlap["delta_pp"] = (overlap.candidate_accuracy-overlap.reference_accuracy).round(6)
        parts.append(overlap.assign(reference="best_including_diffusion")[pair.columns])
        internal = overlap.merge(raw[MATCH+["global"]],on=MATCH,validate="one_to_one")
        is_global = internal["global"].gt(internal.reference_accuracy)
        internal.loc[is_global,"reference_accuracy"] = internal.loc[is_global,"global"]
        internal.loc[is_global,"winning_reference"] = "global"
        internal["delta_pp"] = (internal.candidate_accuracy-internal.reference_accuracy).round(6)
        parts.append(internal.assign(reference="best_with_global_and_diffusion")[pair.columns])
    p = pd.concat(parts)
    p.to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    summary = p.groupby(["bank","draw","condition","reference"]).delta_pp.agg(budgets="size",wins=lambda x:x.gt(0).sum(),
                       ties=lambda x:x.eq(0).sum(),mean_pp="mean").reset_index()
    summary.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    report()
