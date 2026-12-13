"""Compact, measured-only data for the cross-parent comparison."""
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"matched_research/omega_search/transfer_weight_20261213"
CORE=["maxherding","uherding","probcover"]


def export():
    frame=pd.read_csv(DATA/"paired.csv")
    methods=["cross","regret","rawjoint","joint","sharedgini","either","direct","own"]
    x=frame[frame.family.isin(methods) & frame.metric.eq("mlp")].copy()
    x["study"]="Original"
    x["best_four"]=x[CORE+["released_uherding"]].max(axis=1,skipna=False)
    parts=[x]
    if (DATA/"encoder_pairs.csv").exists():
        extra=pd.read_csv(DATA/"encoder_pairs.csv").dropna(subset=["mlp"])
        parts.append(extra.assign(accuracy=extra.mlp,family="cross",study="Original"))
    if (DATA/"fresh_pairs.csv").exists():
        current=pd.read_csv(DATA/"fresh_pairs.csv")
        current["family"]=current.method.str.split("_").str[0]
        current["study"]="Refit "+current.eval_seed.astype(str)
        parts.append(current)
    if (DATA/"radius_pairs.csv").exists():
        radius=pd.read_csv(DATA/"radius_pairs.csv")
        radius=radius[~radius.origin.eq("Original")].copy()
        parts.append(radius.assign(family="cross",parent="probcover",study=radius.origin))
    d=pd.concat(parts,ignore_index=True)
    d.loc[d.study.isin(["Original","Refit 0","Refit 1","Refit 2"]) & d.parent.eq("probcover"),"radius"]=.65
    fields=["family","parent","bank","condition","budget","study","radius","accuracy","parent_accuracy","best_three","best_four","best_eight"]
    assert not d.duplicated(fields[:6]).any()
    assert d.accuracy.between(0,100).all() and d.parent_accuracy.between(0,100).all()
    assert d[d.budget==100].eval("accuracy == parent_accuracy").all()
    assert d.seed.eq(0).all()
    d[fields].sort_values(fields[:6]).to_csv(HERE/"dec13_transfer.csv",index=False,float_format="%.6f")


if __name__=="__main__":export()
