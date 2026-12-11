from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
MAX=P/"prototype_maxherding_20261211"
KEY=["bank","draw","condition","budget","seed","annotation_sha256"]
MATCH=[*KEY,"membership_key","test_count"]


def report():
    panel=pd.read_csv(P/"prototype_diffusion_control_20261211/paired.csv")
    ceiling=panel[panel.reference.eq("best_including_diffusion")].set_index(KEY)
    parts=[]
    for file in sorted(ROOT.glob("*/accuracy.csv")):
        bank=file.parent.name
        raw=pd.read_csv(file)
        if bank=="stl10":
            archive=pd.concat(pd.read_csv(f) for f in (P/"prototype_stl10_20261211/authors_readouts").glob("heads*.csv"))
            support=archive[archive.method.isin(["local","global"])].rename(columns={"noise_draw":"draw"}).pivot(index=MATCH,columns="method",values="accuracy").reset_index()
        else:
            old=pd.read_csv(MAX/bank/"accuracy.csv").assign(draw=0)
            recent=[pd.read_csv(f) for f in (MAX/"confirmation").glob(f"20*/{bank}/readouts.csv")]
            support=pd.concat([old[old["sample"].eq("official_test")],*recent],ignore_index=True)
        original=raw.merge(support[MATCH+["local","global"]],on=MATCH,validate="one_to_one",suffixes=("","_saved"))
        assert len(original)==len(raw)
        np.testing.assert_allclose(original.local,original.local_saved,atol=1e-6)
        np.testing.assert_allclose(original.global_accuracy,original["global"],atol=1e-6)
        assert raw.chosen.eq(np.where(raw.local_loo_correct.gt(raw.global_loo_correct),"local","global")).all()
        a=raw.set_index(KEY).rename(columns={"accuracy":"candidate_accuracy","global_accuracy":"global"})
        for ref in ("local","global","best_fixed_geometry","best_including_diffusion"):
            if ref=="best_including_diffusion":
                m=a.join(ceiling[["reference_accuracy","winning_reference"]],how="inner")
            else:
                m=a.copy()
                if ref=="best_fixed_geometry":
                    m["winning_reference"]=m.groupby(level=["bank","draw","condition"])[["local","global"]].transform("mean").idxmax(axis=1)
                else:m["winning_reference"]=ref
                m["reference_accuracy"]=np.where(m.winning_reference.eq("local"),m.local,m["global"])
            m["delta_pp"]=(m.candidate_accuracy-m.reference_accuracy).round(6)
            parts.append(m[["candidate_accuracy","reference_accuracy","winning_reference","delta_pp","chosen","local_loo_correct","global_loo_correct"]]
                         .reset_index().assign(candidate="loo_metric",reference=ref))
    result=pd.concat(parts)
    result.to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    s=result.groupby(["bank","draw","condition","reference"]).agg(budgets=("budget","size"),wins=("delta_pp",lambda x:x.gt(0).sum()),
                        ties=("delta_pp",lambda x:x.eq(0).sum()),mean_pp=("delta_pp","mean"),chose_local=("chosen",lambda x:x.eq("local").sum())).reset_index()
    s.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    report()
