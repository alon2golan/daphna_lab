"""Independently verify complete paired data, stock memberships and native gates."""
from pathlib import Path
import pandas as pd
from report import ROOT, KEY, MATCHED, OFFICIAL, summarize

def verify(bank):
    out=ROOT/bank
    ncond=18 if bank=="local_simclr" else 9
    for stage,n in (("nearest",14),("native",4)):
        scores=pd.read_csv(out/(stage+".csv"))
        assert not scores.duplicated(KEY+["method"]).any()
        assert len(scores)==n*ncond*4
        assert set(scores.method)=={"posterior_local",*MATCHED}
        assert scores.groupby(KEY).method.nunique().eq(4).all()
        first=scores[scores.budget.eq(100)].groupby(KEY)
        assert first.membership_sha256.nunique().eq(1).all()
        assert first.accuracy.nunique().eq(1).all()
    summarize(bank)
    paired=pd.read_csv(out/"paired.csv")
    expected=ncond*18
    assert len(paired)==expected*(len(MATCHED)+len(OFFICIAL)+2)
    for control,data in paired.groupby("reference"):
        assert len(data)==expected
        assert ((data.posterior_local-data.reference_accuracy-data.gain).abs()<1e-5).all()
    summary=pd.read_csv(out/"summary.csv")
    best=summary[(summary.reference=="best_including_matched")&(summary.metric=="mlp")]
    assert len(best)==ncond and best.checkpoints.eq(4).all()
    print(bank, "passed conditions",best[best.native_pass][["condition","draw","wins","mean_gain"]].to_dict("records"),flush=True)

if __name__=="__main__":
    for bank in ("local_simclr","portable_stl"):verify(bank)
