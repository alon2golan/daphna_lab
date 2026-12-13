"""Verify all unshared curves together before exposing them in paired summaries."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
GRID=tuple(range(100,1401,100))


def complete(extra=False):
    parts=[]
    paths=(HERE/("followmax.txt" if extra else "ablate.txt")).read_text().splitlines()
    assert len(paths)==len(set(paths))==(5 if extra else 18)
    for item in paths:
        b,c,s,m=item.split()
        assert (s=="3")==extra
        if extra:assert m=="regret_max"
        ref={"regret_pc":"probcover","regret_max":"maxherding"}[m]
        path=HERE/"ablate"/s/b/c/m/"current.csv"
        if not path.exists():continue
        d=pd.read_csv(path)
        assert d.bank.eq(b).all() and d.condition.eq(c).all() and d.seed.eq(int(s)).all()
        assert d.method.eq(m).all() and d.parent.eq(ref).all() and d.device.nunique()==1
        assert tuple(d.budget)==GRID[:len(d)] and d.mlp.between(0,100).all()
        assert d.first_weight.notna().eq(d.budget.eq(200)).all()
        assert d.first_factor.nunique()==1
        if len(d)<14:continue
        np.testing.assert_allclose(d.first_weight.dropna().item(),d.first_factor.iloc[0],atol=1.e-7,rtol=0)
        folder=HERE/"validation" if extra else HERE/"geometry"/s
        v=pd.read_csv(folder/b/c/"current.csv")
        control=v[v.method.eq(ref)]
        assert tuple(control.budget)==GRID and control.seed.eq(int(s)).all()
        assert d.annotation_sha256.eq(control.annotation_sha256.unique().item()).all()
        assert d.test_count.eq(control.test_count.unique().item()).all()
        assert d.membership_key.eq(control.membership_key.to_numpy()).eq(d.budget.eq(100)).all()
        assert d.prediction_sha256.iloc[0]==control.prediction_sha256.iloc[0]
        assert d.prediction_sha256.str.fullmatch("[0-9a-f]{64}").all()
        d["radius"]=.65 if m=="regret_pc" else np.nan
        d["accuracy"]=d.mlp.round(6)
        d["parent_accuracy"]=control.mlp.round(6).to_numpy()
        assert d.accuracy.iloc[0]==d.parent_accuracy.iloc[0]
        parts.append(d)
    if len(parts)==len(paths):
        return pd.concat(parts,ignore_index=True)


def export_followup():
    d=complete(extra=True)
    if d is None:return
    assert len(d)==70
    controls=pd.read_csv(HERE/"validation_observed.csv")
    keys=["bank","condition","budget","seed","annotation_sha256"]
    both=d.merge(controls[controls.method.eq("maxherding")],on=keys,validate="one_to_one",suffixes=("","_raw"))
    assert len(both)==len(d) and both.parent_accuracy.eq(both.mlp_raw).all()
    assert both.loc[both.budget.eq(100),"membership_key"].eq(both.loc[both.budget.eq(100),"membership_key_raw"]).all()
    d.to_csv(HERE/"followmax_observed.csv",index=False,float_format="%.9f")


if __name__=="__main__":
    d=complete()
    print("All additional curves verified" if d is not None else "Ablation still incomplete")
