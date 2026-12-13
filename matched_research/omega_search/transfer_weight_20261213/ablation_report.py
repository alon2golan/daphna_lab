"""Verify all unshared curves together before exposing them in paired summaries."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
GRID=tuple(range(100,1401,100))


def complete():
    parts=[]
    paths=(HERE/"ablate.txt").read_text().splitlines()
    assert len(paths)==len(set(paths))==18
    for item in paths:
        b,c,s,m=item.split()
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
        v=pd.read_csv(HERE/"geometry"/s/b/c/"current.csv")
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
    if len(parts)==18:
        return pd.concat(parts,ignore_index=True)


if __name__=="__main__":
    d=complete()
    print("All additional curves verified" if d is not None else "Ablation still incomplete")
