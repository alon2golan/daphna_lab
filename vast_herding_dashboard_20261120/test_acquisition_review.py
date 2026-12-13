"""Recalculate displayed differences from individual curves and test the tab."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120.acquisition_review import (
    DATA,SEEDS,VIEWS,REFS,summary_table,slice_scores,label,stat,BANKS,diagnostics,sharing_comparison)


def test_review():
    raw=pd.read_csv(DATA)
    assert all(label(m) for m in raw.method.unique())
    assert len(set(raw.method.map(label)))==raw.method.nunique()
    fresh=raw[raw.seed.gt(0)]
    assert fresh.one_nn.between(0,100).all() and fresh.changed.between(0,fresh.budget).all()
    assert raw[raw.seed.eq(0)].changed.isna().all()
    if "regret_max" in fresh.loc[fresh.seed.eq(3),"method"].unique():
        assert len(fresh)==1750
        for cond,n in (("clean",3),("cifar100n",2)):
            pooled=slice_scores(raw,"pooled",cond)
            detail=sharing_comparison(pooled)
            assert len(detail)==n and detail.Selector.eq("MaxHerding").all()
            check=fresh[fresh.condition.eq(cond)&fresh.method.eq("regret_max")]
            expected=check.groupby(["bank","budget"]).mlp.mean().sort_index()
            pooled=pooled[pooled.method.eq("regret_max")].set_index(["bank","budget"]).sort_index()
            assert pooled.index.equals(expected.index)
            np.testing.assert_allclose(pooled.mlp,expected,rtol=0,atol=1.e-6)
    repeat=diagnostics(slice_scores(raw,"fresh","clean"))
    assert len(repeat)==6 and repeat["Different images at 1,400"].between(1,1300).all()
    if "regret_max" in fresh.method.unique():
        for cond,n in (("clean",6),("cifar100n",4)):
            full=slice_scores(raw,"fresh",cond)
            comparison=sharing_comparison(full)
            assert len(comparison)==n
            for b,title in BANKS.items():
                s=full[full.bank.eq(b)]
                if s.empty:continue
                scores=s.pivot(index="budget",columns="method",values="mlp")
                for tag,name in (("pc","ProbCover"),("max","MaxHerding")):
                    row=comparison[comparison["Dataset and features"].eq(title)&comparison.Selector.eq(name)]
                    assert row["Shared vs regret"].item()==stat(scores["cross_"+tag]-scores["regret_"+tag])
    key=["bank","condition","budget","seed","annotation_sha256"]
    base=raw[raw.method.isin(list(REFS)[:4])].pivot(index=key,columns="method",values="mlp")
    assert base.notna().all().all()
    best=base.max(axis=1)
    matched=raw.set_index(key)
    calculated=matched.mlp.to_numpy()-best.loc[matched.index].to_numpy()
    np.testing.assert_allclose(matched.best_four_pp,calculated,rtol=0,atol=1.e-6)
    for m,g in matched[~matched.method.isin(REFS)].groupby("parent"):
        np.testing.assert_allclose(g.parent_pp,g.mlp.to_numpy()-base[m].loc[g.index].to_numpy(),atol=1.e-6)
    modes=list(SEEDS) if raw.seed.eq(3).any() else list(SEEDS)[:4]
    for mode in modes:
        for case in raw[raw.seed.eq(0 if mode=="pilot" else 1)].condition.unique():
            d=slice_scores(raw,mode,case)
            if mode=="fresh":
                k=["bank","method","budget"]
                a=raw[raw.seed.eq(1)&raw.condition.eq(case)].set_index(k)
                b=raw[raw.seed.eq(2)&raw.condition.eq(case)].set_index(k)
                common=a.index.intersection(b.index)
                assert len(common)==len(d)
                for col in ("mlp","parent_pp","best_four_pp"):
                    z=(a.loc[common,col]+b.loc[common,col])/2
                    np.testing.assert_allclose(d.set_index(k).loc[common,col],z,atol=1.e-6)
            t=summary_table(d)
            for (bank,method),g in d[~d.method.isin(REFS)].groupby(["bank","method"]):
                if t.empty:assert len(g)<14;continue
                row=t[(t.Setup==BANKS[bank])&(t.Method==label(method))]
                assert len(row)==int(len(g)==14)
                if len(row):
                    assert row["vs parent"].item()==stat(g.parent_pp)
                    assert row["vs best of 4"].item()==stat(g.best_four_pp)
    app=AppTest.from_file(str(HERE/"acquisition_review_tab.py"),default_timeout=20).run()
    assert not app.exception and app.selectbox(key="review_mode").value==("pooled" if "pooled" in modes else "fresh")
    assert app.selectbox(key="review_labels").value=="clean" and len(app.dataframe[0].value)==3
    for mode in modes:
        app.selectbox(key="review_mode").set_value(mode).run()
        for view in VIEWS[:2]:
            app.segmented_control(key="review_view").set_value(view).run()
            for bank in BANKS:
                app.selectbox(key="review_bank").set_value(bank).run()
                app.radio(key="review_show").set_value("Figures").run()
                assert not app.exception and len(app.get("plotly_chart"))==2
                app.radio(key="review_show").set_value("Scoreboard").run()
                values=app.dataframe[0].value
                assert len(values)==14 and not app.exception
                if view==VIEWS[1]:
                    assert values["MaxHerding"].eq(0).all()
                    assert app.dataframe[1].value["MaxHerding"].eq(0).all()
        app.segmented_control(key="review_view").set_value("Summary").run()
        if mode=="three":
            assert len(app.dataframe[1].value)==6 and "95% interval (pp)" in app.dataframe[1].value
    app.selectbox(key="review_mode").set_value("pilot").run()
    app.toggle(key="review_partial").set_value(True).run()
    for c in ["sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n","clean"]:
        app.selectbox(key="review_labels").set_value(c).run()
        assert not app.exception and len(app.dataframe[0].value)==(2 if c=="cifar100n" else 3)
    app.segmented_control(key="review_view").set_value("Accuracy").run()
    app.multiselect(key="review_methods").set_value(["probcover","cross_pc"]).run()
    app.selectbox(key="review_labels").set_value("sym30").run()
    assert app.multiselect(key="review_methods").value==["probcover","cross_pc"]
    app.segmented_control(key="review_view").set_value("Pseudocode").run()
    assert not app.exception and "Shared Prototype Regret" in app.markdown[0].value
    print("Verified all pairs, seeds, means, references, selectors, curves, noise settings and pseudocode")


if __name__=="__main__":test_review()
