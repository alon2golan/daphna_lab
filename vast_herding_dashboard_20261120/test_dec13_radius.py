"""Match each radius scoreboard to the original paired measurements."""
from pathlib import Path
import sys
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120.dec13_radius import display,name,sensitivity,SCHEME


def check():
    files=HERE.parent/"matched_research/omega_search/transfer_weight_20261213"
    p=pd.read_csv(files/"radius_comparisons.csv")
    grid=pd.read_csv(HERE/"dec13_radius_grid.csv")
    d=pd.read_csv(HERE/"dec13_radius_pairs.csv")
    pd.testing.assert_frame_equal(d,p[d.columns])
    assert d.method.map(name).notna().all()
    assert (p.accuracy-p.control).round(6).eq(p.pp).all()
    first=p[p.budget.eq(100)&p.kind.eq("matched")]
    assert first.membership_key.eq(first.control_key).all() and first.pp.eq(0).all()
    assert (p.radius.eq(p.control_radius)==p.kind.eq("matched")).all()
    assert p.groupby(["scheme","bank"]).control_radius.nunique().eq(1).all()
    assert grid.complete.eq(grid.measured.eq(14)).all() and grid.mlp_mean.notna().eq(grid.complete).all()
    raw=pd.read_csv(files/"radius_scores.csv")
    raw=raw[raw.condition.eq("clean")&raw.radius.notna()&raw.mlp.notna()]
    key=["bank","radius","budget","seed","annotation_sha256"]
    base=raw[raw.method.eq("plain")][key+["mlp","membership_key"]]
    matched=raw[raw.method.ne("plain")].merge(base,on=key,suffixes=("","_plain"),validate="many_to_one")
    for bank,radii in grid.groupby("bank"):
        check=sensitivity(radii)
        for label,row in check.iterrows():
            for r,cell in row.items():
                v=matched[matched.bank.eq(bank)&matched.radius.eq(float(r))&matched.method.map(name).eq(label)]
                if len(v)<14:
                    assert cell=="—"
                    continue
                assert len(v)==14 and v.budget.nunique()==14
                assert v.membership_key.eq(v.membership_key_plain).eq(v.budget.eq(100)).all()
                diff=(v.mlp-v.mlp_plain).round(6)
                assert cell==f"{diff.gt(0).sum()}/14 ({display(diff.mean()):+.2f})"
    app=AppTest.from_file(str(HERE/"dec13_tab.py"),default_timeout=20).run()
    app.segmented_control(key="four_view").set_value("ProbCover radius").run()
    assert not app.exception and app.selectbox(key="radius_case").value=="clean"
    repeat=pd.read_csv(HERE/"dec13_radius_repeats.csv")
    assert set(repeat.seed.unique())<={1,2}
    assert (repeat.accuracy-repeat.control).round(6).eq(repeat.pp).all()
    stronger=repeat[["maxherding","uherding","control"]].max(axis=1,skipna=False)
    assert (repeat.accuracy-stronger).round(6).equals(repeat.vs_best_full)
    both=repeat[["control","plain_090"]].max(axis=1,skipna=False)
    assert (repeat.accuracy-both).round(6).equals(repeat.vs_both)
    assert repeat.vs_both.notna().eq(repeat.bank.eq("imagenet50")).all()
    for scheme in SCHEME:
        app.selectbox(key="radius_scheme").set_value(scheme).run()
        for bank,g in grid.groupby("bank"):
            app.selectbox(key="radius_bank").set_value(bank).run()
            for metric in ("mlp","one_nn"):
                app.radio(key="radius_metric").set_value(metric).run()
                assert not app.exception
                x=p[p.scheme.eq(scheme)&p.bank.eq(bank)&p.metric.eq(metric)&p.condition.eq("clean")]
                if scheme=="paper":r=g.loc[g.paper,"radius"].item()
                else:r=g.loc[g[{"MLP":"mlp_mean","1NN":"nn_mean"}[scheme]].idxmax(),"radius"]
                assert x.control_radius.eq(r).all()
                for kind in x.kind.unique():
                    app.selectbox(key="radius_kind").set_value(kind).run()
                    assert not app.exception
                    tab=app.dataframe[1].value.set_index("Candidate")
                    for (m,rad),part in x[x.kind.eq(kind)].groupby(["method","radius"],dropna=False):
                        label=name(m)+(f" · {rad:.2f}" if kind=="different" else "")
                        row=tab.loc[label]
                        assert row.Wins==f"{part.pp.gt(0).sum()}/{len(part)}"
                        assert row.Ties==part.pp.eq(0).sum() and row.Losses==part.pp.lt(0).sum()
                        assert row["Mean gain (pp)"]==display(part.pp.mean())
                        assert row["Plain (%)"]==display(part.control.mean())
                    rep=repeat[repeat.bank.eq(bank)&repeat.control_radius.eq(r)]
                    if metric=="mlp" and kind=="matched" and not rep.empty:
                        block=app.dataframe[2].value.set_index("Candidate")
                        for (m,seed),data in rep.groupby(["method","seed"]):
                            title="Plain 0.90 vs 0.85" if m=="pc_r090" else name(m)
                            assert block.loc[title,f"Seed {seed}"]==f"{data.pp.gt(0).sum()}/{len(data)} ({display(data.pp.mean()):+.2f})"
                        for m,data in rep[rep.method.ne("pc_r090")].groupby("method"):
                            for field,col in [("vs_both","vs better radius"),("vs_best_full","vs best of 3"),("best_four_pp","vs best of 4")]:
                                if data[field].count()==28:
                                    means=data.groupby("budget")[field].mean().round(6)
                                    assert block.loc[name(m),col]==f"{means.gt(0).sum()}/14 ({display(means.mean()):+.2f})"
    app.selectbox(key="radius_scheme").set_value("1NN").run()
    app.selectbox(key="radius_bank").set_value("byol").run()
    for case in ("sym20","asym50","cifar100n","clean"):
        app.selectbox(key="radius_case").set_value(case).run()
        assert not app.exception
    app.segmented_control(key="four_view").set_value("Transfer").run()
    assert not app.exception
    print("Matched radius controls, all three banks, MLP, 1NN, scores and navigation verified")


if __name__=="__main__":check()
