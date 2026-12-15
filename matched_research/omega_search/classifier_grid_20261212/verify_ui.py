"""Verify the fixed-radius classifier view against archived labeled sets and plotted scores."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from vast_herding_dashboard_20261120 import classifier_comparison as app


def check():
    complete = app.measurements()
    d = complete[complete.budget<=2000]
    assert set(d.bank)=={"byol","simclr","imagenet50"}
    assert len(d)==2315
    assert "five_nn" not in d and set(app.HEADS)=={"local","global","one_nn","mlp","itai"}
    assert d.npc_linear.notna().equals(d.method.eq("npc"))
    assert not d.duplicated(["bank","method","budget","condition"]).any()
    assert d[["one_nn","local","global"]].notna().all().all()
    missing = d[d.mlp.isna()]
    assert missing.budget.gt(1400).all() and missing.bank.eq('imagenet50').all() and missing.method.eq('probcover').all()
    grid = pd.read_csv(app.SOURCE.with_name("dec13_radius_grid.csv"))
    winners = grid[grid.mlp_rank.eq(1)].set_index("bank").radius.to_dict()
    assert winners==app.RADIUS=={"byol":.65,"simclr":.65,"imagenet50":.85}
    raw=pd.read_csv(app.SOURCE)
    fingerprints=["bank","budget","condition","annotation_sha256","membership_key"]
    for bank,radius in winners.items():
        pc=d[d.bank.eq(bank)&d.method.eq("probcover")]
        assert len(pc)==(180 if bank=="imagenet50" else 200)
        assert pc.radius.eq(radius).all()
        arm="pc_tuned" if bank=="imagenet50" else "probcover"
        archived=raw[raw.bank.eq(bank)&raw.method.eq(arm)]
        paired=pc.merge(archived,on=fingerprints,validate="one_to_one")
        assert len(paired)==len(archived)
        for k in ("local","global","one_nn","mlp"):
            np.testing.assert_array_equal(paired[k+"_x"],paired[k+"_y"])
    for (bank,condition,method),block in d.groupby(["bank","condition","method"]):
        expected=1500 if (bank,condition,method)==("imagenet50","asym50","npc") else 2000
        assert block.budget.tolist()==list(range(100,expected+1,100))
        for ref in (None,"mlp","global","itai"):
            f=app.plot(block, list(app.HEADS), ref)
            assert list(f.layout.xaxis.tickvals)==[100, *range(1000,10001,1000)]
            assert f.layout.xaxis.range[0]<=100 and f.layout.xaxis.range[1]>=10000
            valid=[(h,label) for h,label in app.HEADS.items()
                   if not block.dropna(subset=[h]+([ref] if ref else [])).empty]
            for (head,name),trace in zip(valid,f.data,strict=True):
                assert trace.name==name and not trace.connectgaps and trace.line.dash=="solid"
                measured=block.dropna(subset=[head]+([ref] if ref else [])) if 'itai' in (head,ref) else block
                np.testing.assert_array_equal(trace.x,measured.budget)
                y=measured[head] if ref is None else (measured[head]-measured[ref]).round(6)
                np.testing.assert_array_equal(trace.y,y)
                assert trace.hovertemplate.startswith(name+" · ") and "labels used" not in trace.hovertemplate
                if ref is None:
                    assert trace.customdata is None
                else:
                    np.testing.assert_array_equal(trace.customdata,measured[head])
        scores=app.scorecard(block,["local"],"mlp")
        dif=(block.local-block.mlp).dropna().round(6)
        assert scores.iloc[0]["Wins"]==f"{dif.gt(0).sum()}/{len(dif)}"
        assert abs(scores.iloc[0]["Mean gain (pp)"]-dif.mean())<=.005001
    a=AppTest.from_file(str(app.SOURCE.with_name("classifier_tab.py")),default_timeout=25).run()
    def page(plots):
        assert not a.exception,a.exception
        assert a.title[0].value=="Local and Global Neighbours"
        assert "5NN" not in a.multiselect(key="heads_selected_v2").options
        assert "5NN" not in a.selectbox(key="heads_reference").options
        assert len(a.get("plotly_chart"))==plots
        assert [t.label for t in a.tabs]==["Learning curves","Scorecard"]
        assert all("radius" not in s.label.lower() for s in a.selectbox)
        assert all(s.key!="heads_end" for s in a.selectbox)
    page(1)
    assert a.selectbox(key="heads_condition").value=="clean"
    assert a.selectbox(key="heads_budget").value==10000
    random = app.random_scores(d[d.bank.eq("byol") & d.condition.eq("clean")])
    assert random.classes_seen.is_monotonic_increasing and random.classes_seen.iloc[-1] == 100
    a.segmented_control(key="heads_acquisition_v2").set_value("random").run()
    assert not a.exception and len(a.get("plotly_chart"))==1
    assert a.multiselect(key="heads_random_selected_v2").value == ["local","global","one_nn","itai"]
    assert a.selectbox(key="heads_random_reference").value == "one_nn"
    assert "MLP" not in a.selectbox(key="heads_random_reference").options
    a.segmented_control(key="heads_view").set_value("Accuracy vs. reference").run()
    assert not a.exception and len(a.dataframe[0].value)==3
    assert a.dataframe[0].value["Wins"].tolist()==app.scorecard(random,["local","global","itai"],"one_nn")["Wins"].tolist()
    assert a.dataframe[1].value["Classes seen"].tolist()==[100]
    a.selectbox(key="heads_condition").set_value("sym20").run()
    page(1)
    assert "random" not in a.segmented_control(key="heads_acquisition_v2").options
    a.selectbox(key="heads_condition").set_value("clean").run()
    a.segmented_control(key="heads_view").set_value("Accuracy").run()
    a.segmented_control(key="heads_acquisition_v2").set_value("probcover").run()
    a.multiselect(key="heads_selected_v2").set_value(["local","global"]).run()
    a.selectbox(key="heads_condition").set_value("cifar100n").run()
    a.selectbox(key="heads_bank").set_value("simclr").run()
    assert a.multiselect(key="heads_selected_v2").value==["local","global"]
    page(1)
    a.segmented_control(key="heads_view").set_value("Accuracy vs. reference").run()
    a.selectbox(key="heads_reference").set_value("global").run()
    assert len(a.dataframe[0].value)==1
    a.selectbox(key="heads_condition").set_value("clean").run()
    assert "random" not in a.segmented_control(key="heads_acquisition_v2").options
    a.selectbox(key="heads_dataset").set_value("ImageNet50").run()
    page(1)
    assert any("0.85" in c.value for c in a.caption)
    a.selectbox(key="heads_condition").set_value("asym50").run()
    a.segmented_control(key="heads_acquisition_v2").set_value("npc").run()
    page(1)
    assert any("zero images" in c.value for c in a.caption)
    assert a.selectbox(key="heads_budget").options[0]=="1500"
    a.selectbox(key="heads_budget").set_value(1500).run()
    assert len(a.dataframe[1].value)==1
    a.segmented_control(key="heads_view").set_value("Pseudocode").run()
    assert not a.exception and "13" in a.markdown[-1].value
    assert "5NN" not in a.markdown[0].value
    print("Verified",len(d),"rows across all datasets, conditions, selectors and both accuracy views.")


if __name__=="__main__":
    check()
