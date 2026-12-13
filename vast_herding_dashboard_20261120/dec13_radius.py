"""Plain ProbCover radius selection and matched weight comparisons."""
from decimal import Decimal,ROUND_HALF_UP
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vast_herding_dashboard_20261120.dec12_comparison import CASES,condition_name
from vast_herding_dashboard_20261120.dec13_transfer import BANK,FAMILIES,METHODS

HERE=Path(__file__).resolve().parent
SCHEME={"MLP":"Best clean MLP","1NN":"Best clean 1NN","paper":"Training purity ≥ 95%"}
KIND={"matched":"Same radius · only weight changes","other":"Other selectors","different":"Different radius"}
LABEL={**METHODS,"typiclust":"TypiClust","chance_margin":"Full-pool U-Herding · adjusted margin",
       "margin_pc":"Classifier margin","chance_pc":"Adjusted margin","shared_pc":"Shared coverage",
       "delegate_pc":"Delegated coverage","released_chance":"Released U-Herding · adjusted margin"}
COLORS=["#027B61","#D9640A","#4455D5","#AC3184","#009CC3","#9B6316","#8960BF","#D3404E"]


def name(method):
    if method in LABEL:return LABEL[method]
    family,kernel=method.rsplit("_",1)
    return {"pc":"","max":"MaxHerding · ","release":"Released U-Herding · "}[kernel]+FAMILIES[family][0]


def display(x):
    return float(Decimal(f"{x:.9f}").quantize(Decimal(".01"),rounding=ROUND_HALF_UP))


def sensitivity(d):
    rows=[]
    for method in ["cross_pc","regret_pc","joint_pc","direct_pc","sharedgini_pc"]:
        col="gain_"+method
        if col not in d or d[col].isna().all():continue
        row={"Weight":name(method)}
        for _,r in d[d[col].notna()].iterrows():
            row[f"{r.radius:.2f}"]=f"{int(r['wins_'+method])}/14 ({display(r[col]):+.2f})"
        rows.append(row)
    if not rows:return pd.DataFrame()
    result=pd.DataFrame(rows).set_index("Weight")
    return result[sorted(result.columns)].fillna("—")


def table(group):
    out=[]
    for method,g in group.groupby("label"):
        delta=g.pp
        out.append({"Candidate":method,"Wins":f"{delta.gt(0).sum()}/{len(g)}","Ties":int(delta.eq(0).sum()),
                    "Losses":int(delta.lt(0).sum()),"Mean gain (pp)":display(delta.mean()),
                    "Candidate (%)":display(g.accuracy.mean()),"Plain (%)":display(g.control.mean()),
                    "Full":len(g)==14})
    return pd.DataFrame(out).sort_values(["Full","Mean gain (pp)"],ascending=False).drop(columns="Full")


def new_seeds(bank,r):
    path=HERE/"dec13_radius_repeats.csv"
    if not path.is_file():return
    z=pd.read_csv(path)
    z=z[z.bank.eq(bank)&z.control_radius.eq(r)]
    if z.empty:return
    rows=[]
    for method,g in z.groupby("method"):
        label="Plain 0.90 vs 0.85" if method=="pc_r090" else name(method)
        row={"Candidate":label}
        for seed,v in g.groupby("seed"):
            row[f"Seed {seed}"]=f"{v.pp.gt(0).sum()}/{len(v)} ({display(v.pp.mean()):+.2f})"
        common=g.groupby("budget").pp.agg(["mean","count"])
        gains=common.loc[common["count"].eq(2),"mean"].round(6)
        if len(gains):row["New seeds together"]=f"{gains.gt(0).sum()}/{len(gains)} ({display(gains.mean()):+.2f})"
        if method!="pc_r090":
            for field,title in [("vs_both","vs better radius"),("vs_best_full","vs best of 3"),("best_four_pp","vs best of 4")]:
                if field not in g:continue
                valid=g.groupby("budget")[field].agg(["mean","count"])
                pp=valid.loc[valid["count"].eq(2),"mean"].round(6)
                if len(pp)==14:row[title]=f"{pp.gt(0).sum()}/14 ({display(pp.mean()):+.2f})"
        rows.append(row)
    with st.expander("Did the gain repeat with new seeds?"):
        st.caption("Strict wins / paired budgets (mean gain in pp). These runs retrain the acquisition and evaluation classifiers. Seed 0 was used in the search and is excluded here. Each joint result counts a budget once after averaging the two gains.")
        st.dataframe(pd.DataFrame(rows).fillna("—"),hide_index=True,width="stretch",height="content")
        if any("vs best of 3" in row for row in rows):
            st.caption("Best of 3 uses the strongest of this plain graph, MaxHerding and full-pool U-Herding at each seed and budget. Best of 4 adds released U-Herding. Both seeds must have all 14 budgets.")
        if bank=="imagenet50":
            st.caption("All weights use 0.85. The separate plain 0.90 row checks the sensitivity of the baseline itself. Better radius uses whichever plain graph, 0.85 or 0.90, scored higher at each seed and budget.")


def panel():
    grid=pd.read_csv(HERE/"dec13_radius_grid.csv")
    pairs=pd.read_csv(HERE/"dec13_radius_pairs.csv")
    st.subheader("Can a new weight beat tuned ProbCover?")
    a,b,c=st.columns(3)
    scheme=a.selectbox("How to choose the radius",list(SCHEME),format_func=SCHEME.get,key="radius_scheme")
    bank=b.selectbox("Dataset and features",[k for k in BANK if k in set(grid.bank)],format_func=BANK.get,key="radius_bank")
    metric=c.radio("Evaluate with",["mlp","one_nn"],format_func=lambda m:"MLP" if m=="mlp" else "1NN",
                   horizontal=True,key="radius_metric")
    d=grid[grid.bank.eq(bank)]
    choose={"paper":d.paper,"MLP":d.mlp_rank.eq(1),"1NN":d.nn_rank.eq(1)}[scheme]
    r=d.loc[choose,"radius"].item()
    if scheme=="paper":
        st.caption(f"Radius {r:.2f} is the largest radius in the training calibration with at least 95% pure balls. "
                   "[ProbCover, section 3.3](https://arxiv.org/pdf/2205.11320)")
    else:
        done=int(d.complete.sum()) if scheme=="MLP" else len(d)
        title="Provisional leader" if done<len(d) else "Best tested radius"
        st.warning(f"**{title} {r:.2f}** · {done}/{len(d)} full plain curves. Exploratory test-set tuning. "
                   f"Rank by plain ProbCover’s mean clean {scheme} at 100–1,400 labels. Keep the same radius at every budget and noise level.")
    with st.expander("Inspect the plain radius search"):
        st.caption("The grid goes from 0.45 to 1.00 in steps of 0.05. Radii that cover everything before 1,400 labels are excluded. Means require 14 measured budgets.")
        g=d[["radius","mlp_mean","nn_mean","measured","paper"]].copy()
        g.columns=["Radius","Clean MLP (%)","Clean 1NN (%)","MLP budgets","Purity choice"]
        st.dataframe(g.round(3),width="stretch",hide_index=True,height="content")
        effects=sensitivity(d)
        if not effects.empty:
            st.markdown("**Which weights still help when the radius changes?**")
            st.caption("Each column compares against plain ProbCover at that same radius on clean labels. "
                       "Cells show wins / 14 budgets (mean MLP gain in pp) for seed 0. A dash means the full comparison is unavailable.")
            st.table(effects)
    x=pairs[pairs.scheme.eq(scheme)&pairs.metric.eq(metric)&pairs.bank.eq(bank)].copy()
    if x.empty:
        st.info("No complete reference curve is available for this setting yet.")
        return
    a,b=st.columns(2)
    case=a.selectbox("Label condition",[k for k in CASES if k in set(x.condition)],format_func=condition_name,key="radius_case")
    x=x[x.condition.eq(case)]
    kind=b.selectbox("Comparison",[k for k in KIND if k in set(x.kind)],format_func=KIND.get,key="radius_kind")
    x=x[x.kind.eq(kind)].copy()
    if kind=="matched":
        st.caption("Both arms share the same graph and first 100 labeled images. Each candidate changes only the target weights used for later selections.")
    else:
        st.caption("This is a comparison to the optimized benchmark. A gain here can come from changes beyond the target weight.")
        if "matched" not in set(pairs.loc[pairs.scheme.eq(scheme)&pairs.metric.eq(metric)&pairs.bank.eq(bank)&pairs.condition.eq(case),"kind"]):
            st.info("No same-radius weights are measured for this condition yet.")
    if scheme=="paper" and bank=="simclr" and case=="asym20" and metric=="mlp" and kind=="matched":
        st.caption("Two duplicate fits differed by one test image. Both arms use the plain 100-label fit for the identical initial set.")
    x["label"]=x.method.map(name)
    if kind=="different":
        x["label"]+=" · "+x.radius.map(lambda v:f"{v:.2f}")
    result=table(x)
    st.dataframe(result,width="stretch",hide_index=True,height="content",
                 column_config={"Mean gain (pp)":st.column_config.NumberColumn(format="%+.2f")})
    st.caption("Strict wins / measured budgets. Each mean uses only the paired budgets in that row. Full 14-budget curves appear first. All results use seed 0.")
    if case=="clean" and metric=="mlp" and kind=="matched":
        new_seeds(bank,r)
    choices=result.Candidate.tolist()
    selected=st.multiselect("Show on the plot",choices,default=choices[:4],key="radius_curves")
    if not selected:return
    fig=go.Figure()
    for i,k in enumerate(selected):
        t=x[x.label.eq(k)].sort_values("budget")
        if t.empty:continue
        fig.add_scatter(x=t.budget,y=t.pp,mode="lines+markers",name=k,
                        line=dict(color=COLORS[i%len(COLORS)],width=3),customdata=t[["accuracy","control"]].values,
                        hovertemplate="%{y:+.2f} pp · %{customdata[0]:.2f}% vs %{customdata[1]:.2f}%<extra>"+k+"</extra>")
    fig.add_hline(y=0,line_color="#868C97")
    fig.update_layout(height=400,margin=dict(l=8,r=8,t=12,b=12),hovermode="x unified",legend=dict(orientation="h",y=-.25),
                      xaxis=dict(title="Labeled images",range=[65,1435],tick0=200,dtick=200),
                      yaxis=dict(title=f"Gain over ProbCover at {r:.2f} (pp)",rangemode="tozero"))
    st.plotly_chart(fig,width="stretch",key="radius_figure")
