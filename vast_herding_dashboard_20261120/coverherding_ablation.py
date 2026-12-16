"""Exploratory changes to target weights, kept separate from the nine-method study."""
from pathlib import Path

import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import covherding as cov
from vast_herding_dashboard_20261120 import covherding_followup as followup

WEIGHTS = {
    "pc_every_vote": "All-target disagreement",
    "pc_reopen_direct": "Reopen on direct disagreement",
    "pc_every_once": "Disagreement · one revisit",
    "pc_every_decay": "Disagreement · diminishing votes",
    "pc_switch_raw": "Predicted change · raw",
    "pc_switch_cover": "Predicted change · raw + coverage",
    "pc_switch_local": "Predicted change · local",
    "pc_switch_local_cover": "Predicted change · local + coverage",
    "pc_rank_central": "ProbCover · central vote",
    "pc_rank_edge": "ProbCover · edge vote",
    "mh_rank_central": "MaxHerding · central vote",
    "mh_rank_edge": "MaxHerding · edge vote",
    "pc_rank_mix": "Local rank · rank + ball",
    "pc_rank_pure": "Local rank · rank only",
    "pc_rank_rbf": "Local rank · Gaussian in ball",
    **{f"{key}_boundary_{rule}": f"{parent} · {label}"
       for key,parent in (("pc","ProbCover"),("mh","MaxHerding"))
       for rule,label in (("change","1NN changes"),("base","1NN changes + base"),
                          ("index","nearest image changes"),("distance","squared distance"),
                          ("excess","distance beyond radius"))},
    "pc_closer_every_decay": "Closer only · diminishing votes",
    "pc_closer_every_vote": "Closer only · disagreement",
    "pc_closer_every_local_vote": "Closer only · local prototypes",
    "pc_closer_every_region": "Whole region",
    "pc_closer_every_region_joint": "Region and local",
    "pc_closer_every_region_rival": "Region rival",
    "pc_closer_every_region_fallback": "Region fallback",
    "pc_closer_every_two": "Two plausible labels",
    "pc_closer_every_two_cover": "Two plausible labels + coverage",
    "pc_closer_every_two_half": "Half credit for runner-up",
    "pc_closer_every_holdout": "Closer only · omit nearest",
    "pc_closer_reopen_votes": "Closer only · coverage first",
    "pc_closer_every_plus": "Closer only · add coverage",
    "pc_closer_every_expected": "Closer only · expected agreement",
    "pc_closer_every_distinct": "Closer only · distinct peers",
    "pc_closer_every_mode": "Closer only · majority gap",
    "pc_closer_reopen_direct": "Closer only · direct",
    "pc_closer_unit": "Closer only · unit",
    "pc_every_group_quota": "Diminishing votes · class count",
    "pc_every_group_share": "Diminishing votes · class share",
    "pc_every_group_mix": "Diminishing votes · plus coverage",
    "pc_every_group_agree": "Diminishing votes · direct conflict",
    "pc_every_owner_drop": "Nearest label · reopen",
    "pc_every_owner_vote": "Nearest label · diminishing votes",
    "pc_every_owner_joint": "Nearest label · joint disagreement",
    "pc_every_owner_both": "Nearest label · joint reopening",
    "pc_fraction_residual": "Neighborhood · residual",
    "pc_fraction_unseen": "Neighborhood · uncovered peers",
    "pc_fraction_incoming": "Neighborhood · reverse peers",
    "pc_fraction_soft": "Neighborhood · soft coverage",
    "pc_fraction_both": "Neighborhood · inside ball",
    "pc_fraction_mean": "Neighborhood · mean coverage",
    "pc_fraction_out": "Neighborhood · outward votes",
    "pc_fraction_conserve": "Neighborhood · equal votes",
    "pc_fraction_balanced": "Neighborhood · balanced votes",
    "pc_fraction_walk": "Neighborhood · ball walk",
    "pc_fraction_candidate": "Stability · candidate",
    "pc_fraction_inside": "Stability · candidate inside ball",
    "pc_fraction_sides": "Stability · either side",
    "pc_fraction_joint": "Stability · both sides",
    "pc_fraction_dense": "Stability · dense targets",
    "pc_fraction_rare": "Stability · isolated targets",
    "pc_reopen_once": "Direct · one revisit",
    "pc_reopen_decay": "Direct · diminishing votes",
    "pc_reopen_quarter": "Direct · quarter vote",
    "pc_reopen_tenth": "Direct · tenth vote",
    "pc_reopen_capped": "Neighbor vote · one revisit",
    "pc_reopen_votes": "Reopen by neighbor disagreement",
    "pc_reopen_gap": "Reopen by raw gap",
    "pc_reopen_local_gap": "Reopen by local gap",
    "pc_every_local_gap": "All-target local gap",
    "mh_votes": "MaxHerding · neighbor disagreement",
    "mh_local_gap": "MaxHerding · local gap",
    "mh_reopen_direct": "MaxHerding · uncovered or disputed",
    "pc_votes": "Neighbor disagreement",
    "pc_local_gap": "Local prototype gap",
    "pc_local_rescue": "Local gap + base vote",
    "pc_rescue": "Ball disagreement + base vote",
    "pc_error": "Direct disagreement",
    "pc_mass": "Ball disagreement",
    "pc_gap": "Raw prototype gap",
    "pc_blend": "Direct disagreement + base vote",
    "pc_anchor": "Direct agreement + base vote",
    "pc_coherence": "Neighbor consensus",
    "pc_strong": "Majority disagreement",
    "pc_local_mass": "Ball of local gaps",
    "pc_discovery": "Neighbors’ own disagreements",
    "pc_balance": "Inverse class count",
    "pc_sqrt": "Inverse square root of class count",
    "pc_supply": "Inverse nearest class count",
    "pc_demand": "Predicted to labeled class ratio",
    "pc_local_balance": "Local inverse class count",
    "pc_margin": "Prototype margin",
    "pc_local_margin": "Local prototype margin",
    "pc_conflict": "Prototype score difference",
    "pc_local_conflict": "Local prototype score difference",
}
LABELS = {**cov.NAMES, **WEIGHTS}
PALETTE = ["#0672ce", "#078961", "#9827ac", "#da3838", "#7741cf", "#A97712",
           "#178996", "#A04775", "#411C8D", "#548516", "#B0580F"]
STYLES = {**cov.STYLES, **{label: (PALETTE[i % len(PALETTE)], "solid",
                                 ("circle", "triangle-up", "square", "diamond")[i%4])
                            for i, label in enumerate(WEIGHTS.values())}}
BANKS = {k:v for k,v in cov.BANKS.items() if v in ("byol","simclr","imagenet50")}
FOCUS = ["pc_every_vote","pc_every_decay","pc_closer_every_vote"]


GROUPS = {
    "Disagreement": FOCUS,
    "Coverage and disagreement": ["pc_closer_every_vote","pc_closer_reopen_votes","pc_closer_every_plus"],
    "Prototype check": ["pc_closer_every_vote","pc_closer_every_local_vote","pc_closer_every_holdout"],
    "Predicted change": ["pc_closer_every_vote", *[m for m in WEIGHTS if m.startswith("pc_switch_")]],
    "Region votes": ["pc_closer_every_vote", *[m for m in WEIGHTS if m.startswith("pc_closer_every_region")]],
    "Two plausible labels": ["pc_closer_every_vote","pc_closer_reopen_votes", *[m for m in WEIGHTS if m.startswith("pc_closer_every_two")]],
    "Local rank": [m for m in WEIGHTS if "_rank_" in m],
    "1NN changes · ProbCover": [m for m in WEIGHTS if m.startswith("pc_boundary_")],
    "1NN changes · MaxHerding": [m for m in WEIGHTS if m.startswith("mh_boundary_")],
    "Agreement": ["pc_closer_every_vote","pc_closer_every_mode","pc_closer_every_expected","pc_closer_every_distinct"],
    "Stability": [m for m in WEIGHTS if WEIGHTS[m].startswith("Stability ·")],
}


def apply_group():
    st.session_state.cova_methods3=["probcover","maxherding","uherding","npc",
                                    *GROUPS[st.session_state.cova_group]]


def results(bank, released=False):
    radius = .85 if bank=="imagenet50" else .65
    ref = cov.encoder_results(bank, radius, released)
    raw = pd.read_csv(cov.STUDY / "accuracy.csv")
    exp = cov.sync.overlay(raw[raw.bank.eq(bank)].copy(),bank)
    assert set(exp.method) <= set(WEIGHTS)
    data = pd.concat([ref,exp], ignore_index=True)
    assert data.seed.eq(0).all() and data.groupby('condition').annotation_sha256.nunique().eq(1).all()
    assert not data.duplicated(['method','condition','budget']).any()
    assert data.one_nn.between(0,100).all() and data.mlp.dropna().between(0,100).all()
    assert set(exp.budget) <= set(cov.BUDGETS) and exp.changed.between(0,exp.budget).all()
    for prefix, base in [('pc_', 'probcover'), ('mh_', 'maxherding')]:
        methods = [m for m in WEIGHTS if m.startswith(prefix)]
        first = data[(data.method.isin([*methods, base])) & data.budget.eq(100)]
        assert first.groupby('condition').membership_key.nunique().eq(1).all()
    return data


def paired_panel(bank, field):
    # Compute the comparisons from exactly the observations used for the current plots.
    data = results(bank)
    released = cov.released_scores(bank).assign(method="published")
    frame = pd.concat([data, released],ignore_index=True)
    frame = frame[frame.budget.le(1400)]
    table = frame.pivot(index=["condition","budget"], columns="method",values=field)
    refs3 = ["maxherding","probcover","uherding"]
    table["best3"] = table[refs3].max(axis=1,skipna=False)
    table["best4"] = table[refs3+["npc"]].max(axis=1,skipna=False)
    table["best5"] = table[refs3+["npc","published"]].max(axis=1,skipna=False)
    refs = {"probcover":"ProbCover","maxherding":"MaxHerding","best3":"Best of three","best4":"Three + NPC",
            "best5":"Three + NPC + published U"}
    regimes = {"clean":"Clean","sym":"Symmetric 20–50%","asym":"Asymmetric 20–50%",
               "cifar100n":"CIFAR-100N · human"}
    comparisons=[]
    candidates=table.loc[:,table.columns.isin(WEIGHTS)]
    for ref in refs:
        gains=candidates.sub(table[ref],axis=0).round(6)
        for regime, part in gains.groupby(gains.index.get_level_values(0).str.rstrip("0123456789")):
            for name in part:
                paired=part[name].dropna()
                if len(paired):
                    group=regime
                    if regime in ('sym','asym'):
                        rates=sorted(paired.index.get_level_values(0).unique())
                        if len(rates)<4:
                            group=('Symmetric ' if regime=='sym' else 'Asymmetric ')+', '.join(r[-2:]+'%' for r in rates)
                    comparisons.append((group,name,ref,f"{(paired>0).sum()}/{len(paired)} ({paired.mean():+.2f})"))
    if not comparisons:
        return pd.DataFrame()
    rows=pd.DataFrame(comparisons, columns=["regime","method","reference","result"])
    table=rows.pivot(index=["regime","method"],columns="reference",values="result").reindex(columns=refs)
    table.index = table.index.set_names(["Regime","Weight"])
    table = table.rename(columns=refs,index=regimes, level=0).rename(index=WEIGHTS,level=1)
    return table.reset_index()


def cpu_chart(bank, case, selected, ref):
    path=cov.STUDY/'cpu_pairs.csv'
    if not path.exists():
        return
    cpu=pd.read_csv(path)
    sub=cpu[cpu.bank.eq(bank) & cpu.condition.eq(case)]
    original=sub[['budget','baseline']].drop_duplicates().rename(columns={'baseline':'cpu_mlp'}).assign(method='probcover')
    rows=pd.concat([sub,original],ignore_index=True)
    active=[m for m in selected if m in rows.method.values]
    if len(active)<2 or (ref and ref not in active):
        return
    values=rows[rows.method.isin(active)].copy()
    values['method']=values.method.map(LABELS)
    st.subheader("MLP · paired CPU check",anchor=False)
    st.caption("Both arms trained for 300 epochs on CPU. Each line shows only measured budgets. "
               "GPU scores are tracked separately.")
    fig=cov.ui.comparison_chart(values,{"cpu_mlp":"MLP"},[LABELS[k] for k in active],
                                sorted(values.budget.unique().tolist()),reference=LABELS.get(ref),
                                fit_budget_axis=True,solid_lines=True,styles=STYLES)
    fig.layout.annotations=()
    fig.update_layout(height=380,margin=dict(t=18,b=95),hovermode='x unified')
    ticks=sorted(values.budget.unique().tolist())
    fig.update_xaxes(tickvals=ticks if len(ticks)<=4 else ticks[1::2],
                     range=[min(ticks)-65,max(ticks)+65],title_text='Label budget')
    for trace in fig.data:
        trace.hovertemplate=trace.legendgroup+' · '+('%{y:+.2f} pp' if ref else '%{y:.2f}%')+'<extra></extra>'
    st.plotly_chart(fig,width='stretch',key='cova_cpuplot',config={'displaylogo':False})


def cpu_panel(bank, case):
    path = cov.STUDY/'cpu_pairs.csv'
    if not path.exists():
        return
    data = pd.read_csv(path)
    rows = data[data.bank.eq(bank) & data.condition.eq(case)].copy()
    if rows.empty:
        return
    rows["method"] = rows.method.map(WEIGHTS)
    with st.expander("Paired CPU check · 300-epoch MLP"):
        st.caption("The same archived training routine ran on CPU for both selections. "
                   "These spot checks are separate from the GPU curves.")
        st.dataframe(rows[["method","budget","baseline","cpu_mlp","gain"]].rename(columns={
            "method":"Weight","budget":"Budget","baseline":"ProbCover (%)","cpu_mlp":"Variant (%)",
            "gain":"Gain (pp)"}).round(2), hide_index=True, width="stretch")


def repeat_overview(frame, method="pc_every_decay"):
    """Aggregate the same fixed weight across all four rates on each bank."""
    labels = {"best3": "Best of three", "with_published": "Including published U",
              "npc": "Netta’s NPC alone", "all": "Best including NPC"}
    selected = frame[frame.method.eq(method) & frame.reference.isin(labels)]
    rows = []
    for name, bank in BANKS.items():
        row = {"Dataset and feature bank": name}
        for key, label in labels.items():
            rates = selected[selected.bank.eq(bank) & selected.reference.eq(key)]
            if sorted(rates.condition) != ["sym20", "sym30", "sym40", "sym50"]:
                return pd.DataFrame()
            row[label] = f"{rates.wins.sum()}/56 ({rates.mean_pp.mean():+.2f})"
        rows.append(row)
    return pd.DataFrame(rows)


def repeats(bank):
    st.subheader("Two additional symmetric-noise draws · cosine 1NN", anchor=False)
    st.caption("Each row averages the two paired gains at each budget before counting wins. "
               "The strongest reference is chosen separately for each draw, rate and budget. "
               "The original exploratory draw is excluded. Human labels are fixed and counted once elsewhere.")
    data=pd.concat([pd.read_csv(cov.STUDY/f"{part}.csv") for part in ("confirmation","discount","closer","owners","reach")],
                   ignore_index=True)
    st.caption("These draws informed method development. Wins / 56 (mean pp) cover 100–1,400 labels and "
               "20–50% symmetric noise. Best of three includes ProbCover, MaxHerding and full-pool U-Herding. "
               "The next column adds the authors’ U-Herding. The last includes both U-Herding versions and NPC.")
    for method in ("pc_closer_every_vote","pc_every_decay"):
        summary=repeat_overview(data,method)
        if not summary.empty:
            st.markdown(f"**{WEIGHTS[method]}**")
            st.dataframe(summary, width="stretch", hide_index=True)
    with st.expander("Prototype check · local features or omitting the closest label"):
        for method in ("pc_closer_every_local_vote","pc_closer_every_holdout"):
            st.markdown(f"**{WEIGHTS[method]}**")
            st.dataframe(repeat_overview(data,method),width="stretch",hide_index=True)
    with st.expander("What helped · closer candidates or diminishing votes?"):
        st.caption("Closer only · disagreement against each weight below, on the same two draws. "
                   "The first comparison isolates the closer-image check. The second isolates removing the discount.")
        ab=pd.read_csv(cov.STUDY/"component.csv")
        ab["gain"]=ab.apply(lambda r:f"{r.wins}/56 ({r.mean_pp:+.2f})",axis=1)
        table=ab.pivot(index="bank",columns="reference",values="gain")
        table=table[["pc_every_vote","pc_closer_every_decay","pc_every_decay"]]
        st.dataframe(table.rename(columns=WEIGHTS,index={b:k for k,b in BANKS.items()}),width="stretch")
    st.markdown("**By noise level for the selected feature bank**")
    data=data[data.bank.eq(bank)].copy()
    data['entry'] = data.apply(lambda r: f"{r.wins}/14 ({r.mean_pp:+.2f})",axis=1)
    table=data.pivot(index=['method','condition'],columns='reference',values='entry')
    table.index=table.index.set_names(['Method','Noise'])
    table=table.rename(index=WEIGHTS,level=0).rename(index=cov.ui.condition_name,level=1)
    order={'probcover':'ProbCover','maxherding':'MaxHerding','uherding':'U-Herding · full pool',
           'best3':'Best of three','released_uherding':'U-Herding · published',
           'with_published':'Including published U','npc':'Netta’s NPC','all':'Best including NPC'}
    st.dataframe(table[list(order)].rename(columns=order).reset_index(),width='stretch',hide_index=True)


def new_draws(bank):
    path=cov.STUDY/'unseen.csv'
    if not path.is_file():
        return
    st.subheader("Diminishing disagreement · three new draws", anchor=False)
    st.caption("One fixed method, three new noise draws and no filtering. Each win uses the mean "
               "paired 1NN gain at one budget. The strongest of two is chosen per draw before averaging. "
               "These draws have no U-Herding or NPC runs.")
    data=pd.read_csv(path)
    data=data[data.bank.eq(bank)].copy()
    data["entry"]=data.apply(lambda r:f"{r.wins}/{int(r.cap/100)} ({r.mean_pp:+.2f})",axis=1)
    table=data.pivot(index="condition",columns=["cap","reference"],values="entry").reindex(cov.SYNTHETIC)
    table=table.rename(columns={"probcover":"ProbCover","maxherding":"MaxHerding","best2":"Best of two"})
    table=table.rename(columns={1400:"100–1,400",2000:"100–2,000"},index=cov.ui.condition_name)
    st.dataframe(table, width="stretch")


def diagnostic(bank,case):
    path=cov.STUDY/'peer.csv'
    if not path.is_file():
        return
    frame=pd.read_csv(path)
    d=frame[frame.bank.eq(bank) & frame.condition.eq(case)].copy()
    if d.empty:
        return
    with st.expander("Separate label filtering check · same labeled images"):
        st.caption("Each mask keeps a subset of exactly the same selected images. This is an inference "
                   "diagnostic. It contributes no scores to the acquisition graphs or win counts.")
        budget=st.selectbox("Filter check budget",[1400,800,400,200,100],key="cov_peer_budget")
        q=d[d.budget.eq(budget)].copy()
        q["rule"]=q.rule.str.replace("rank_", "Chance ≤ ", regex=False).str.replace("z_", "Similarity z > ", regex=False)
        q.loc[q.rule.eq("all"),["space","rule"]]=["—","All labels"]
        q["method"]=q.method.map({**WEIGHTS,"unit":"ProbCover"})
        st.dataframe(q.pivot(index=['space','rule'],columns='method',values=['one_nn','kept']).rename(
            columns={'one_nn':'1NN (%)','kept':'Retained'}).round(2),width='stretch')
        st.caption("Chance is the probability that randomly placed labels would put a same-class peer at "
                   "least as close. Similarity z is the closest same-class cosine in standard deviations "
                   "above the row mean, with zero on the diagonal. Local uses the residual transform. "
                   "Both predict with raw cosine 1NN on the retained set.")


def cpu_summary(bank):
    path=cov.STUDY/'cpu_pairs.csv'
    if not path.is_file():
        return
    checks=pd.read_csv(path)
    checks=checks[checks.bank.eq(bank)].copy()
    checks['Regime']=checks.condition.str.rstrip('0123456789').replace(
        {'sym':'Symmetric','asym':'Asymmetric','clean':'Clean','cifar100n':'CIFAR-100N · human'})
    checks["Weight"]=checks.method.map(WEIGHTS)
    if checks.empty:
        return
    st.subheader("Paired CPU MLP checks",anchor=False)
    st.caption("Both arms were retrained on CPU with the same 300-epoch MLP. The reference is plain "
               "ProbCover. The standard checks use 400, 800 and 1,400 labels. The full human-label "
               "comparison includes all 14 budgets. Positive gains favor the weight.")
    summary=checks.assign(Win=checks.gain.gt(0)).groupby(['Regime','Weight']).agg(
        Wins=('Win','sum'),Pairs=('gain','size'),Gain=('gain','mean')).reset_index()
    st.dataframe(summary.rename(columns={'Gain':'Mean gain (pp)'}).round(2),hide_index=True,width='stretch')


def page():
    st.title("coverherding ablation")
    shortcut=st.query_params.get("study")
    pairs=shortcut in ("closer-pairs","repeat-discount")
    support=shortcut in ("graph-prediction","replacement-chances","weight-transfer")
    view = st.segmented_control("View", ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
                                default="Accuracy vs. reference" if support or pairs else "Accuracy", key="cova_view") or "Accuracy"
    if view == "Pseudocode":
        st.markdown(Path(__file__).with_name("COVERHERDING_ABLATION.md").read_text())
        return
    study=st.segmented_control("Study",["Acquisition weights","Ball weights","Support normalization","Uncertainty weights","Calibrated margin","Angular overlap","Revisiting neighborhoods","Vote uncertainty","Shared votes + discount","Closer votes","Vote balance","Five-bank comparison","Radius checks","Matched radii","CIFAR-100N · all references","NPC · rejected centers"],
                               default="Support normalization" if support else "Closer votes" if pairs else "Acquisition weights",key="cova_study")
    if study=="Support normalization":
        from vast_herding_dashboard_20261120 import mass_panel
        mass_panel.page(view)
        return
    if study=="Uncertainty weights":
        from vast_herding_dashboard_20261120 import scarce_panel
        scarce_panel.page(view)
        return
    if study=="Ball weights":
        from vast_herding_dashboard_20261120 import cover_chance_panel
        cover_chance_panel.page(view)
        return
    if study=="Calibrated margin":
        from vast_herding_dashboard_20261120 import consensus_panel
        consensus_panel.page(view)
        return
    if study in ("Vote uncertainty","Shared votes + discount","Angular overlap"):
        st.caption("Earlier MLP comparisons use full-pool U-Herding. Calibrated margin → Scorecard "
                   "adds the published U-Herding selections for 20 rules on clean and human labels.")
    if study=="Angular overlap":
        from vast_herding_dashboard_20261120 import angular_panel
        angular_panel.page(view)
        return
    if study=="Revisiting neighborhoods":
        from vast_herding_dashboard_20261120 import revisit_panel
        revisit_panel.page(view)
        return
    if study=="Vote uncertainty":
        from vast_herding_dashboard_20261120 import evidence_panel
        evidence_panel.page(view)
        return
    if study=="Shared votes + discount":
        from vast_herding_dashboard_20261120 import direction_panel
        direction_panel.page(view)
        return
    if study=="Vote balance":
        from vast_herding_dashboard_20261120 import balance_panel
        balance_panel.page(view)
        return
    if study=="Closer votes":
        from vast_herding_dashboard_20261120 import noise_panel
        noise_panel.page(view)
        return
    if study=="Five-bank comparison":
        from vast_herding_dashboard_20261120 import transfer_panel
        transfer_panel.page(view)
        return
    if study=="Radius checks":
        from vast_herding_dashboard_20261120 import radius_panel
        radius_panel.page(view)
        return
    if study=="Matched radii":
        followup.spread(view)
        return
    if study=="CIFAR-100N · all references":
        followup.human(view)
        return
    if study=="NPC · rejected centers":
        followup.npc(view)
        return
    a,b,c = st.columns([1.4,1,1.2])
    bank = BANKS[a.selectbox("Dataset and feature bank", list(BANKS), key="cova_bank")]
    case = b.selectbox("Noise condition", ["clean", *cov.SYNTHETIC]+([] if bank=="imagenet50" else ["cifar100n"]),
                       format_func=cov.ui.condition_name, key="cova_case")
    released = c.selectbox("U-Herding protocol", ["Full pool · h = 1", "Authors’ release"], key="cova_u") == "Authors’ release"
    if cov.sync.ENABLED.is_file():
        cov.sync.live()
    data = results(bank,released)
    current = data[data.condition.eq(case)]
    st.caption("Each variant starts from its parent’s first 100 images. Select a group below to compare new votes. "
               "The scorecard includes independent checks of symmetric and asymmetric noise.")
    if case.startswith("sym"):
        st.caption("The 1NN result is strongest under symmetric noise. AUM-filtered NPC leads on both CIFAR-100 "
                   "encoders in the repeats. Against ProbCover on the CPU MLP, Closer only · disagreement "
                   "won 1 of 36 symmetric-noise pairs across the three banks (−2.58 pp).")
    if bank=="imagenet50":
        st.caption("Exploratory ImageNet50 comparison. ProbCover radius 0.85 came from a clean test sweep. "
                   "NPC retains its original 0.65.")
    else:
        st.caption("ProbCover radius 0.65. CIFAR-100N uses fixed human labels and is reported separately.")
    options = ["probcover","maxherding","uherding","npc", *WEIGHTS, *cov.VARIANTS]
    st.selectbox("Load a method group",list(GROUPS),key="cova_group",on_change=apply_group,
                 help="Loads the four references and this group. Edit the selection below. Changing noise keeps your choices.")
    if "cova_methods3" not in st.session_state:
        apply_group()
    selected = st.multiselect("Methods to show", options,
                              format_func=LABELS.get,key="cova_methods3")
    if not selected:
        st.info("Select methods to compare.")
        return
    absent = [LABELS[m] for m in selected if m not in current.method.values]
    if absent:
        st.info("No measurements for this condition · " + ", ".join(absent))
    relative = view=="Accuracy vs. reference"
    ref = st.selectbox("Reference",selected,format_func=LABELS.get,key="cova_ref") if relative else None
    plots, board = st.tabs(["Learning curves","Scorecard"])
    with plots:
        candidates = current[current.method.isin(set(selected)&set(WEIGHTS))]
        if not candidates.empty:
            done = int(candidates.mlp.count())
            st.caption(f"Selected ablations · {candidates.one_nn.count()} cosine 1NN and {done} GPU MLP scores. "
                       "Only measured values are shown.")
        use_cpu = not candidates.empty and not candidates.mlp.notna().any()
        if use_cpu:
            cpu_chart(bank,case,selected,ref)
        cov.draw_curves(current, selected, ref, LABELS, STYLES, prefix="cova",
                        require_methods=set(selected)&set(WEIGHTS), skip_mlp=use_cpu)
        cpu_panel(bank,case)
    with board:
        if ref is None:
            ref=st.selectbox("Scorecard reference",selected,format_func=LABELS.get,key="cova_sref")
        metric=st.radio("Evaluation",["Cosine 1NN","MLP"],horizontal=True,key="cova_metric")
        field=cov.METRICS[metric]
        st.subheader("Selected methods · 100–2,000 labels", anchor=False)
        st.caption("Only matched budgets count. Ties are separate. Each row uses one seed.")
        scores=cov.scorecard(data,selected,ref,field,LABELS)
        if len(scores):
            st.dataframe(scores, hide_index=True,width="stretch")
        else:
            st.info("No measured pairs yet.")
        if field=="one_nn":
            if case in ("asym40","asym50"):
                followup.recheck(bank,case)
            followup.show_mechanism(bank,case)
            followup.locked(bank,case)
            followup.reach_panel(bank)
            repeats(bank)
            new_draws(bank)
            if bank=="byol":
                followup.byol_radius()
            followup.reach(bank)
            diagnostic(bank,case)
        else:
            cpu_summary(bank)
        st.subheader("All ablations · 100–1,400 labels",anchor=False)
        st.caption("Wins / pairs (mean gain in pp). Best of three takes the highest accuracy at each budget and "
                   "noise level among MaxHerding, full-pool U-Herding and ProbCover. The next columns add NPC "
                   "and published U-Herding. Missing controls are excluded from that column. The four rates "
                   "make 56 paired points per synthetic noise type. These nested budgets share labels.")
        table=paired_panel(bank,field)
        if len(table):
            st.dataframe(table,hide_index=True,width="stretch")
        else:
            st.info("Waiting for neural scores.")
        if not candidates.empty:
            st.subheader("Images changed relative to the parent", anchor=False)
            st.caption("Count of images absent from the same-budget parent set. MaxHerding variants use MaxHerding. All others use ProbCover.")
            st.dataframe(candidates.pivot(index='budget',columns='method',values='changed').rename(
                columns=WEIGHTS).astype("Int64"),width="stretch")
