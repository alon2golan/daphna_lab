"""One acquisition history, matched classifiers. Keep annotation draws separate."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from vast_herding_dashboard_20261120 import classifier_sync, random25, random_panel
from vast_herding_dashboard_20261120.budget_bands import RANGES, BUDGETS


BANKS = {"CIFAR-100": {"byol": "BYOL", "simclr": "SimCLR"}, "ImageNet50": {"imagenet50": "BYOL"}}
CASES = {'clean':'Clean', **{f'{k}{r}': f'{title} {r}%' for k,title in
         [('sym','Symmetric'),('asym','Asymmetric')] for r in (20,30,40,50)}, 'cifar100n':'CIFAR-100N · human'}
AL = {'probcover':'ProbCover','npc':'Netta’s NPC','maxherding':'MaxHerding','uherding':'U-Herding'}
ACQUISITIONS = {**AL, 'random':'Random'}
COMPARE = "compare_global"
AL_STYLES = {
    "maxherding": (AL["maxherding"], "#757B86", "square"),
    "probcover": (AL["probcover"], "#1479E7", "circle"),
    "uherding": (AL["uherding"], "#E1840F", "triangle-up"),
    "npc": (AL["npc"], "#009472", "diamond"),
    "random": ("Random", "#A457D6", "cross"),
}
STYLES = {
    'local': ('Local neighbours','#1479E7','circle'),
    'global': ('Global neighbours','#F08316','diamond'),
    'class_cov': ('D · Class covariance','#C42B91','hexagon'),
    'local75': ('B · Local 75 neighbours','#008BA8','triangle-right'),
    'blend30': ('Local + Global · β=30','#758514','pentagon'),
    'one_nn': ('1NN','#A457D6','triangle-up'),
    'mlp': ('MLP','#069C78','square'),
    'supervised': ('Fully supervised · ResNet-18','#654534','triangle-down'),
    'itai': ('Itai · protected VAST','#DE3552','star'),
}
# One preselected ProbCover graph per feature bank, shared by every classifier.
RADIUS = {"byol": 0.65, "simclr": 0.65, "imagenet50": 0.85}
SOURCE = Path(__file__).with_name("classifier_scores.csv")
CANDIDATES = SOURCE.with_name("classifier_candidates.csv.gz")
NEW_HEADS = ["class_cov", "local75", "blend30"]
SHORT = "100–2,000"
RANDOM = SOURCE.with_name("classifier_random_byol.csv")
EXTENSION = SOURCE.with_name("classifier_imagenet50_extension.csv")
FITS = SOURCE.parents[1] / "matched_research/omega_search/cov085_20261215/basic.csv"
HEADS = {key: style[0] for key, style in STYLES.items()}
VIEWS = ["Accuracy", "Accuracy vs. reference", "Pseudocode"]


def extended():
    path=SOURCE.with_name("classifier_long.csv")
    if not path.exists():
        return pd.DataFrame()
    ext=pd.read_csv(path)
    assert ext.budget.isin(range(2500,10001,500)).all()
    assert (ext.fitted_count<=ext.budget).all()
    return ext

def budget_view(data, key, bank, methods, *, short=False):
    budgets = random25.GRID if methods == ["random"] and data.budget.max()>10000 else BUDGETS
    if key is not None:
        sel=st.segmented_control("Budget range",list(RANGES),default="100–10,000",key=key) or "100–10,000"
        budgets=BUDGETS[RANGES[sel]]
    if short:
        budgets = [b for b in budgets if b <= 2000]
    data=data[data.budget.isin(budgets)]
    if "probcover" in methods and bank=="imagenet50" and budgets[-1]>9000:
        st.caption("At 9,047 labels ProbCover covered the entire pool. The 9,500 and 10,000 points break zero-gain ties by lowest unused image ID.")
    gaps=[ACQUISITIONS.get(m,m.title()) for m in methods if data[data.method==m].budget.nunique()<len(budgets)]
    stop = {"asym30":2500, "asym40":2200, "asym50":1600, "sym50":3500}
    if gaps and methods==["npc"] and bank=="imagenet50" and not data.empty and data.condition.iloc[0] in stop:
        st.caption(f"NPC ends at {data.budget.max():,} displayed labels. AUM retained zero images at "
                   f"{stop[data.condition.iloc[0]]:,}, so later rounds have no classifier to evaluate.")
    elif gaps:st.caption("Results are incomplete for "+", ".join(gaps)+". Only available measurements are plotted.")
    if data.empty:
        st.info("No measurements available for this combination yet.")
        st.stop()
    return data

def measurements():
    raw = pd.read_csv(SOURCE)
    # pc_tuned was tuned on 1NN. Use it only for ImageNet50 where it also won the MLP sweep.
    primary = raw.bank.isin(RADIUS)
    ordinary = raw.method.isin(["maxherding", "uherding", "npc"])
    pc = raw.method.eq("probcover") & raw.bank.isin(["byol", "simclr"])
    tuned = raw.method.eq("pc_tuned") & raw.bank.eq("imagenet50")
    data = raw[primary & (ordinary | pc | tuned)].copy()
    data["method"] = data.method.replace({"pc_tuned": "probcover"})
    if EXTENSION.is_file():
        extra = pd.read_csv(EXTENSION)
        assert extra.bank.eq("imagenet50").all() and extra.method.eq("probcover").all()
        assert extra.budget.gt(1400).all()
        if FITS.is_file():
            keys = ["method", "condition", "budget", "membership_key"]
            fits = pd.read_csv(FITS)
            extra = extra.merge(fits[keys + ["mlp"]], how="left", on=keys, validate="1:1", indicator=True)
            if not extra["_merge"].eq("both").all():
                raise ValueError("ImageNet50 classifier histories do not match the saved labeled images.")
            extra = extra.drop(columns="_merge")
        data = pd.concat([data, extra], ignore_index=True)
    extra=extended()
    if not extra.empty:
        data=pd.concat([data,extra[extra.method!="random"]],ignore_index=True)
    coverage = data[data.method.eq("probcover")]
    if not coverage.radius.eq(coverage.bank.map(RADIUS)).all():
        raise ValueError("ProbCover radius does not match the selected feature bank.")
    assert not data.duplicated(["bank", "condition", "method", "budget"]).any()
    assert data.groupby(["bank", "condition"]).annotation_sha256.nunique().eq(1).all()
    assert data.seed.eq(0).all() and data.draw.eq(0).all()
    return classifier_sync.add_itai(data.drop(columns="five_nn").sort_values("budget"))


def random_scores(data):
    assert data.condition.nunique() == data.bank.nunique() == 1
    rows = random_panel.scores(data.bank.iloc[0], data.condition.iloc[0])
    assert set(rows.annotation_sha256) == set(data.annotation_sha256)
    assert set(rows.membership_key).isdisjoint(data.membership_key)
    return rows


def add_candidates(data, path=CANDIDATES):
    """Join correct counts only on the exact training history, annotations and test split."""
    scores = pd.read_csv(path)
    if scores.duplicated(classifier_sync.IDENTITY).any():
        raise ValueError("Duplicate neighbour classifier results")
    paired = data.merge(scores, on=classifier_sync.PAIRS, how="left", validate="1:1")
    for key in NEW_HEADS:
        counts = paired[key]
        if not (counts.between(0, paired.test_count) & counts.mod(1).eq(0)).all():
            raise ValueError(f"Missing, mismatched or invalid result for {HEADS[key]}")
        paired[key] = 100 * counts / paired.test_count
    return paired


def remember_classifiers(widget, available):
    # The supervised control is only available for Random. Retain explicit choices
    # for hidden options without adding them when users select a smaller subset.
    previous = st.session_state.get("neighbour_choices", [])
    hidden = [k for k in previous if k not in available]
    st.session_state.neighbour_choices = list(st.session_state[widget]) + hidden


def classifier_picker(column, available):
    choices = st.session_state.get("neighbour_choices", available)
    widget = "neighbour_picks_random" if "supervised" in available else "neighbour_picks"
    return column.multiselect("Classifiers", available,
                              default=[k for k in choices if k in available], format_func=HEADS.get,
                              help="Choose curves here to keep them when you change acquisition method. "
                                   "Fully supervised is available only for Random.",
                              key=widget, on_change=remember_classifiers, args=(widget, available))


def plot(block, chosen, ref=None, *, styles=STYLES, short=False):
    fig = go.Figure()
    long_random = block.budget.max()>10000 or (
        'method' in block and block.method.eq('random').all() and not block.empty
        and (block.bank.iloc[0],block.condition.iloc[0]) in random_panel.SPECIAL)
    for key in chosen:
        name, color, marker = styles[key]
        values = block[key] if ref is None else (block[key] - block[ref]).round(6)
        if values.isna().all():
            continue
        zero = key == ref
        # VAST fits finish out of order. Draw a marker only at each measured point.
        keep = values.notna() if "itai" in (key,ref) else slice(None)
        if values.count() == 1:
            zero = False
        value = "%{y:.2f}%" if ref is None else "%{y:+.2f} pp · %{customdata:.2f}%"
        fig.add_scatter(
            x=block.budget.loc[keep], y=values.loc[keep], name=name, connectgaps=False,
            mode="lines" if zero else "lines+markers",
            line=dict(color="#858A94" if zero else color, width=3 if zero or key=="local" else 2.2, dash="solid"),
            marker=dict(size=9 if key=="itai" else 6, symbol=marker),
            customdata=block[key].loc[keep] if ref is not None else None,
            hovertemplate=name+" · "+value+"<extra></extra>")
    fig.update_layout(height=425, margin=dict(l=10, r=10, t=10, b=12), hovermode="x unified",
                      legend=dict(orientation="h", y=-.17))
    lo,hi=BUDGETS[0],BUDGETS[-1]
    ticks=[lo]+[b for b in BUDGETS if b%1000==0]
    if short:
        hi = 2000
        ticks = [lo, *range(200, hi+1, 200)]
    elif long_random:
        hi = random25.GRID[-1]
        ticks = [lo, *range(2000, 25000, 2000), 25000]
    fig.update_xaxes(title_text="Label budget", tickvals=ticks, tickformat=",d", hoverformat=",d",
                     range=[lo-50,hi+75])
    fig.update_yaxes(title_text="Test accuracy" if ref is None else f"Gain vs. {styles[ref][0]} (pp)",
                     ticksuffix="%" if ref is None else "", zeroline=False)
    return fig


def scorecard(data, chosen, ref):
    rows = []
    for method in ACQUISITIONS:
        g = data[data.method.eq(method)]
        for key in chosen:
            if key == ref:
                continue
            paired = g.dropna(subset=[key, ref])
            if paired.empty:
                continue
            gain = (paired[key] - paired[ref]).round(6)
            rows.append({"Acquisition": ACQUISITIONS[method], "Classifier": HEADS[key],
                         "Mean accuracy (%)": paired[key].mean(), f"{HEADS[ref]} (%)": paired[ref].mean(),
                         "Mean gain (pp)": gain.mean(), "Wins": f"{gain.gt(0).sum()}/{len(gain)}",
                         "Ties": int(gain.eq(0).sum())})
    return pd.DataFrame(rows).round(2)


def global_scores(data):
    """Compare acquisitions at equal annotation budgets on one bank and noise vector."""
    if data[["bank", "condition", "annotation_sha256", "seed", "draw", "test_count"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Global comparison needs a single dataset, feature bank and draw")
    table = data.pivot(index="budget", columns="method", values="global").sort_index()
    return table.rename_axis(columns=None).reset_index()


def global_scorecard(wide, methods, ref):
    rows = []
    for method in methods:
        if method == ref:
            continue
        paired = wide[[method, ref]].dropna()
        if paired.empty:
            continue
        gap = (paired[method] - paired[ref]).round(6)
        rows.append({"Acquisition": ACQUISITIONS[method], "Global (%)": paired[method].mean(),
                     f"{ACQUISITIONS[ref]} (%)": paired[ref].mean(), "Mean gain (pp)": gap.mean(),
                     "Wins": f"{gap.gt(0).sum()}/{len(gap)}", "Ties": int(gap.eq(0).sum())})
    return pd.DataFrame(rows).round(2)


def compare_global(data, has_random, relative, *, short=False):
    methods = list(AL)
    if has_random:
        methods.append("random")
        data = pd.concat([data, random_scores(data)], ignore_index=True)
    if short:
        data = data[data.budget.between(100, 2000)]
    wide = global_scores(data)
    st.caption("Every curve uses Global neighbours. Only the acquisition method changes. "
               "NPC counts all requested labels and fits on the labels retained by AUM.")
    left, right = st.columns([3, 1])
    selected = left.multiselect("Acquisitions", methods, default=methods, format_func=ACQUISITIONS.get,
                                key="heads_global_choices_"+str(has_random))
    ref = right.selectbox("Reference" if relative else "Scorecard reference", methods, index=methods.index("maxherding"),
                          format_func=ACQUISITIONS.get, key="heads_global_reference")
    if not selected:
        st.info("Choose an acquisition method to display.")
        return
    lines = list(dict.fromkeys([ref, *selected])) if relative else selected
    curves, board = st.tabs(["Learning curves", "Scorecard"])
    with curves:
        st.subheader("Global neighbours by acquisition method", anchor=False)
        if relative:
            st.caption("Gains use budgets measured for both methods. The gray reference is at zero.")
        st.plotly_chart(plot(wide, lines, ref if relative else None, styles=AL_STYLES, short=short),
                        width="stretch", key="heads_plot_global", config={"displaylogo":False})
        if not short:
            st.caption("Each line ends at its latest measured budget. Random extends to 25,000 for CIFAR-100 BYOL with clean or human labels.")
    with board:
        st.caption("Each row uses only budgets shared with "+ACQUISITIONS[ref]+". Gains are in percentage points.")
        summary = global_scorecard(wide, selected, ref)
        if summary.empty:
            st.info("Select a second method to compare paired budgets.")
        else:
            st.dataframe(summary, hide_index=True, width="stretch")
        st.dataframe(wide[["budget", *lines]].rename(columns={"budget":"Budget",**ACQUISITIONS}).round(2),
                     hide_index=True, width="stretch")
    st.download_button("Download Global accuracies", wide[["budget", *lines]].to_csv(index=False),
                       "global_by_acquisition.csv", "text/csv", key="heads_global_csv")


def page():
    st.title("Local and Global Neighbours")
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="heads_view") or VIEWS[0]
    if view == "Pseudocode":
        st.markdown(SOURCE.with_name("CLASSIFIER_COMPARISON.md").read_text())
        return

    data = measurements()
    c1, c2, c3 = st.columns([1, 1, 1.35])
    dataset = c1.selectbox("Dataset", list(BANKS), key="heads_dataset")
    features = BANKS[dataset]
    bank = c2.selectbox("Features", list(features), format_func=features.get, key="heads_bank")
    data = data[data.bank.eq(bank)]
    case = c3.selectbox("Noise condition", [c for c in CASES if c in set(data.condition)],
                        format_func=CASES.get, key="heads_condition")
    data = data[data.condition.eq(case)]
    has_random = (bank,case) in random_panel.SPECIAL or random_panel.PANEL.exists()
    controls = dict(AL)
    if has_random:
        controls["random"] = "Random"
    controls[COMPARE] = "Compare AL · Global neighbours"
    which = st.segmented_control("Acquisition method", list(controls), format_func=controls.get,
                                 default="probcover", key="heads_acquisition_v2") or "probcover"
    if which not in controls:
        which = "probcover"
    short = st.segmented_control("Budget range", ["Full range", SHORT], default="Full range",
                                 key="heads_range") == SHORT
    if which == COMPARE:
        compare_global(data,has_random,view=="Accuracy vs. reference",short=short)
        if classifier_sync.ENABLED.is_file():
            classifier_sync.live_updates(random_grid=has_random and which in (COMPARE, "random"))
        return
    methods = [which]
    if which == "random":
        data = random_scores(data)
        pool = 57847 if bank=="imagenet50" else 45000
        st.caption(f"Random uses the first B images of one seed-0 shuffle of {pool:,} eligible training images. "
                   "Every classifier receives the same labeled images at budget B.")
        st.caption(f"MLP uses frozen {features[bank]} features. Fully supervised trains ResNet-18 from scratch on raw images. "
                   "CIFAR-100 uses the same raw-image fit across both encoders when the labels and image order match.")
    else:
        data = data[data.method.isin(methods)]
    data = add_candidates(budget_view(data,None,bank,methods,short=short))
    if which == "random":
        st.caption(" · ".join(f"{HEADS[k]} {data[k].count()}/{len(data)}" for k in random25.EPOCHS))
    available = [key for key in HEADS if key in data]
    refs = [key for key in ["mlp","one_nn","global","local",*NEW_HEADS,"itai","supervised"] if key in available]
    left, right = st.columns([3,1])
    chosen = classifier_picker(left, available)
    preferred = st.session_state.get("neighbour_reference", "one_nn" if which=="random" else "mlp")
    ref = right.selectbox("Reference" if view == "Accuracy vs. reference" else "Scorecard reference", refs,
                          index=refs.index(preferred) if preferred in refs else 0,
                          format_func=HEADS.get, key="heads_reference_v3")
    st.session_state.neighbour_reference = ref
    if not chosen:
        st.info("Choose a classifier to display.")
        return
    relative = view == "Accuracy vs. reference"
    lines = chosen if not relative or ref in chosen else [ref, *chosen]
    if "probcover" in methods:
        st.caption(f"ProbCover · δ = {RADIUS[bank]:.2f} for this feature bank. The clean test MLP sweep selected the radius, so these results are exploratory.")
    if "npc" in methods:
        st.caption("NPC keeps its original radius of 0.65. Every classifier uses the same AUM-retained images. The MLP is a separate evaluation on those images.")
        if bank=="imagenet50" and case.startswith("sym"):
            at=data[data.budget.eq(1000)]
            if len(at)==1:
                st.caption(f"At 1,000 labels LowBudgetAUM kept {int(at.fitted_count.iloc[0])} images. "
                           "See [Neighbour ablations](/neighbour-ablations) → NPC filter · ImageNet50 "
                           "for the same selections with cross-validation or all labels.")
    if which!="random" and ("itai" in lines or ref == "itai"):
        ready = data.itai.count()
        if ready < len(data):
            st.caption(f"Itai · protected VAST has {ready} of {len(data)} displayed budgets. Stars mark completed fits.")
    if which!="random" and "mlp" in data and data.mlp.isna().any() and ("mlp" in lines or ref == "mlp"):
        st.caption(f"{data.mlp.isna().sum()} MLP scores are pending. Comparisons use only measured pairs.")
    curves, scores = st.tabs(["Learning curves", "Scorecard"])
    with curves:
        if relative:
            st.caption(f"The gray line is {HEADS[ref]} at zero. Positive values mean higher accuracy on the same labeled set.")
        for method in methods:
            block = data[data.method.eq(method)]
            st.subheader(ACQUISITIONS[method], anchor=False)
            if block.empty:
                st.caption("No measured pairs in this range.")
                continue
            fig = plot(block, lines, ref if relative else None, short=short)
            if fig.data:
                st.plotly_chart(fig, width="stretch", key="heads_plot_"+method, config={"displaylogo":False})
            else:
                st.info("No paired scores are available for this selection.")
    with scores:
        st.caption(f"Each row compares against {HEADS[ref]} at the same budgets. Wins require a positive gain. Ties count in the total.")
        summary = scorecard(data, chosen, ref)
        if summary.empty:
            st.info("Choose another classifier alongside the reference to compare paired scores.")
        else:
            st.dataframe(summary, hide_index=True, width="stretch")
        budgets = sorted(data.budget.unique(), reverse=True)
        budget = st.selectbox("Accuracy at label budget", budgets, key="heads_random_budget" if which=="random" else "heads_budget")
        detail = data[data.budget.eq(budget)].copy()
        detail["method"] = detail.method.map(ACQUISITIONS)
        columns = ["method","fitted_count",*dict.fromkeys([*chosen,ref])]
        if "classes_seen" in detail:
            columns.insert(2, "classes_seen")
        if "npc_linear" in detail and detail.npc_linear.notna().any():
            columns.append("npc_linear")
        st.dataframe(detail[columns].rename(columns={"method":"Acquisition","fitted_count":"Labels used",
                     "classes_seen":"Classes seen","npc_linear":"Original NPC linear",**HEADS}).round(2), hide_index=True, width="stretch")
    st.download_button("Download matched scores", data.to_csv(index=False), file_name=f"{bank}_{case}_classifiers.csv",
                       mime="text/csv", key="heads_csv")
    if classifier_sync.ENABLED.is_file():
        classifier_sync.live_updates(random_grid=has_random and which in (COMPARE, "random"))
