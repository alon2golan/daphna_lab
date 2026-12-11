"""Matched graph-variance acquisition comparisons on the CovHerding page."""
import pandas as pd
import streamlit as st


def pseudocode(group):
    gaussian = group == "MaxHerding"
    with st.expander("Graph variance weighting · pseudocode", expanded=True):
        st.markdown("**1. Build the pool graph once.** Each eligible image connects to its 50 nearest "
                    "neighbors by cosine similarity. Give positive similarities a weight equal to their cube "
                    "and sum the two directions to get $W$.")
        st.latex(r"S=D^{-1/2}WD^{-1/2},\qquad \Phi=\sqrt{N/C}\,[q_1,\ldots,q_C]")
        st.markdown(r"Here $N$ is the eligible pool size, $C$ is the number of classes, $D$ contains the "
                    r"weighted node degrees, and $q_1,\ldots,q_C$ are the leading eigenvectors of $S$. "
                    r"Row $j$ of $\Phi$ gives image $j$ its graph coordinates $\phi_j^\top$.")
        st.markdown("**2. Start with zero labeled images. Set the target weights at the start of each 100-image batch, including the first.** "
                    "Let $L$ contain the images labeled in earlier batches. Compute")
        st.latex(r"A=I+\sum_{i\in L}\phi_i\phi_i^\top,\qquad z_j=A^{-1}\phi_j,"
                 r"\qquad \omega_j=\frac{\|z_j\|^2}{1+\phi_j^\top z_j}.")
        st.markdown(r"The weight is the decrease in $\mathrm{tr}(A^{-1})$ from observing image $j$ under "
                    "this linear graph model. It is large when $j$ measures a direction that previous labels cover poorly.")
        st.markdown("**3. Pick 100 images greedily.** Let $T$ start as $L$. After each pick, add the "
                    "chosen image to $T$ and update coverage. Keep the weights fixed throughout the batch.")
        if gaussian:
            st.latex(r"K_{ij}=\exp(-\|x_i-x_j\|^2/h^2),\quad h=1,\qquad "
                     r"g_{ij}(T)=[K_{ij}-\max_{k\in T}K_{kj}]_+")
            st.caption("The normalized original features determine Gaussian coverage. An empty labeled set gives zero initial coverage.")
        else:
            st.latex(r"g_{ij}(T)=\mathbf{1}\{j\in B(i)\}\,"
                     r"\mathbf{1}\{j\notin\bigcup_{k\in T}B(k)\}")
            st.caption("B(i) is the reference selector’s radius-0.65 ball on normalized features. A target counts only if it is inside this ball and still uncovered.")
        st.latex(r"i^*=\arg\max_{i\notin T}\sum_j\omega_j\,g_{ij}(T).")
        st.markdown("**4. Request the batch labels and repeat.** Add all 100 images to $L$. Use their "
                    "observed labels with the study’s matched evaluator. The next batch recomputes the graph weights.")
        example = ("Suppose image A improves Gaussian coverage by 0.2 for each of three targets "
                   "with weight 0.05, and image B improves coverage by 0.4 for one target with "
                   "weight 0.5. MaxHerding picks A (0.6 versus 0.4). The weighted rule picks B "
                   "(0.03 versus 0.20)." if gaussian else
                   "Suppose A covers three new targets of weight 0.05 each and B covers one new "
                   "target of weight 0.5. ProbCover picks A (3 versus 1). The weighted rule "
                   "picks B (0.15 versus 0.50).")
        st.markdown("**Example.** " + example)
        st.markdown(r"**Unit-direction variant.** Replace each $\phi_j$ above by "
                    r"$r_j=\phi_j/\lVert\phi_j\rVert_2$. This gives every image an equal-length measurement "
                    r"of its graph direction. With zero labels every target has weight $1/2$, so the first "
                    "100 choices match the original selector. Later batches give more weight to directions "
                    "that earlier labeled images represented poorly.")
        st.table(pd.DataFrame([
            [group, "Unit target weights", "Largest coverage gain"],
            ["Graph variance × "+group, "Graph weights fixed for 100 selections", "Largest weighted coverage gain"],
            ["Unit-direction variance × "+group, "Same formula on unit-length graph coordinates", "Largest weighted coverage gain"],
            ["Direct spectral A-optimality", "Graph weights recomputed after each selection", "Largest individual graph weight"],
        ], columns=["Selector","Target weights","Next image"]))
    if gaussian:
        with st.expander("Local class-probability variance · pseudocode"):
            st.markdown("**1. Find each image’s neighbors.** With $N$ images and $C$ classes, take its "
                        "$m=\\lceil N/C\\rceil$ nearest images in the original normalized features, including itself.")
            st.markdown("**2. Count only labels already seen.** At the start of the batch, let "
                        "$n_{jc}$ be the number of neighbors of target $j$ labeled class $c$, and "
                        "$n_j$ the total labeled neighbors. Estimate the probability of each observed label.")
            st.latex(r"p_{jc}=\frac{n_{jc}+1/C}{n_j+1},\qquad "
                     r"\omega_j=\frac{1-\sum_c p_{jc}^2}{n_j+2}.")
            st.markdown("**3. Run ordinary MaxHerding with this weight.** Freeze the weights for 100 choices. "
                        "After each pick update Gaussian coverage. Then label the batch and recount. "
                        "With zero labels, every target has identical weight and the first 100 match MaxHerding.")
            st.markdown("**Example.** With two classes and two labeled neighbors, one of each yields "
                        "$p=(1/2,1/2)$ and weight $0.125$. Two labels of the same class give "
                        "$p=(5/6,1/6)$ and weight about $0.069$. Equally covered targets with conflicting "
                        "neighbor labels receive more emphasis.")
            st.caption("This weight is the total posterior variance of the class frequencies under a "
                       "Dirichlet model with one initial observation shared across classes. The neighborhood "
                       "defines which observations count. The cluster control counts labels in each image’s "
                       "single feature cluster. The count-only control uses 1/(n+2).")


FAMILIES = {"MaxHerding": ("spectral_max", "maxherding"), "ProbCover": ("spectral_pc", "probcover")}
NAMES = {
    "maxherding": "MaxHerding", "uherding": "Full-pool classifier U-Herding",
    "probcover": "ProbCover · fixed radius 0.65", "pc_calibrated": "Calibrated ProbCover",
    "spectral_direct": "Direct spectral A-optimality", "released_uherding": "Released U-Herding",
    "core_max_u_pc": "Best of MaxHerding, full-pool U-Herding and fixed ProbCover",
    "expanded_with_direct": "Best of six reference methods and direct A-optimality",
    "strongest_paper": "Best of six reference methods",
    "npc_all_labels": "NPC acquisition · all labeled images", "weighted_npc_all_labels": "Weighted NPC acquisition · all labeled images",
    "typiclust": "Released TypiClust", "npc_original": "Netta NPC · original classifier",
    "weighted_npc_original": "Weighted NPC · original classifier",
}

PORTABLE_BANKS = {
    "CIFAR-100 · SimCLR · independent 5,000-image pool": "local_simclr",
    "CIFAR-100 · SimCLR · independent 45,000-image pool": "portable_full",
    "STL-10 · SimCLR · full 5,000-image pool": "portable_stl",
}
PORTABLE_METHODS = {
    "spectral_max": "Graph variance × MaxHerding",
    "spectral_pc": "Graph variance × ProbCover",
    "spherical_max": "Unit-direction variance × MaxHerding",
    "spherical_pc": "Unit-direction variance × ProbCover",
    "posterior_local": "Local class-probability variance × MaxHerding",
    "posterior_cluster": "Class-probability variance · feature clusters",
    "posterior_count": "Local label count only",
    "posterior_unit": "Matched unit-weight Gaussian selector",
    **{m: NAMES[m] for m in ("maxherding", "uherding", "probcover", "spectral_direct")},
}
PORTABLE_COLORS = {
    "maxherding": "#808080", "probcover": "#BE3C36", "uherding": "#00865E",
    "spectral_max": "#0072B2", "spectral_pc": "#8C45A7", "spectral_direct": "#BA7900",
    "core_max_u_pc": "#424242", "spherical_max": "#BB6A00", "spherical_pc": "#B95101",
    "posterior_local": "#276647", "posterior_cluster": "#A32D75", "posterior_count": "#756039",
    "posterior_unit": "#767676", "posterior_controls": "#303030",
}
PORTABLE_FILES = ("nearest.csv", "accuracy.csv", "native.csv", "u_nearest.csv", "u_native.csv")
CORE = ("maxherding", "uherding", "probcover")
PORTABLE_PANELS = {"core_max_u_pc": CORE, "posterior_controls": (*CORE,"posterior_unit","posterior_cluster","posterior_count")}
PAIR_KEY = ["condition", "draw", "seed", "metric", "budget", "annotation_sha256", "test_count"]


def portable_data(folder):
    files = [folder / name for name in PORTABLE_FILES if (folder / name).is_file()]
    for study in ("unit_directions","local_posterior"):
        subdir = folder.parent / study / folder.name
        files.extend(subdir / name for name in ("nearest.csv","native.csv") if (subdir / name).is_file())
    frame = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    frame["method"] = frame.method.replace({
        "gv_maxherding": "spectral_max", "gv_probcover": "spectral_pc", "direct_vopt": "spectral_direct"})
    assert frame.method.isin(PORTABLE_METHODS).all() and frame.accuracy.between(0, 100).all()
    assert frame[PAIR_KEY].notna().all().all() and frame.annotation_sha256.str.len().eq(64).all()
    assert not frame.duplicated([*PAIR_KEY, "method"]).any()
    ids = ["condition", "draw", "seed", "budget", "metric"]
    assert frame.groupby(ids).annotation_sha256.nunique().eq(1).all()
    assert frame.test_count.nunique() == 1
    return frame


def portable_pairs(frame, candidate, reference):
    indexed = frame.pivot(index=PAIR_KEY, columns="method", values="accuracy")
    controls = list(PORTABLE_PANELS.get(reference,(reference,)))
    if any(m not in indexed for m in [candidate, *controls]):
        return pd.DataFrame()
    measured = indexed[[candidate, *controls]].dropna()
    best = measured[controls].max(axis=1)
    return pd.DataFrame({"candidate": measured[candidate], "reference": best,
                         "winning_reference": measured[controls].idxmax(axis=1),
                         "gain": (measured[candidate] - best).round(6)}).reset_index()


def portable_page(folder, view, ui):
    frame = portable_data(folder)
    n_test = int(frame.test_count.iloc[0])
    st.caption(f"Graph variance weighting · seed 0 · {n_test:,} official clean test images. "
               "All methods in this comparison use the same feature bank and observed labels.")
    group = st.radio("Comparison group", list(FAMILIES), horizontal=True, key="gv_portable_group")
    standard, parent = FAMILIES[group]
    direction = "spherical_max" if group=="MaxHerding" else "spherical_pc"
    group_variants = (standard, direction, "posterior_local") if group=="MaxHerding" else (standard, direction)
    variants = [m for m in group_variants if m in frame.method.values]
    key = f"gv_{folder.name}_{group}"
    candidate = (st.radio("Target weight", variants, format_func=PORTABLE_METHODS.get, horizontal=True,
                          key=key+"_weight") if variants else standard)
    names = {**PORTABLE_METHODS, "core_max_u_pc": "Strongest of MaxHerding, U-Herding and ProbCover",
             "posterior_controls": "Strongest of three original methods and three posterior controls"}
    extra = ["posterior_controls", "posterior_unit", "posterior_cluster", "posterior_count"] if candidate=="posterior_local" else []
    reference = st.selectbox("Paired reference",
                             ["core_max_u_pc", parent, *[m for m in CORE if m != parent], "spectral_direct",
                              *extra, *[m for m in variants if m!=candidate]],
                             format_func=names.get, key=key+"_reference_"+candidate)
    condition = st.selectbox("Noise condition", ui.conditions_in(frame), format_func=ui.condition_name,
                             key=f"gv_{folder.name}_condition")
    draws = sorted(frame.loc[frame.condition.eq(condition), "draw"].unique())
    draw = (st.selectbox("Annotation draw", draws, key=key+"_draw") if len(draws)>1 else draws[0])
    pairs = portable_pairs(frame, candidate, reference)
    selected = frame[frame.condition.eq(condition) & frame.draw.eq(draw)]
    curves, board = st.tabs(["Learning curves", "Scorecard"])
    with curves:
        choices = [candidate, *CORE, "spectral_direct", *[m for m in extra if m not in PORTABLE_PANELS],
                   *[m for m in variants if m!=candidate]]
        chosen = st.multiselect("Methods to show", choices, default=[candidate, *CORE],
                                format_func=names.get, key=key+"_methods_"+candidate)
        rows = selected.copy()
        relative = view == "Accuracy vs. reference"
        if relative and reference in PORTABLE_PANELS and not pairs.empty:
            best = pairs[pairs.condition.eq(condition) & pairs.draw.eq(draw)].copy()
            rows = pd.concat([rows, best.rename(columns={"reference":"accuracy"}).assign(method=reference)])
        plot_methods = list(dict.fromkeys([*chosen, *([reference] if relative else [])]))
        for metric, title in (("mlp", "MLP"), ("one_nn", "1NN")):
            part = rows[rows.metric.eq(metric) & rows.method.isin(plot_methods)].copy()
            st.markdown("**" + title + "**")
            if part.empty or (relative and reference not in part.method.values):
                st.caption("Waiting for matched checkpoints.")
                continue
            part["method"] = part.method.map(names)
            figure = ui.comparison_chart(part, {"accuracy":title}, [names[m] for m in plot_methods],
                                         sorted(part.budget.unique()), names[reference] if relative else None,
                                         solid_lines=True,
                                         styles={names[m]:(PORTABLE_COLORS[m], "solid", "circle") for m in plot_methods})
            figure.update_xaxes(title_text="Labeled images", range=[70,1430], dtick=200, tick0=0)
            st.plotly_chart(figure, width="stretch", key=key+"_plot_"+metric)
    with board:
        metric = st.radio("Evaluation", ["MLP", "1NN"], horizontal=True, key="gv_portable_metric")
        tag = "mlp" if metric=="MLP" else "one_nn"
        target = 4 if tag=="mlp" else 14
        if reference == "core_max_u_pc":
            st.caption("Each budget requires all three reference scores. The comparison uses their highest accuracy at that budget.")
        if reference == "posterior_controls":
            st.caption("Each budget requires the original three references, the matched unit selector, the "
                       "feature-cluster posterior and the local count-only control. The comparison uses the highest of all six.")
        if pairs.empty or not pairs.metric.eq(tag).any():
            st.info("Waiting for matched checkpoints for this reference and evaluator.")
            return
        available = pairs[pairs.metric.eq(tag)].copy()
        picked = available[available.condition.eq(condition) & available.draw.eq(draw)].sort_values("budget")
        if len(picked):
            st.caption(f"{int(picked.gain.gt(0).sum())}/{len(picked)} strict wins · {picked.gain.mean():+.2f} pp mean "
                       f"· {len(picked)}/{target} scheduled budgets paired")
            picked = picked.assign(winning_reference=picked.winning_reference.map(PORTABLE_METHODS))
            st.dataframe(picked[["budget","candidate","reference","gain","winning_reference"]].rename(columns={
                "budget":"Labeled images","candidate":PORTABLE_METHODS[candidate],"reference":"Reference (%)",
                "gain":"Gain (pp)","winning_reference":"Reference at budget"}).round(3), hide_index=True, width="stretch")
        else:
            st.caption("Waiting for this noise condition and draw.")
        summary = available.groupby(["condition","draw"], sort=False).gain.agg(
            Wins=lambda d:int(d.gt(0).sum()), Ties=lambda d:int(d.eq(0).sum()),
            Paired="size", Mean="mean").reset_index()
        order = {c:i for i,c in enumerate(ui.conditions_in(available))}
        summary = summary.sort_values(["condition","draw"], key=lambda v:v.map(order) if v.name=="condition" else v)
        summary["condition"] = summary.condition.map(ui.condition_name)
        summary["draw"] = summary.draw.map(lambda v:str(v) if v>0 else "Fixed")
        st.markdown("**Across noise settings**")
        st.dataframe(summary.rename(columns={"condition":"Condition","draw":"Annotation draw","Mean":"Mean gain (pp)"})
                     .round(3), hide_index=True, width="stretch")
        ci_file = folder / "intervals.csv"
        if ci_file.is_file() and tag=="one_nn":
            ci = pd.read_csv(ci_file)
            ci = ci[ci.candidate.eq(candidate) & ci.reference.eq(reference)]
            if not ci.empty:
                st.markdown("**Complete regimes · paired 95% test-image intervals**")
                st.caption("Each class-stratified resample keeps all budgets and annotation draws for an image "
                           "together. Intervals condition on the fitted selections, noise draws and the reference "
                           "chosen at each budget.")
                ci = ci.assign(regime=ci.regime.map(lambda c:{"sym20–50":"Symmetric 20–50%",
                    "asym20–50":"Asymmetric 20–50%"}.get(c, ui.condition_name(c))))
                st.dataframe(ci[["regime","wins","cells","mean_pp","lo95_pp","hi95_pp"]].rename(columns={
                    "regime":"Regime","wins":"Wins","cells":"Paired cells","mean_pp":"Mean gain (pp)",
                    "lo95_pp":"95% lower","hi95_pp":"95% upper"}).round(2),hide_index=True,width="stretch")


def results(folder, bank, group, metric, view, ui):
    if bank not in {"byol", "simclr", "imagenet50"}:
        return
    candidate, parent = FAMILIES[group]
    with st.expander("Graph variance weighting · " + group, expanded=True):
        file = folder / "paired.csv"
        if not file.is_file():
            st.caption("Paired evaluation results are pending.")
            return
        pairs = pd.read_csv(file)
        cells = pairs.loc[pairs.bank.eq(bank) & pairs.candidate.eq(candidate) & pairs.metric.eq(metric) & pairs["sample"].eq("official_test")].copy()
        if cells.empty:
            st.caption("Paired evaluation results for this feature bank and evaluator are pending.")
            return
        key = ["reference", "condition", "budget", "seed", "annotation_sha256"]
        if cells[key].isna().any().any() or cells.duplicated(key).any():
            st.error("The export contains incomplete or duplicate pair keys.")
            return
        delta = cells.candidate_accuracy - cells.reference_accuracy
        if not delta.sub(cells.delta_pp).abs().le(2e-5).all():
            st.error("Published gains disagree with their paired accuracies.")
            return
        metric_key = f"graph_variance_{group}_{metric}"
        choices = cells.reference.drop_duplicates().tolist()
        choices = sorted(choices, key=lambda k: (k != parent, k))
        names = dict(NAMES)
        if metric == "one_nn":
            names.update(npc_original="Netta NPC · 1NN on AUM-retained labels",
                         weighted_npc_original="Weighted NPC · 1NN on AUM-retained labels")
        reference = st.selectbox("Paired reference", choices, format_func=lambda k:names.get(k,k),
                                 key=metric_key+"_ref")
        data = cells[cells.reference.eq(reference)]
        conditions = ui.conditions_in(data)
        condition = st.selectbox("Graph variance noise condition", conditions, format_func=ui.condition_name,
                                 key=metric_key+"_condition")
        chosen = data[data.condition.eq(condition)].sort_values("budget")
        if chosen.budget.duplicated().any():
            st.error("Multiple runs share this budget. Select a single matched run.")
            return
        if reference == "core_max_u_pc":
            st.caption("Each budget uses the strongest matched MaxHerding, full-pool classifier U-Herding or fixed ProbCover result.")
            if metric == "mlp":
                st.caption("The prespecified four-budget screen requires at least three strict wins "
                           "and a mean gain of at least 0.50 pp at 100, 400, 800 and 1,400 labels.")
        if reference in {"strongest_paper","expanded_with_direct"}:
            direct = " and the direct spectral selector" if reference == "expanded_with_direct" else ""
            st.caption("Each displayed budget has all six comparisons: MaxHerding, full-pool and released "
                       "U-Herding, fixed and calibrated ProbCover, and TypiClust" + direct + ".")
        if reference in {"npc_original","weighted_npc_original"}:
            st.caption("NPC uses its original classifier. This comparison measures the complete pipelines." if metric=="mlp" else
                       "NPC applies 1NN to labels retained by its AUM filter. The graph-weighted arm uses all labeled observations.")
        gains = chosen.delta_pp
        wins = gains.gt(1e-6).sum()
        st.caption(f"{wins}/{len(chosen)} strict budget wins · mean gain {gains.mean():+.2f} pp · "
                   f"{int(chosen.budget.min()):,}–{int(chosen.budget.max()):,} labeled images")
        table = chosen.rename(columns={"budget":"Labeled images","candidate_accuracy":"Weighted " + group,
                                      "reference_accuracy":"Reference accuracy","delta_pp":"Gain (pp)"})
        if view == "Accuracy vs. reference":
            st.line_chart(table,x="Labeled images",y="Gain (pp)",color="#0072B2")
        else:
            st.line_chart(table,x="Labeled images",y=["Weighted " + group,"Reference accuracy"],color=["#0072B2","#808080"])
        show = ["Labeled images","Weighted " + group,"Reference accuracy","Gain (pp)"]
        if reference in {"core_max_u_pc", "strongest_paper", "expanded_with_direct"} or chosen.winning_reference.nunique()>1:
            table["Reference at budget"] = chosen.winning_reference.map(lambda k:names.get(k,k))
            show.append("Reference at budget")
        st.dataframe(table[show].round(3),hide_index=True,width="stretch")

        summary_file = folder / "summary.csv"
        if summary_file.is_file():
            summary = pd.read_csv(summary_file)
            mask = (summary.bank.eq(bank) & summary.candidate.eq(candidate) &
                    summary.metric.eq(metric) & summary.reference.eq(reference))
            if "sample" in summary:
                mask &= summary["sample"].eq("official_test")
            summary = summary.loc[mask].copy()
            if not summary.empty:
                summary["Noise condition"] = summary.condition.map(ui.condition_name)
                summary["Budget range"] = summary.scope.map({
                    "native_four":"Screen · 100, 400, 800, 1,400",
                    "100_1400":"Full-grid target · 100–1,400",
                }).fillna(summary.scope)
                st.markdown("**Across noise conditions**")
                cols = {"Noise condition":"Noise condition", "Budget range":"Budget range", "budgets":"Paired budgets",
                        "wins":"Wins", "ties":"Ties", "mean_pp":"Mean gain (pp)"}
                st.dataframe(summary[list(cols)].rename(columns=cols).round(3),hide_index=True,width="stretch")


def archive_background(folder, bank, method_names):
    file = folder / "archive_ceiling.csv"
    if bank not in {"byol","simclr","imagenet50"} or not file.is_file():
        return
    data = pd.read_csv(file)
    data = data[data.bank.eq(bank) & data.panel.eq("six")].copy()
    if data.empty:
        return
    with st.expander("Historical benchmark · 20 earlier CovHerding variants"):
        st.caption("This archival comparison uses the same native MLP for all 20 earlier selectors and "
                   "the six controls: MaxHerding, full-pool U-Herding, released U-Herding, fixed ProbCover, "
                   "calibrated ProbCover and TypiClust. Each budget and noise rate uses its strongest control.")
        st.markdown("**Hindsight wins** allow a different historical selector after seeing every result. "
                    "**Best fixed variant** holds one selector for the entire regime, chosen by its mean gain.")
        data["Regime"] = data.regime.map({"clean":"Clean","symmetric":"Symmetric 20–50%",
                                         "asymmetric":"Asymmetric 20–50%","cifar100n":"CIFAR-100N · human"})
        data["Six controls available"] = data.paired.astype(str) + "/" + data.budgets.astype(str)
        data["Best fixed variant"] = data.best_fixed.map(lambda k: method_names.get(k,k))
        cols = {"Regime":"Regime", "Six controls available":"Six controls available",
                "hindsight_wins":"Hindsight wins", "hindsight_mean":"Hindsight mean (pp)",
                "Best fixed variant":"Best fixed variant","best_fixed_wins":"Fixed wins",
                "best_fixed_mean":"Fixed mean (pp)"}
        st.dataframe(data[list(cols)].rename(columns=cols).round(2),hide_index=True,width="stretch")
        asymmetric = data[data.regime.eq("asymmetric")].iloc[0]
        if asymmetric.paired < asymmetric.budgets:
            st.caption(f"Asymmetric noise has all six archived controls in {asymmetric.paired}/{asymmetric.budgets} "
                       "cells on this bank. Win counts and mean gains require the complete regime.")
