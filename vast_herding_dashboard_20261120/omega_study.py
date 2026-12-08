"""Uncertainty scores and paired acquisition trials on the frozen CIFAR-100 BYOL features."""
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
if __package__:
    from .adaptive_coverage import ADAPTIVE_FILES, ADAPTIVE_NAMES, FIVE_BUDGET_ARMS, adaptive_scorecard, partition_pilot, include_1nn_checkpoints, density_confirmation, density_profile, direct_probcover_scorecard, support_pool_confirmation, npc_context, rival_pilot, direct_herding_context, adaptive_pseudocode, independent_confirmations, expected_noise_curves, transfer_and_forks, cold_start_factorial, metric_neighborhoods, native_pool_confirmation
else:
    from adaptive_coverage import ADAPTIVE_FILES, ADAPTIVE_NAMES, FIVE_BUDGET_ARMS, adaptive_scorecard, partition_pilot, include_1nn_checkpoints, density_confirmation, density_profile, direct_probcover_scorecard, support_pool_confirmation, npc_context, rival_pilot, direct_herding_context, adaptive_pseudocode, independent_confirmations, expected_noise_curves, transfer_and_forks, cold_start_factorial, metric_neighborhoods, native_pool_confirmation

DATA = Path(__file__).resolve().parents[1] / "matched_research/omega_search"
PRIMARY = [400, 800, 1200, 1600, 2000]
NAMES = {
    "maxherding": "MaxHerding", "uherding": "U-Herding · lab fixed bandwidth",
    "js": "Base neighbor JS", "broadcast_js": "Broadcast JS",
    "robust_margin": "Worst broadcast margin", "midpoint_margin": "Mean broadcast margin",
    "rank_broadcast": "Percentile broadcast JS", "entropy": "Mean broadcast entropy",
    "mlp_margin": "Classifier margin", "random": "Random",
    "bootstrap": "Bootstrap backup disagreement", "second": "Single backup disagreement",
    "additive_herding": "Additive herding (1 + u)", "additive_probcover": "Additive ProbCover (1 + u)",
    "gain": "Local correction gain", "risk_only": "Risk-only coverage",
    "concentration": "Shared nearest-label coverage", "split_js": "Split-label broadcast JS",
    "all_anchors": "Kernel variance · all labeled images", "nearest": "Kernel variance · nearest labeled image",
    "class_utility": "Class-count utility", "takeover": "Risk per expected takeover gain",
    "takeover_uniform": "Takeover normalization alone",
    "npc": "Netta NPC", "weighted_npc": "Weighted NPC", "probcover": "ProbCover",
    "npc_risk_only": "NPC with risk weight", "npc_additive": "NPC with additive risk",
    "broadcast_only": "Broadcast JS without offset",
    **{f"broadcast_js_{d:02}": f"Broadcast JS · {d} steps" for d in (5, 7, 10)},
    "margin_bootstrap": "U-Herding × additive instability",
    "backup_consensus": "Backups agree on the alternative", "backup_plurality": "Both backups disagree with the nearest label",
    "repeat_probcover":"Observed disagreement discount", "fixed_repeat_probcover":"Fixed ½ discount",
    "error_repeat_probcover":"Symmetric-error inversion discount",
    "gaussian_tie_probcover":"Gaussian tie-break",
    "pc_per_pick_h":"ProbCover start · refresh H after each choice", "pc_frozen_h":"ProbCover start · freeze H for a batch",
    "released_uherding_byol":"Released U-Herding · original margin", "released_uherding_unit":"Released U-Herding · matched unit",
    "released_uherding_support":"Released U-Herding · uncovered support",
    "initial_density_then_unit":"Density first, then MaxHerding", "uncovered_support_from_empty":"Hard support from zero labels",
    **ADAPTIVE_NAMES,
}


@st.cache_data(ttl=90, show_spinner=False)
def completed_grid():
    """Read the final cluster export when available and keep an offline copy."""
    cache = DATA / "results/complete_grid_20261201.tar.gz"
    names = ("accuracy.csv", "published.csv", "paired.csv")
    try:
        if cache.is_file():
            content = cache.read_bytes()
        else:
            remote = "/cs/labs/daphna/tomn/projects/cifar100_grid_fill_20261201/verified_exports"
            command = f"tar -C {remote} -czf - " + " ".join(names)
            connection = os.environ.get("HERDING_FOLLOWUP_CONNECTION")
            socket = Path(f"/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock")
            if connection:
                args = ["bash", connection, "exec", command]
            elif socket.is_socket():
                args = ["ssh", "-S", str(socket), "-o", "BatchMode=yes", "-o", "ConnectTimeout=2",
                        "tomn@phoenix-gw.cs.huji.ac.il", command]
            else:
                return {}
            content = subprocess.run(args, capture_output=True, check=True, timeout=10).stdout
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
            tables = {name: pd.read_csv(archive.extractfile(name)) for name in names}
        if not cache.exists():
            with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
                stream.write(content)
                temporary = Path(stream.name)
            temporary.replace(cache)
        return tables
    except (OSError, subprocess.SubprocessError, tarfile.TarError, KeyError, ValueError, EOFError):
        return {}


def measured_table(relative):
    tables = completed_grid()
    name = Path(relative).name
    return tables[name].copy() if name in tables else pd.read_csv(DATA / relative)


def herding_data(metric):
    frame = measured_table("results/accuracy.csv")
    sparse = DATA / "results/sparse.csv"
    if metric == "one_nn" and sparse.exists():
        frame = pd.concat([frame, pd.read_csv(sparse)]).drop_duplicates(["condition", "method", "budget"])
    published = DATA / "results/published.csv"
    if metric == "one_nn" and published.is_file():
        ref = measured_table("results/published.csv").rename(columns={"one_nn_all":"one_nn"})
        frame = pd.concat([frame, ref], ignore_index=True)
    return frame.dropna(subset=[metric])


def risk_replication(condition):
    ci = DATA / "results/human_paired_ci.csv"
    if condition == "cifar100n" and ci.is_file():
        st.markdown("**Sampling uncertainty on the original test images**")
        st.caption("95% paired bootstrap intervals for the mean gain across five budgets. Each draw keeps the class counts fixed and carries each test image across all five budgets. These intervals condition on the fitted acquisition histories.")
        st.dataframe(pd.read_csv(ci).assign(reference=lambda d: d.reference.map(NAMES)).round(3))
    effect = DATA / "results/human_effect.csv"
    if condition == "cifar100n" and effect.is_file():
        with st.expander("How annotation errors affected 1NN"):
            st.caption("Post-acquisition diagnostic. Keep each method's selected images fixed and compute what 1NN would have scored if their labels had been clean. Actual test accuracies use human labels.")
            st.dataframe(pd.read_csv(effect).groupby("method").mean(numeric_only=True).drop(columns="budget").rename(index=NAMES).round(2))
    st.markdown("The original acquisition pool contains 45,000 images. The 5,000-image pilots and fresh synthetic noise draws appear under **5,000-image pilots**.")
    repfile = DATA / "results/large_replicas.csv"
    if repfile.exists():
        d = pd.read_csv(repfile)
        d = d[(d.condition == condition) & d.budget.isin(PRIMARY)]
        if not d.empty:
            st.caption("The two 40,000-image pools share 35,576 images. They use the original condition's annotations and test set. Each pool has its own initial 100 MaxHerding labeled images.")
            st.dataframe(d.groupby("seed")[["vs_maxherding_pp","vs_bootstrap_pp"]].agg(["mean","count"]).round(3))
            with st.expander("Each paired replication checkpoint"):
                st.dataframe(d[["seed","budget","maxherding","bootstrap","risk_only","vs_maxherding_pp","vs_bootstrap_pp"]].round(2))
        else:
            st.info("The 40,000-image replications have no exported primary pairs for this condition yet.")
    else:
        st.info("Two 40,000-image acquisition pools are being tested. All arms share the original human annotations and clean test set.")
    fresh = DATA / "results/fresh_noise.csv"
    if fresh.is_file():
        st.markdown("**Fresh synthetic noise on the original 45,000-image pool**")
        d = pd.read_csv(fresh)
        d = d[d.budget.isin(PRIMARY)]
        paired = d.groupby(["condition","seed"])[["vs_maxherding_pp","vs_bootstrap_pp"]]
        st.dataframe(paired.agg(["mean","count"]).round(3))
        if not d.empty:
            st.caption("Across the available new symmetric-noise draws and primary budgets.")
            raw = d[["vs_maxherding_pp","vs_bootstrap_pp"]].rename(columns={"vs_maxherding_pp":"MaxHerding","vs_bootstrap_pp":"Additive control"})
            st.dataframe(pd.DataFrame({"Mean gain (pp)":raw.mean(), "Wins":raw.gt(0).sum(), "Paired comparisons":raw.count()}).round(3))


def broadcast_replication():
    st.caption("Two fresh annotation draws at each of 30%, 40% and 50% symmetric noise on the same full pool. Compare the split-label and original broadcast weights in herding.")
    file = DATA / "sparse/split_fresh_paired.csv"
    if file.is_file():
        rows = pd.read_csv(file)
        rows = rows[rows.budget.isin(PRIMARY)]
        numeric = ["vs_broadcast_js_pp","vs_maxherding_pp","vs_risk_only_pp"]
        st.dataframe(rows.groupby(["condition","seed"])[numeric].mean().round(3))
        with st.expander("Every replication checkpoint"):
            st.dataframe(rows.drop(columns="annotation_sha256").round(3))
    else:
        st.info("The fresh-noise validation is pending.")
    fixed = DATA / "sparse/split_fixed_paired.csv"
    if fixed.is_file():
        control = pd.read_csv(fixed)
        st.caption("Clean and human-label checks reuse their original annotations. Each appears once.")
        st.dataframe(control[control.budget.isin(PRIMARY)].groupby("condition")[["vs_broadcast_js_pp","vs_maxherding_pp","vs_risk_only_pp"]].mean().round(3))


def npc_forks(condition):
    forks_file = DATA / "npc_risk/forks.csv"
    if forks_file.exists():
        sample = pd.read_csv(forks_file)
        sample = sample[sample.condition == condition]
        if not sample.empty:
            with st.expander("One changed NPC batch from an identical history"):
                st.caption("Start 100 labels before each listed budget from exactly the same released NPC history. Change the target weights for the final 100 labeled images. Evaluate all-label cosine 1NN. Each row is a separate intervention.")
                comp = sample.pivot(index="budget", columns="method", values="one_nn")
                st.dataframe(comp.rename(columns={"npc":"Netta NPC","additive":"NPC with additive risk","risk_only":"NPC with risk weight"}).round(2))


def npc_summary():
    st.subheader("Paired gains on Netta’s original classifier")
    st.caption("Only the acquisition weight changes. Additive NPC counts each uncovered target as 1 + its nearest-label instability. AUM and the released 500-epoch classifier stay fixed.")
    pairs = measured_table("npc_risk/paired.csv")
    arm = st.radio("NPC acquisition weight", ["additive", "risk_only"], horizontal=True)
    span = st.radio("Budgets to summarize", ["All 17 budgets", "Five primary budgets"], horizontal=True)
    budgets = list(range(400, 2001, 100)) if span == "All 17 budgets" else PRIMARY
    pairs = pairs[(pairs["mode"] == arm) & (pairs.readout == "released_linear") & pairs.budget.isin(budgets)]
    grid = pairs.pivot(index="condition", columns="budget", values="delta_pp")
    wins = grid.round(8).gt(0).sum(axis=1)
    counts = grid.count(axis=1)
    st.write(f"{wins.sum()} wins in {counts.sum()} paired comparisons. "
             f"{((wins * 2 > counts) & counts.eq(len(budgets))).sum()} settings won a majority of the selected budgets.")
    grid["Mean gain (pp)"] = grid.mean(axis=1)
    grid["Budgets won"] = wins
    grid.index = grid.index.map(condition_name)
    grid.columns = grid.columns.map(str)
    st.dataframe(grid.round(2), width="stretch")
    st.caption("Each entry is candidate minus ordinary NPC in percentage points. Human CIFAR-100N and symmetric 50% were pilots. Asymmetric 50% and symmetric 30% were preregistered holdouts. All use seed 0.")


def pseudocode():
    st.markdown("**1. Start from MaxHerding.** Unit-normalize the BYOL feature of every image. "
                "The acquisition pool has 45,000 images. Start with an empty labeled set L.")
    st.latex(r"S_{ji}=\exp(-\|z_j-z_i\|^2)")
    st.code("""Repeat until 2,000 labels:
    Compute one target weight for each pool image j from the labels in L.
    At the first round, use weight 1 for every target.
    Start a batch B with no images.
    Repeat 100 times:
        coverage[j] = best similarity of j to an image in L or B (initially 0)
        gain[i] = sum_j weight[j] * max(0, S[j,i] - coverage[j])
        Add the unqueried i with largest gain to B.
    Buy each stored annotation in B once. Append these images and labels to L.
    Evaluate the same classifier and cosine 1NN on the clean test set.""", language=None)
    st.markdown("**2. Change the target weight.** MaxHerding uses 1. The lab's U-Herding uses one minus "
                "the calibrated classifier's top-two probability gap. Base JS uses 1 plus the graph-weighted mean JS divergence "
                "between a target's one-step class distribution and its neighbors, divided by $\\ln 2$.")
    st.markdown("**Broadcast family.** Make a graph from the union of each image's 13 nearest neighbors. "
                "Starting from labels, propagate class evidence for three rounds in two ways. "
                "Labeled images send their observed class in the first version, and switch to their current class probabilities "
                "after round one in the second. Call the resulting target distributions p and q. "
                "Both versions use the same graph, initialization, and propagation schedule.")
    st.latex(r"h=(p+q)/2,\quad c=\arg\max_k h_k,\qquad m(v)=v_c-\max_{k\ne c}v_k")
    st.markdown("1. **Broadcast JS** uses $u=\\mathrm{JS}(p,q)/\\ln 2$ and $\\omega=1+u$. "
                "JS is zero when both predictions agree, even if both have a near tie.\n"
                "2. **Mean margin** uses $\\omega=1+(1-m(h))/2$.\n"
                "3. **Worst margin** uses $\\omega=1+(1-\\min(m(p),m(q)))/2$. "
                "This is the worst margin over every mixture of the two predictions. The mean-margin control tests what taking the worst adds.\n"
                "4. **Percentile JS** keeps the broadcast JS ordering. Replace $u$ with its percentile rank among all targets, averaging ties.\n"
                "5. **Split-label JS** keeps the JS formula and both broadcast rules. In each labeled batch, a fixed randomized split sends 50 labels to the first rule and 50 to the second. Each view keeps its assigned labels in future batches.")
    st.markdown("**Nearest-label family.** Sort the labeled images from closest to farthest for each target. "
                "Call the closest annotation y. Temporarily exclude that first image and draw m times, with replacement, "
                "from the remaining m−1, where m is the number of labels. "
                "Let q be the probabilities of each class winning as the nearest surviving image. The implementation computes q exactly.")
    st.latex(r"P(\text{nearest backup has rank }k)=\left(\frac{m-k}{m-1}\right)^m-\left(\frac{m-k-1}{m-1}\right)^m,\quad k=1,\ldots,m-1")
    st.markdown("1. **Single backup** uses $\\omega=1+\\mathbf{1}[y_2\\ne y]$, where $y_2$ is the next closest label.\n"
                "2. **Bootstrap backup** uses $\\omega=1+(1-q_y)$. It gives more coverage to targets with an unstable closest label.\n"
                "3. **Local correction gain** uses $\\omega=1+\\sum_c q_c^2-q_y$. Under independent draws from q, "
                "the old label is correct with probability $q_y$ and a newly drawn label is correct with probability $\\sum_c q_c^2$.\n"
                "4. **Risk-only coverage** removes the uniform term and uses $\\omega=1-q_y$. This gives all coverage weight to estimated instability.\n"
                "5. **Shared nearest-label coverage** ignores class labels. Map each target to its nearest labeled image, then weight the target by the fraction of the pool sharing that image.")
    st.markdown("**Kernel variance.** A target the labeled images already represent gets less weight. The all-image version uses "
                "$\\omega_j=1-S_{jL}S_{LL}^{-1}S_{Lj}$, the residual variance of a noiseless Gaussian process with covariance S. "
                "The single-image control uses $\\omega_j=1-\\max_{l\\in L} S_{jl}^2$. Both versions see only the features.")
    st.markdown("**Class-count utility.** Predict the nearest acquired class c, count its acquired examples $n_c$, and set $\\omega_j=\\log(1+1/(1+n_c))$. "
                "This is the increment in log class-count utility from observing another example of c.")
    st.markdown("**Expected nearest-label takeovers.** Write $g_{ji}=\\max(0,S_{ji}-\\mathrm{coverage}_j)$ before buying the batch. "
                "For each target j, let $d_j$ be the mean of its strictly positive gains across candidates. "
                "Use $\\omega_j=u_j/d_j$ for the risk-weighted candidate, or $1/d_j$ for its normalization-only control. "
                "Use zero for an already fully covered target. When a uniformly drawn candidate beats j's current nearest image, its expected normalized gain is one.")
    st.markdown("**Standalone uncertainty.** Buy the 100 unqueried images with the highest uncertainty score directly. "
                "Random ties are shared by all methods. The single-batch experiment branches once from each common MaxHerding history. "
                "The sequential experiment uses each method's own labeled images from the common initial 100 onward.")
    st.markdown("**Broadcast JS without offset.** Keep the two original broadcast rules and use $\\omega=\\mathrm{JS}(p,q)/\\ln 2$ in herding. When every target has zero weight, use uniform coverage for that batch.")


HERD_METRICS = {"mlp": "Classifier (MLP)", "one_nn": "Cosine 1NN"}
NPC_METRICS = {"released_linear": "Classifier (released NPC)", "one_nn_all": "Cosine 1NN", "one_nn_kept": "AUM-kept cosine 1NN"}
RISK_METHODS = ["maxherding","uherding","js","risk_only","bootstrap","second","npc","weighted_npc","probcover"]
BROADCAST_METHODS = ["maxherding","uherding","js","broadcast_js","split_js","rank_broadcast","broadcast_only","risk_only"]
PAGES = ["All-label acquisition","Risk-only herding","Broadcast uncertainty","Published controls","Full-pool herding","Standalone acquisition",
         "Single-batch labeled images","5,000-image pilots","Error ranking"]
TITLES = {"Published controls":"NPC acquisition weights"}
METHOD_STYLES = {
    "MaxHerding": ("#808080", "dash", "square"),
    "maxherding":("#2563EB", "solid", "circle-open"), "uherding":("#AD5814", "dash", "circle-open"),
    "js":("#15836C", "dot", "circle"), "broadcast_js":("#15677A", "longdashdot", "star"),
    "npc":("#2563EB","solid","circle-open"), "weighted_npc":("#AD5814","dash","circle-open"),
    "probcover":("#15836C","dot","circle"), "npc_additive":("#A43671","dashdot","diamond"),
    "npc_risk_only":("#7651A1","solid","square"), "risk_only":("#A43671","dashdot","diamond"),
    "margin_bootstrap":("#B04346","longdash","star"),
    "backup_consensus":("#7651A1","solid","square"), "backup_plurality":("#A43671","dashdot","diamond"),
    "additive_herding":("#A43671","dashdot","diamond"), "additive_probcover":("#A43671","dashdot","diamond"),
    "split_js":("#7651A1","solid","square"), "bootstrap":("#567626","dash","triangle-up")
}
COLORS = ("#8C620B","#186E6B","#963164","#B04346","#567626","#8D5A2B","#7651A1")
for i, method in enumerate(NAMES):
    METHOD_STYLES.setdefault(method, (COLORS[i % len(COLORS)], ("solid","dot","dash")[i % 3], ("circle","diamond","square")[i % 3]))


def condition_name(code):
    if code == "cifar100n":
        return "CIFAR-100N · human"
    if code == "clean":
        return "Clean"
    for prefix, name in (("asym","Asymmetric"), ("sym","Symmetric")):
        if code.startswith(prefix) and code[len(prefix):].isdigit():
            return f"{name} {code[len(prefix):]}%"
    return code


def conditions_in(frame):
    order = ["clean", "cifar100n", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50"]
    available = list(frame.condition.unique())
    return [c for c in order if c in available] + [c for c in available if c not in order]


def full_herding_data():
    keys = ["condition","budget","method"]
    nearest = herding_data("one_nn")[keys + ["one_nn"]]
    neural = herding_data("mlp")[keys + ["mlp"]]
    return nearest.merge(neural, how="outer", on=keys, validate="one_to_one")


def comparison_chart(rows, metrics, methods, budgets, reference=None, fit_budget_axis=False, solid_lines=False, styles=None):
    # Use the JS comparison's subplot layout, method styles, legend and hover interaction.
    figure = make_subplots(rows=1, cols=len(metrics), shared_yaxes=True,
                           subplot_titles=list(metrics.values()) if reference is None else None)
    extent = []
    for column, metric in enumerate(metrics, 1):
        series = rows.pivot(index="budget", columns="method", values=metric).reindex(budgets)
        for method in methods:
            if method not in series:
                continue
            absolute = series[method]
            values = absolute if reference is None else (absolute - series[reference]).round(10)
            if values.isna().all():
                continue
            extent.extend(values.dropna())
            label = NAMES.get(method, method)
            color, dash, marker = (styles or METHOD_STYLES).get(method, ("#15677A", "solid", "circle"))
            zero = method == reference
            if zero:
                label += " (zero)"
                color, dash = (color if styles or method == "MaxHerding" else "#C98F00"), "dash"
            show_legend = not any(trace.legendgroup == method for trace in figure.data)
            figure.add_trace(go.Scatter(
                x=budgets, y=values, name=label, legendgroup=method, showlegend=show_legend,
                mode="lines" if zero else "lines+markers", connectgaps=False,
                line=dict(color=color, dash="solid" if solid_lines else dash, width=3 if zero else (2 if reference else 2.5)),
                marker=dict(symbol=marker, size=6), customdata=absolute,
                hovertemplate=("%{x:,} acquired · %{y:.2f}%" if reference is None else
                               "%{x:,} labels · %{y:+.2f} pp<br>Accuracy %{customdata:.2f}%")
                              + "<extra>" + label + "</extra>"), row=1, col=column)
    if reference is None:
        figure.update_xaxes(title_text="Acquired labels", range=[0,max(2050, max(budgets)+50)], dtick=500)
        if extent:
            figure.update_yaxes(range=[max(0,min(extent)-2), min(100,max(extent)+2)], ticksuffix="%")
        figure.update_yaxes(title_text="Test accuracy", row=1, col=1)
        figure.update_layout(height=450, margin=dict(l=35,r=12,t=38,b=80), hovermode="x",
                             legend=dict(orientation="h", x=0, y=-0.22))
    else:
        figure.update_xaxes(title_text="Acquired labels", tickformat=",d", nticks=11)
        figure.update_yaxes(title_text=f"Accuracy difference vs. {NAMES.get(reference,reference)} (pp)", zeroline=False)
        figure.update_layout(height=545 if len(methods)>10 else 445, margin=dict(l=40,r=12,t=12,b=85),
                             hovermode="closest", legend=dict(orientation="h",x=0,y=-0.23))
    if fit_budget_axis:
        ticks = [b for b in budgets if b % 200 == 0]
        figure.update_xaxes(range=[min(budgets)-15, max(budgets)+15], tickmode="array", tickvals=ticks)
    return figure


def candidate_progress(frame, methods, metrics):
    # A checkpoint is counted once when both native readouts have been exported.
    conditions = ["clean", "cifar100n", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50"]
    budgets = list(range(400, 2001, 100))
    planned = frame[frame.method.isin(methods) & frame.condition.isin(conditions) & frame.budget.isin(budgets)]
    verified = planned.dropna(subset=metrics).drop_duplicates(["method","condition","budget"])
    complete = verified.groupby(["method","condition"]).size().eq(len(budgets)).sum()
    runs = len(methods) * len(conditions)
    total = runs * len(budgets)
    st.progress(len(verified) / total, text=(
        f"{'Complete' if len(verified) == total else 'Incomplete'} · {complete} / {runs} candidate runs · "
        f"{len(verified):,} / {total:,} checkpoints at 400–2,000 labels"
    ))


def show_comparison(frame, metrics, view, default_reference, key, extra_scorecard=None, leading_scorecard=None, baseline_methods=None, featured_methods=(), reference_choices=None, fit_budget_axis=False, stacked=False, solid_lines=False, styles=None, default_condition="cifar100n", show_method_groups=True):
    metrics = {m:title for m,title in metrics.items() if m in frame and frame[m].notna().any()}
    if frame.empty or not metrics:
        st.info("Waiting for verified checkpoints.")
        return
    # Individual exports are one observation per method, condition and budget.
    frame = frame[["condition","budget","method",*metrics]].drop_duplicates()
    budgets = sorted(frame.budget.unique().tolist())
    conditions = conditions_in(frame)
    condition_index = conditions.index(default_condition) if default_condition in conditions else 0
    names = lambda m: NAMES.get(m,m)
    if view.startswith("Accuracy vs."):
        st.caption("The selected reference is the zero line. Each point compares the same label budget, annotation condition and evaluation.")
        if stacked:
            noise, ref = st.columns(2)
        else:
            noise, evaluation, ref = st.columns(3)
        condition = noise.selectbox("Noise condition",conditions,index=condition_index,format_func=condition_name,key=key+"_rel_condition")
        metric = next(iter(metrics)) if stacked else evaluation.selectbox("Evaluation",list(metrics),format_func=metrics.get,key=key+"_metric")
        data = frame[frame.condition.eq(condition)]
        available = list(data.loc[data[metric].notna(),"method"].unique())
        if not available:
            st.info("Waiting for verified checkpoints for this evaluation.")
            return
        options = [m for m in (reference_choices or available) if m in available]
        if not options:
            st.info("Waiting for a matched reference checkpoint.")
            return
        reference = ref.selectbox("Reference",options,index=options.index(default_reference) if default_reference in options else 0,
                                  format_func=names,key=key+"_reference")
        for metric in (metrics if stacked else [metric]):
            if stacked:
                st.subheader(metrics[metric])
            st.plotly_chart(comparison_chart(data,{metric:metrics[metric]},available,budgets,reference,fit_budget_axis,solid_lines,styles),
                            width="stretch",config={"displaylogo":False},key=key+"_relative_plot_"+metric)
        for metric in (metrics if stacked else [metric]):
            if stacked:
                st.caption(metrics[metric] + " · paired gains")
            scores = data.pivot(index="budget",columns="method",values=metric)
            gains = scores.sub(scores[reference],axis=0).rename(columns=names)
            st.dataframe(gains.round(2),width="stretch")
            with st.expander("Primary budget comparisons across noise conditions" + (" · " + metrics[metric] if stacked else "")):
                all_scores = frame[frame.budget.isin(PRIMARY)].pivot(index=["condition","budget"],columns="method",values=metric)
                if reference in all_scores:
                    paired = all_scores.sub(all_scores[reference],axis=0).drop(columns=reference)
                    primary = paired.stack().rename("Gain").reset_index()
                    counts = primary.groupby(["condition","method"]).Gain.agg(
                        **{"Mean gain (pp)":"mean","Budgets won":lambda x: x.round(8).gt(0).sum(),"Paired budgets":"count"}).reset_index()
                    counts["condition"] = counts.condition.map(condition_name)
                    counts["method"] = counts.method.map(names)
                    st.caption("Primary budgets are 400, 800, 1,200, 1,600 and 2,000. Each mean uses available pairs.")
                    st.dataframe(counts.round(2),width="stretch",hide_index=True)
        return
    curves, scorecard = st.tabs(["Learning curves", "Scorecard"])
    with scorecard:
        if leading_scorecard:
            leading_scorecard()
        budget = st.selectbox("Acquired labels for comparison",budgets,index=len(budgets)-1,
                              format_func=lambda b:f"{b:,}",key=key+"_budget")
        summary = frame.loc[frame.budget.eq(budget)].copy()
        summary["method"] = summary.method.map(names)
        summary["condition"] = summary.condition.map(condition_name)
        st.dataframe(summary[["condition","method",*metrics]].rename(columns={**metrics,"condition":"Noise condition","method":"Method"}),
                     hide_index=True,width="stretch",column_config={title:st.column_config.NumberColumn(format="%.2f%%") for title in metrics.values()})
        if extra_scorecard:
            extra_scorecard()
    with curves:
        noise, groups = st.columns(2)
        condition = noise.selectbox("Noise condition",conditions,index=condition_index,format_func=condition_name,key=key+"_condition")
        data = frame[frame.condition.eq(condition)]
        available = list(data.method.unique())
        methods = available
        if show_method_groups:
            references = [m for m in available if m in (baseline_methods or ("maxherding","uherding","js","broadcast_js","npc","weighted_npc","probcover","random"))]
            choices = {"All methods":available, "Candidates only":[m for m in available if m not in references],
                       "Baselines only":references}
            featured = {f"{names(m)} and references":[*references, m] for m in featured_methods if m in available}
            choices = {**featured, **choices}
            group = groups.selectbox("Methods to show",[g for g,items in choices.items() if items],key=key+"_methods")
            methods = choices[group]
        curve_metrics = metrics
        if "released_linear" in metrics:
            curve_metrics = {m:metrics[m] for m in ("released_linear", "one_nn_all")}
        panels = [{m: title} for m, title in curve_metrics.items()] if stacked else [curve_metrics]
        for panel in panels:
            st.plotly_chart(comparison_chart(data,panel,methods,budgets,fit_budget_axis=fit_budget_axis,solid_lines=solid_lines,styles=styles),
                            width="stretch",config={"displaylogo":False},key=key+"_accuracy_plot_"+next(iter(panel)))
        points = data[data.budget.eq(budget)].set_index("method").reindex(methods)[list(metrics)].rename(columns=metrics)
        points.index = points.index.map(names)
        points.index.name = "Method"
        points["Status"] = points.apply(lambda row:"Evaluated" if row.notna().all() else "Partial" if row.notna().any() else "Pending",axis=1)
        st.dataframe(points.reset_index(),hide_index=True,width="stretch",
                     column_config={title:st.column_config.NumberColumn(format="%.2f%%") for title in metrics.values()})


def show_study(kind):
    if kind == "All-label acquisition":
        all_label_page()
        return
    title = TITLES.get(kind,kind)
    st.title(f"CIFAR-100 · {title}")
    reference = "npc" if kind == "Published controls" else "broadcast_js" if kind == "Broadcast uncertainty" else "maxherding"
    relative = "Accuracy vs. " + NAMES[reference]
    extras = ["Replication"] if kind in ("Risk-only herding","Broadcast uncertainty") else ["Single-batch labeled images"] if kind == "Published controls" else []
    views = ["Error detection","Pseudocode"] if kind == "Error ranking" else ["Accuracy",relative,*extras,"Pseudocode"]
    view = st.segmented_control("View",views,default=views[0],key="omega_view_"+kind,selection_mode="single") or views[0]
    if kind in ("Risk-only herding","Broadcast uncertainty","Published controls"):
        if view == "Pseudocode":
            document = {"Risk-only herding":"RISK","Broadcast uncertainty":"BROADCAST","Published controls":"NPC"}[kind]
            st.markdown(Path(__file__).with_name(f"OMEGA_{document}_METHODS.md").read_text(encoding="utf-8"))
            return
        if kind == "Published controls":
            frame = measured_table("results/published.csv")
            st.caption("Released NPC acquisition and its additive and risk-only variants · 500-epoch classifier and cosine 1NN · 10,000 clean test images. ProbCover’s filtered evaluations are auxiliary.")
            if view == "Single-batch labeled images":
                selected = st.selectbox("Noise condition",conditions_in(frame),format_func=condition_name,key="npc_fork_noise")
                npc_forks(selected)
                return
            if view == "Accuracy":
                candidate_progress(frame, ["npc_additive","npc_risk_only"], list(NPC_METRICS))
            show_comparison(frame,NPC_METRICS,view,reference,kind,extra_scorecard=npc_summary)
            return
        if view == "Replication":
            if kind == "Risk-only herding":
                condition = st.selectbox("Noise condition",conditions_in(full_herding_data()), index=1, format_func=condition_name,key="risk_repl_noise")
                risk_replication(condition)
            else:
                broadcast_replication()
            return
        frame = full_herding_data()
        methods = RISK_METHODS if kind == "Risk-only herding" else BROADCAST_METHODS
        frame = frame[frame.method.isin(methods)]
        st.caption("Frozen CIFAR-100 BYOL features · same acquisition pool and stored annotations · neural classifier and cosine 1NN on the original clean test set.")
        if kind == "Broadcast uncertainty":
            mode = st.selectbox("Acquisition rule",["Herding weight","Standalone query"],key="broadcast_acquisition")
            if mode == "Standalone query":
                frame = pd.concat([frame.loc[frame.method.eq("maxherding"),["condition","method","budget","one_nn"]],
                                   pd.read_csv(DATA / "results/direct.csv")],ignore_index=True)
        if view == "Accuracy" and "mlp" in frame:
            candidate_progress(frame, ["split_js" if kind == "Broadcast uncertainty" else "risk_only"], list(HERD_METRICS))
        show_comparison(frame,HERD_METRICS,view,reference,kind)
        return
    if kind == "Error ranking":
        if view == "Pseudocode":
            pseudocode()
            return
        if view == "Error detection":
            graph, nearest, scale, geometry, audit = st.tabs(["Unqueried training pool", "Held-out 1NN errors", "Broadcast weights", "Geometric risk", "Labels vs AUM"])
            with graph:
                d = pd.read_csv(DATA / "results/ranking.csv")
                target = st.selectbox("Error to detect", d.target.unique())
                d = d[d.target == target]
                st.caption("Mean AUROC across fixed MaxHerding checkpoints. 0.5 is chance. Clean annotation error has no positive examples.")
                st.dataframe(d.pivot_table(index="condition", columns="score", values="auroc").rename(columns=NAMES).round(3))
                st.dataframe(d)
            with nearest:
                d = pd.read_csv(DATA / "weights/diagnostic.csv")
                st.caption("Each row uses the same 10,000 clean test images. The released Trust Score requires two labels per class. Sparse fallback rows have a separate name.")
                st.dataframe(d.pivot_table(index="condition", columns="score", values="error_auroc").round(3))
                st.dataframe(d)
            with scale:
                st.caption("A weight of 1 is MaxHerding. Overlap is the fraction of the acquired set or the next batch that matches MaxHerding.")
                st.dataframe(pd.read_csv(DATA / "disagreement/broadcast_scale.csv"))
            with geometry:
                st.caption("Uses the Gaussian probability of crossing the boundary between the closest and backup images to discount the bootstrap risk. Accuracy90 and accuracy80 measure retained accuracy after setting aside the most uncertain 10% or 20%.")
                st.dataframe(pd.read_csv(DATA / "geometric_risk/summary.csv"))
            with audit:
                st.caption("Each score ranks the same labeled NPC labels by suspicion of an annotation error. The graph predicts each image from the other four folds. AUM comes from Netta’s original fit. Higher AUROC and average precision are better.")
                files = list((DATA / "results").glob("aum_audit_*.csv"))
                if files:
                    audits = pd.concat(pd.read_csv(f) for f in files)
                    labels = {"aum":"Released AUM", "broadcast_js":"Broadcast JS", "assigned_mean":"Observed-class mean margin", "assigned_worst":"Observed-class worst margin"}
                    audits["score"] = audits.score.map(labels)
                    st.dataframe(audits.pivot_table(index=["condition", "budget"], columns="score", values=["auroc", "average_precision"]).round(3))
                else:
                    st.info("The paired human and symmetric 50% audits are queued after the corresponding NPC fits.")
        return
    if kind == "Full-pool herding":
        file = DATA / "results/accuracy.csv"
    elif kind == "Standalone acquisition":
        file = DATA / "results/direct.csv"
    elif kind == "Single-batch labeled images":
        file = DATA / "disagreement/forks_paired.csv"
    else:
        file = DATA / "gain/pilot_20261129.csv"
    if not file.is_file():
        st.info("This experiment has no exported measurements yet.")
        pseudocode()
        return
    if view == "Pseudocode":
        pseudocode()
        return
    frame = pd.read_csv(file)
    if kind == "5,000-image pilots":
        seed = st.selectbox("Acquisition pool seed", [20261129, 20261130, 20261201, 20261202, 20261203, 20261209, 20261210])
        if seed >= 20261202:
            study = "unit_risk" if seed <= 20261203 else "takeover"
            frame = pd.read_csv(DATA / f"{study}/replicate_{seed}.csv")
            st.caption("Fresh pool and synthetic noise draws, including 40%. The human annotations stay fixed across arms and seeds.")
        else:
            frame = pd.read_csv(DATA / f"gain/pilot_{seed}.csv")
            risk = pd.read_csv(DATA / f"unit_risk/pilot_{seed}.csv")
            mass = pd.read_csv(DATA / "weights/concentration.csv").rename(columns={"one_nn_percent": "one_nn"})
            kernel = pd.read_csv(DATA / f"kernel_variance/pilot_{seed}.csv")
            utility = pd.read_csv(DATA / f"class_utility/pilot_{seed}.csv")
            frame = pd.concat([frame, risk, mass[(mass.pool_seed == seed) & (mass.method == "concentration")],
                               kernel[kernel.method != "maxherding"], utility])
            takeover = DATA / f"takeover/pilot_{seed}.csv"
            if takeover.exists():
                frame = pd.concat([frame, pd.read_csv(takeover)])
            st.caption("Independent 5,000-image subsets of the eligible training pool. The three original pools use the same fixed synthetic noise draw.")
    elif kind == "Single-batch labeled images":
        frame = frame.rename(columns={"end": "budget", "after_accuracy": "one_nn"})
        st.caption("Each point shows accuracy after buying 100 additional labels from a shared MaxHerding history.")
    elif kind == "Full-pool herding":
        st.caption("One acquisition seed. Checkpoint selection uses the shared 5,000-image clean validation set. A blank cell means the paired metric is pending.")
        frame = full_herding_data()
        st.caption("Additional 1NN checkpoints use the sparse implementation. Its selected order reproduced all 76 archived validation batches. The exporter checks each overlapping native fit.")
    else:
        st.caption("Every method takes 20 successive batches of 100. Each completed accuracy uses all 10,000 clean test images and the method's own acquisition history.")
        references = measured_table("results/accuracy.csv")
        frame = pd.concat([references.loc[references.method.isin(["maxherding", "uherding"]), ["method","budget","condition","one_nn"]], frame])
    metrics = HERD_METRICS if kind == "Full-pool herding" else {"one_nn":"Cosine 1NN"}
    show_comparison(frame, metrics, view, "maxherding", kind)


def plain_probcover_data(extension=None):
    """Join readouts from the two all-observation ProbCover arms by exact history."""
    identity = ["condition", "method", "budget", "seed", "annotation_sha256", "membership_key"]
    policy = {"probcover", "additive_probcover"}
    native = DATA / "all_label/probcover_native.csv"
    cosine = DATA / "probcover_all/one_nn.csv"
    frames = []
    exports = [(native, ["mlp", "one_nn"], policy), (cosine, ["one_nn"], policy)]
    if extension == "repeat":
        study = DATA / "adaptive_coverage/repeat_probcover"
        repeat_methods = {"repeat_probcover", "fixed_repeat_probcover"}
        exports.extend([
            (study / "accuracy.csv", ["mlp", "one_nn"], repeat_methods), (study / "one_nn.csv", ["one_nn"], repeat_methods),
            (study / "corrected_accuracy.csv", ["mlp", "one_nn"], {"error_repeat_probcover"}),
            (study / "corrected_one_nn.csv", ["one_nn"], {"error_repeat_probcover"}),
        ])
    elif extension in ("ties","pc-gaussian"):
        folder,policy = ("probcover_ties",{"gaussian_tie_probcover"}) if extension=="ties" else (
            "probcover_gaussian_support",{"pc_per_pick_h","pc_frozen_h"})
        study = DATA / "adaptive_coverage" / folder
        exports.extend([(study / "accuracy.csv", ["mlp", "one_nn"], policy), (study / "one_nn.csv", ["one_nn"], policy)])
    for path, scores, expected in exports:
        if path.is_file():
            rows = pd.read_csv(path, usecols=identity + scores)
            if not rows.method.isin(expected).all() or not rows.seed.eq(0).all():
                raise ValueError("Unexpected method or seed in plain ProbCover results")
            if rows[identity + scores].isna().any().any() or rows.duplicated(["condition","budget","method"]).any():
                raise ValueError("Incomplete or duplicate plain ProbCover checkpoint")
            frames.append(rows.set_index(identity))
    if not frames:
        return pd.DataFrame(columns=identity + ["mlp", "one_nn"])
    results = frames[0]
    for additional in frames[1:]:
        shared = results.index.intersection(additional.index)
        if (results.loc[shared, "one_nn"] - additional.loc[shared, "one_nn"]).abs().gt(0.021).any():
            raise ValueError("Native and cosine replay disagree on the same ProbCover history")
        results = results.combine_first(additional)
    results = results.reset_index()
    if results.duplicated(["condition","budget","method"]).any() or results.groupby("condition").annotation_sha256.nunique().gt(1).any():
        raise ValueError("Different annotation or acquisition history in the matched ProbCover results")
    if results[results.budget.eq(100)].groupby("condition").membership_key.nunique().gt(1).any():
        raise ValueError("The plain ProbCover arms have different first labeled images")
    if "mlp" not in results:
        results["mlp"] = float("nan")
    return results


def additive_scorecard(data, candidates, references, key):
    if len(candidates) == 1:
        st.subheader("Additive weight vs. its references")
        candidate = candidates[0]
    else:
        st.subheader("Backup weight vs. its references")
        candidate = st.selectbox("Weight to compare", candidates, format_func=NAMES.get, key=key+"_candidate")
        references = [*references, *(c for c in candidates if c != candidate)]
        backup_decision(data, candidate)
    metric_col, range_col = st.columns(2)
    metrics = [m for m in HERD_METRICS if m in data and data[m].notna().any()]
    metric = metric_col.selectbox("Evaluation", metrics, format_func=HERD_METRICS.get, key=key+"_paired_metric")
    ranges = {"Every 100 labels from 400 to 2,000":range(400,2001,100), "Five primary budgets":PRIMARY}
    which = range_col.selectbox("Budgets in mean", list(ranges), key=key+"_paired_budgets")
    selected = data[data.budget.isin(ranges[which])].pivot(index=["condition","budget"], columns="method", values=metric)
    if candidate not in selected:
        st.info("Waiting for this acquisition weight’s verified checkpoints.")
        return
    deltas = selected[[r for r in references if r in selected]].rsub(selected[candidate], axis="index")
    comparisons = deltas.round(8).stack().rename("difference").reset_index()
    if comparisons.empty:
        st.info("Waiting for the candidate and reference at matching budgets.")
        return
    statistics = {"Mean gain (pp)": "mean", "Wins": lambda v: v.gt(0).sum(),
                  "Ties": lambda v: v.eq(0).sum(), "Pairs": "count"}
    comparisons["method"] = comparisons.method.map(NAMES)
    pooled = comparisons.groupby("method").difference.agg(**statistics).reset_index()
    st.caption("All annotation settings. Each measured budget and condition contributes one paired accuracy difference, selected weight minus reference. All pairs use seed 0 and the same 10,000 clean test targets.")
    st.dataframe(pooled.rename(columns={"method": "Reference"}).round(3), width="stretch", hide_index=True)
    summary = comparisons.groupby(["condition","method"]).difference.agg(**statistics).reset_index()
    summary["condition"] = summary.condition.map(condition_name)
    st.caption("By annotation setting")
    st.dataframe(summary.rename(columns={"condition":"Noise condition","method":"Reference"}).round(3), width="stretch", hide_index=True)


def backup_decision(data, candidate):
    with st.expander("Prespecified neural classifier comparison"):
        st.caption("Each cell gives mean gain in percentage points and strict wins over paired budgets from 400 to 2,000. A complete domain meets the screening criterion if the weight gains at least 0.50 points and wins more than half the pairs against each of the three references. Independent confirmation uses a fresh pool or annotation draw.")
        scores = data[data.budget.between(400, 2000)].pivot(index=["condition", "budget"], columns="method", values="mlp")
        refs = ["maxherding", "bootstrap", "uherding"]
        if candidate not in scores:
            st.info("Waiting for this weight's neural classifier checkpoints.")
            return
        domains = {
            "All settings": conditions_in(data), "Clean": ["clean"], "CIFAR-100N · human": ["cifar100n"],
            "Symmetric": [f"sym{rate}" for rate in (20,30,40,50)],
            "Asymmetric": [f"asym{rate}" for rate in (20,30,40,50)],
        }
        deltas = scores[refs].rsub(scores[candidate], axis="index").round(8)
        rows = []
        for domain, conditions in domains.items():
            paired = deltas.loc[deltas.index.get_level_values("condition").isin(conditions)].dropna()
            wins = paired.gt(0).sum()
            means = paired.mean()
            complete = len(paired) == 17 * len(conditions)
            success = (means.ge(0.50 - 1e-10) & wins.gt(len(paired) / 2)).all()
            row = {"Domain": domain, "Pairs": f"{len(paired)} / {17 * len(conditions)}"}
            for ref in refs:
                row[NAMES[ref]] = f"{means[ref]:+.2f} · {wins[ref]} wins" if len(paired) else "Pending"
            row["Result"] = ("Meets criterion" if success else "Below criterion") if complete else "Pending"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def backup_replication():
    with st.expander("Small-pool replication · cosine 1NN"):
        path = DATA / "backup_consensus/replication/paired.csv"
        if not path.is_file():
            st.info("Waiting for verified small-pool pairs.")
            return
        st.caption("Two fresh 5,000-image pools share 531 images. Within each pool, methods share the first 100 labeled images, the annotation draw and the 10,000 clean test targets. Synthetic draws differ across pools. CIFAR-100N uses the fixed human labels.")
        first, second = st.columns(2)
        candidate = first.selectbox("Replicated weight", ["backup_consensus", "backup_plurality"],
                                    format_func=NAMES.get, key="small_backup_weight")
        reference = second.selectbox("Replication reference", ["bootstrap", "maxherding"],
                                     format_func=NAMES.get, key="small_backup_reference")
        frame = pd.read_csv(path)
        gain = f"{candidate}_vs_{reference}_pp"
        rows = frame.loc[frame.budget.between(400, 2000), ["pool_seed", "condition", "budget", gain]].copy()
        rows = rows.rename(columns={gain: "Gain (pp)"})
        stats = {"Mean gain (pp)": "mean", "Wins": lambda v: v.gt(0).sum(),
                 "Ties": lambda v: v.eq(0).sum(), "Pairs": "count"}
        pooled = rows.assign(Pool="Both pools")
        separate = rows.assign(Pool=rows.pool_seed.astype(str))
        st.dataframe(pd.concat([pooled, separate]).groupby("Pool", sort=False)["Gain (pp)"].agg(**stats)
                     .round(3).reset_index(), hide_index=True, width="stretch")
        split = separate.groupby(["condition", "Pool"])["Gain (pp)"].agg(**stats).reset_index()
        split["condition"] = split.condition.map(condition_name)
        st.dataframe(split.rename(columns={"condition":"Noise condition"}).round(3), hide_index=True, width="stretch")
        st.caption("Each pair uses the same pool, annotation condition and budget. The tables cover 400–2,000 labels in steps of 100. The export includes each original budget and all four accuracies.")
        st.download_button("Download small-pool paired results", path.read_bytes(), "small_pool_1nn_paired.csv", "text/csv")


    scale = DATA / "backup_consensus/scale/summary.csv"
    if scale.is_file():
        with st.expander("Does agreement change the bonus size or the target priorities?"):
            st.caption("Mechanism check on the same two 5,000-image pools. Each arm freezes its weights for one batch and follows its own labeling history afterward.")
            st.markdown("On clean labels the consensus gain over the original additive rule was +1.177 points for cosine 1NN. Shrinking the original bonus to the consensus mean gained +0.577. Applying consensus priorities at that smaller scale added +0.600. Restoring the consensus bonus to the original mean scored −0.304 against the original rule.")
            frame = pd.read_csv(scale)
            domain = st.selectbox("Mechanism check domain", list(frame.domain.unique()), key="backup_scale_domain",
                                  format_func=lambda d: {"all":"All settings", "symmetric":"Symmetric", "asymmetric":"Asymmetric"}.get(d, condition_name(d)))
            names = {**NAMES, "bootstrap_small":"Original bonus at consensus scale", "consensus_restored":"Consensus at original bonus scale"}
            rows = frame[frame.domain.eq(domain)].drop(columns="domain").copy()
            rows["candidate"] = rows.candidate.map(names)
            rows["reference"] = rows.reference.map(names)
            st.dataframe(rows.rename(columns={"seed":"Pool", "candidate":"Weight", "reference":"Reference", "pairs":"Pairs",
                                              "gain_pp":"Mean gain (pp)", "wins":"Wins", "ties":"Ties"}).round(3),
                         hide_index=True, width="stretch")
    pilot = DATA / "replacement_probability/summary.csv"
    if pilot.is_file():
        with st.expander("Other geometric ablation · 5,000-image pools"):
            st.markdown(r"For target $j$, count the unlabeled candidates closer than the nearest labeled image, $r_j$. Use either $\omega_j=r_j$ or $\omega_j=r_j(1+u_j)$ in the same MaxHerding score. Both candidates fell short of the screening criterion in the two cosine 1NN pilots.")
            data = pd.read_csv(pilot)
            domain = st.selectbox("Pilot domain", list(data.domain.unique()), key="replacement_domain",
                                  format_func=lambda d: {"all":"All settings", "symmetric":"Symmetric", "asymmetric":"Asymmetric"}.get(d, condition_name(d)))
            rows = data[data.domain.eq(domain)].drop(columns="domain").copy()
            rows["candidate"] = rows.candidate.map({"replacement":"Replacement count", "replacement_additive":"Replacement count × (1 + u)"})
            rows["reference"] = rows.reference.map(NAMES)
            st.dataframe(rows.rename(columns={"seed":"Pool", "candidate":"Weight", "reference":"Reference",
                                              "pairs":"Pairs", "gain_pp":"Mean gain (pp)", "wins":"Wins", "ties":"Ties"}).round(3),
                         hide_index=True, width="stretch")

    large = DATA / "backup_consensus/large_replication/paired.csv"
    if large.is_file():
        with st.expander("40,000-image pool replication · clean and CIFAR-100N · cosine 1NN"):
            st.caption("Compare the same-alternative consensus weight on two additional 40,000-image pools. Tables cover each paired budget from 400 to 2,000 labels. Both pools share the original test images and overlap in their training images.")
            differences = {"maxherding":"vs_maxherding_pp", "bootstrap":"vs_bootstrap_pp", "risk_only":"vs_risk_only_pp"}
            reference = st.selectbox("40,000-image pool reference", list(differences), format_func=NAMES.get, key="large_backup_reference")
            frame = pd.read_csv(large)
            rows = frame[frame.budget.between(400,2000)].groupby(["condition","seed"])[differences[reference]].agg(
                **{"Mean gain (pp)":"mean", "Wins":lambda v:v.gt(0).sum(), "Ties":lambda v:v.eq(0).sum(), "Pairs":"count"}
            ).reset_index()
            rows["condition"] = rows.condition.map(condition_name)
            st.dataframe(rows.rename(columns={"condition":"Noise condition", "seed":"Pool"}).round(3), hide_index=True, width="stretch")
            st.download_button("Download 40,000-image pool paired results", large.read_bytes(), "large_pool_1nn_paired.csv", "text/csv")

    backup_validation()
    conditional_margin_forks()


def backup_validation():
    path = DATA / "backup_consensus/asym40_validation/accuracy.csv"
    if not path.is_file():
        return
    with st.expander("45,000-image asymmetric 40% validation · fresh noise draws"):
        st.caption("The margin × instability weight follows a separate acquisition trajectory on each new draw. The same seed, noise vector, pool and clean test set are shared within each comparison. The original fixed human annotations appear once as a reused control.")
        metric = st.selectbox("Validation readout", list(HERD_METRICS), format_func=HERD_METRICS.get, key="asym40_validation_metric")
        frame = pd.read_csv(path, dtype={"noise_draw":"str"})
        name = "margin_bootstrap"
        refs = ["maxherding","bootstrap","uherding","js"]
        rows = []
        for (condition, draw), group in frame[frame.budget.between(400,2000)].groupby(["condition","noise_draw"]):
            if group.annotation_sha256.nunique() != 1 or not group.seed.eq(0).all():
                raise ValueError("Different annotations or evaluation seeds in an asymmetric 40% validation pair")
            table = group.pivot(index="budget", columns="method", values=metric)
            if name not in table:
                continue
            for ref in refs:
                if ref in table:
                    delta = (table[name] - table[ref]).dropna().round(8)
                    if not delta.empty:
                        rows.append({"Draw":str(draw), "Condition":condition_name(condition), "Reference":NAMES[ref],
                                     "Mean gain (pp)":delta.mean(), "Wins":int(delta.gt(0).sum()),
                                     "Ties":int(delta.eq(0).sum()), "Pairs":len(delta)})
        if rows:
            st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
        else:
            st.info("Waiting for matching budgets on the fresh draws.")
        st.caption("The neural classifier criterion requires more than +0.50 points and at least 9 wins in 17 budgets against each of MaxHerding, U-Herding and the original additive weight on both new draws. Base JS provides an additional reference.")
        st.download_button("Download full validation results", path.read_bytes(), "fresh_asymmetric40_accuracy.csv", "text/csv")


def conditional_margin_forks():
    path = DATA / "conditional_margin/pairs.csv"
    if not path.is_file():
        return
    with st.expander("U-Herding conditioned on the top two classes · final-batch intervention"):
        st.markdown(r"Rank the calibrated class probabilities $p_1\ge p_2\ge\cdots$. Original U-Herding uses $v=1-(p_1-p_2)$. The alternative uses $v_2=2p_2/(p_1+p_2)$, the same uncertainty after conditioning on the top two classes.")
        st.caption("For each budget, start from the archived U-Herding history at 100 fewer labels. Both arms use its fitted acquisition classifier and temperature. Only the final 100 labeled images can change. The 400, 800, 1,200 and 2,000-label interventions are evaluated separately.")
        metric = st.selectbox("Intervention readout", list(HERD_METRICS), format_func=HERD_METRICS.get, key="conditional_margin_fork_metric")
        metric = "1nn" if metric == "one_nn" else metric
        data = pd.read_csv(path)
        data["Gain (pp)"] = (data["candidate_"+metric] - data["u_"+metric]).round(8)
        rows = pd.concat([data.assign(condition="All settings"), data])
        summary = rows.groupby("condition", sort=False)["Gain (pp)"].agg(**{
            "Mean gain (pp)":"mean", "Wins":lambda v:v.gt(0).sum(), "Ties":lambda v:v.eq(0).sum(), "Pairs":"count"
        }).reset_index()
        summary["condition"] = summary.condition.map(condition_name)
        st.dataframe(summary.rename(columns={"condition":"Noise condition"}).round(3), width="stretch", hide_index=True)
        st.download_button("Download all final-batch interventions", path.read_bytes(), "conditional_margin_paired.csv", "text/csv")


def matched_herding_data(references, study, files):
    native = measured_table("results/accuracy.csv")
    baseline = native[native.method.isin(references)].copy()
    runs = []
    for filename, arms in files.items():
        path = DATA / study / filename
        if path.is_file():
            table = pd.read_csv(path, usecols=baseline.columns.tolist())
            if not table.method.isin(arms).all():
                raise ValueError(f"Unexpected method in {filename}")
            runs.append(table)
    if not runs:
        return baseline
    rows = pd.concat(runs, ignore_index=True)
    if (not rows.seed.eq(0).all()
            or rows.isna().any().any() or rows.duplicated(["condition","method","budget"]).any()):
        raise ValueError("Unexpected method, seed or incomplete herding checkpoint")
    pair = ["condition", "budget", "seed", "annotation_sha256"]
    matched = rows.merge(baseline[baseline.method.eq("maxherding")][pair], on=pair, validate="many_to_one")
    if len(matched) != len(rows):
        raise ValueError("A herding checkpoint has no matching MaxHerding reference")
    combined = pd.concat([baseline, rows], ignore_index=True)
    if combined[combined.budget.eq(100)].groupby("condition").membership_key.nunique().gt(1).any():
        raise ValueError("Matched herding arms have different first labeled images")
    return combined


def probcover_support_page(view):
    folder = DATA / "adaptive_coverage/probcover_gaussian_support"
    moving, frozen, paper = "pc_per_pick_h","pc_frozen_h","probcover"
    if view=="Pseudocode":
        st.markdown(Path(__file__).with_name("ALL_LABEL_PC_GAUSSIAN.md").read_text(encoding="utf-8"))
        return
    rows = plain_probcover_data("pc-gaussian")
    rows = rows[rows.method.isin([moving,frozen,paper])]
    measured = rows[rows.method.isin([moving,frozen])]
    st.caption(f"{measured.mlp.count()} / 100 planned new neural checkpoints · {measured.one_nn.count()} / 400 planned new 1NN checkpoints. All three selectors buy the same released ProbCover first 100.")
    def scorecard():
        st.subheader("Gaussian gain after the original ProbCover start")
        st.caption("Per-choice H against published ProbCover tests the selection score. Per-choice H against frozen H tests when votes refresh. The native criterion is a mean gain of at least 0.50 pp and at least four wins in five budgets per condition.")
        m = st.selectbox("ProbCover-start scorecard readout",list(HERD_METRICS),format_func=HERD_METRICS.get,key="pc_start_metric")
        budgets = PRIMARY if m=="mlp" else range(400,2001,100)
        wide = rows[rows.budget.isin(budgets)].pivot(index=["condition","budget"],columns="method",values=m).reindex(columns=[moving,frozen,paper])
        stats,passed = [], {paper:set(),frozen:set()}
        for c in conditions_in(rows):
            g=wide.loc[c]
            row={"Condition":condition_name(c)}
            for arm,ref,label in [(moving,paper,"Per-choice − paper"),(moving,frozen,"Per-choice − frozen"),(frozen,paper,"Frozen − paper")]:
                d=(g[arm]-g[ref]).dropna().round(7)
                row[label]=f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                if m=="mlp" and arm==moving and len(d)==5 and d.mean()>=.5-1e-8 and d.gt(0).sum()>=4:
                    passed[ref].add(c)
            stats.append(row)
        st.dataframe(pd.DataFrame(stats),hide_index=True,width="stretch")
        if m=="mlp" and wide[[moving,frozen]].notna().all().all():
            for ref in (paper,frozen):
                d=(wide[moving]-wide[ref]).round(7)
                zones=[]
                for name,cs in [("symmetric",[f"sym{v}" for v in (20,30,40,50)]),("asymmetric",[f"asym{v}" for v in (20,30,40,50)]),("broad",conditions_in(rows))]:
                    scores=d[d.index.get_level_values("condition").isin(cs)]
                    qualify = len(set(cs)&passed[ref])>=(6 if name=="broad" else 3) and scores.mean()>=.5-1e-8 and scores.gt(0).sum()>len(scores)/2
                    if qualify:
                        zones.append(name)
                st.caption(f"Per-choice H vs {NAMES[ref]} qualified in {len(passed[ref])}/10 individual conditions. Family or broad criteria met: "+(", ".join(zones) if zones else "none")+".")
        paired = folder/"paired.csv"
        if paired.is_file():
            with st.expander("Starting batch and contextual herding comparisons"):
                st.caption("Compare per-choice and frozen H to their matching MaxHerding-start versions to isolate the first 100 labeled images. Max, lab U and 1+u provide additional acquisition references.")
                p=pd.read_csv(paired)
                p=p[p.metric.eq(m)&p.budget.isin(budgets)]
                candidate=st.selectbox("ProbCover-start arm",[moving,frozen],format_func=NAMES.get,key="pc_start_context_candidate")
                targets=["per_pick_uncovered_support" if candidate==moving else "uncovered_support","maxherding","uherding","bootstrap"]
                reference=st.selectbox("Starting-batch or contextual reference",targets,format_func=NAMES.get,key="pc_start_context_ref")
                deltas=p[p.method.eq(candidate)&p.reference.eq(reference)].groupby("condition").difference_pp.agg(mean="mean",wins=lambda s:s.round(7).gt(0).sum(),n="size").reset_index()
                deltas["condition"]=deltas.condition.map(condition_name)
                st.dataframe(deltas.rename(columns={"condition":"Condition","mean":"Mean gain (pp)","wins":"Wins","n":"Budgets"}).round(3),hide_index=True,width="stretch")
                st.download_button("Download all original and matched comparisons",paired.read_bytes(),"pc_start_pairs.csv","text/csv")
    show_comparison(rows,HERD_METRICS,view,paper,"pc_gaussian",leading_scorecard=scorecard,
                    baseline_methods=[paper,frozen],featured_methods=[moving],reference_choices=[paper,frozen])


def released_weight_page(view):
    """Compare three weights inside the authors' sampled, adaptive-bandwidth selector."""
    folder = DATA / "adaptive_coverage/published_uherding"
    margin, unit, support = "released_uherding_byol", "released_uherding_unit", "released_uherding_support"
    if view == "Pseudocode":
        st.markdown(Path(__file__).with_name("ALL_LABEL_RELEASED_U.md").read_text(encoding="utf-8"))
        return
    reference = pd.read_csv(folder / "accuracy.csv")
    keys = ["condition","method","budget","seed"]
    arms = []
    for filename in ("accuracy.csv","one_nn.csv"):
        path = folder / "weight_only" / filename
        if not path.is_file():
            continue
        part = pd.read_csv(path)
        if part.duplicated(keys).any() or not part.method.isin([unit,support]).all():
            raise ValueError("Unexpected row in the released U weight study")
        arms.append(part)
    frame = reference
    if arms:
        merged = pd.concat(arms,ignore_index=True)
        grouping = merged.groupby(keys)
        if grouping[["membership_key","annotation_sha256","one_nn"]].nunique().gt(1).any().any():
            raise ValueError("The native-head and nearest-neighbor exports disagree")
        new = grouping.first().reset_index()
        match = ["condition","budget","seed","annotation_sha256"]
        if len(new.merge(reference[match],on=match,validate="many_to_one")) != len(new):
            raise ValueError("A released U variant lacks a matching paper reference")
        frame = pd.concat([reference,new],ignore_index=True)
        if frame.loc[frame.budget.eq(100)].groupby("condition").membership_key.nunique().gt(1).any():
            raise ValueError("The released U variants acquired different first batches")
    measured = frame[frame.method.isin([support,unit])]
    screen = measured.budget.isin(PRIMARY)
    extra = measured.loc[~screen,"mlp"].count()
    extra_text = f" · {extra} additional neural checkpoints" if extra else ""
    st.caption(f"Authors’ selector on BYOL · {measured.loc[screen,'mlp'].count()} / 100 planned new neural checkpoints{extra_text} · {measured.one_nn.count()} / 400 planned new 1NN checkpoints. The original margin arm has {len(reference)} archived checkpoints.")
    if measured.empty:
        st.info("The new support and unit arms are pending. Original U-Herding accuracy and the three algorithms are available.")

    def scorecard():
        st.subheader("Uncovered support inside released U-Herding")
        st.caption("A native setting qualifies when H gains at least 0.50 percentage points and wins at least four of five budgets against each control. The five budgets range from 400 to 2,000. Human annotations are evaluated separately.")
        neural = frame[frame.budget.isin(PRIMARY)].pivot(index=["condition","budget"],columns="method",values="mlp").reindex(columns=[support,unit,margin])
        rows, qualifying = [], set()
        for condition in conditions_in(reference):
            group = neural.loc[condition]
            row = {"Condition":condition_name(condition)}
            passes = []
            for method,ref,name in [(support,margin,"H − original margin"),(support,unit,"H − matched unit"),(unit,margin,"Unit − original margin")]:
                d = (group[method]-group[ref]).dropna().round(8)
                row[name] = f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                if method == support:
                    passes.append(None if len(d)!=len(PRIMARY) else bool(d.mean()>=.5-1e-10 and d.gt(0).sum()>=4))
            row["H vs both controls"] = "Pending" if None in passes else "Meets criterion" if all(passes) else "Below criterion"
            if row["H vs both controls"] == "Meets criterion":
                qualifying.add(condition)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
        totals=[]
        for ref in (margin,unit):
            gains=(neural[support]-neural[ref]).dropna().round(7)
            groups=gains.groupby(level="condition")
            complete=groups.size().eq(5)
            if len(gains):
                passed=groups.mean().ge(.5-1e-10)&gains.gt(0).groupby(level="condition").sum().ge(4)&complete
                totals.append(f"{NAMES[ref]} {gains.mean():+.2f} pp ({gains.gt(0).sum()}/{len(gains)} budget wins; {int(passed.sum())}/{int(complete.sum())} complete conditions meet the criterion)")
        if totals:
            st.caption("Native H gain over "+ " · ".join(totals)+".")
        intervals=folder/"weight_only/test_intervals.csv"
        if intervals.is_file():
            ci=pd.read_csv(intervals).query("window=='five' and condition=='all_ten' and metric=='mlp' and method==@support").set_index("reference")
            labels={margin:"original margin",unit:"matched unit"}
            estimates=[f"{ci.at[r,'mean_pp']:+.2f} [{ci.at[r,'lower_95_pp']:.2f}, {ci.at[r,'upper_95_pp']:.2f}] pp vs {labels[r]}" for r in (margin,unit) if r in ci.index]
            st.caption("Paired 95% test-image intervals across ten conditions: "+ " · ".join(estimates)+". These intervals condition on the original labeled images, annotation draws and fitted models.")
        sym = {f"sym{k}" for k in (20,30,40,50)}
        asym = {f"asym{k}" for k in (20,30,40,50)}
        promoted = [name for name, ok in [("all symmetric rates",sym<=qualifying),("all asymmetric rates",asym<=qualifying),
                    ("clean plus six synthetic rates","clean" in qualifying and len(qualifying & (sym|asym))>=6)] if ok]
        if any(r["H vs both controls"]=="Pending" for r in rows):
            st.caption("The full native screen will establish whether any noise family qualifies for all 17 neural budgets.")
        elif promoted:
            st.caption("Qualified for 17-budget native evaluation: "+", ".join(promoted)+".")
        else:
            st.caption("The five-budget screen is complete. No broad or whole-family criterion qualified for the 17-budget native evaluation.")
        if extra:
            with st.expander("Native follow-up · all 17 budgets",expanded=True):
                full=frame[frame.budget.between(400,2000)].pivot(index=["condition","budget"],columns="method",values="mlp").reindex(columns=[support,unit,margin])
                mode=st.selectbox("Native budget window",["All 17 budgets","12 new intermediate budgets","Five original screening budgets"],key="release_full_window")
                n,minimum=17,14
                b=full.index.get_level_values("budget")
                if mode.startswith("12"):
                    full=full[~b.isin(PRIMARY)]
                    n,minimum=12,10
                elif mode.startswith("Five"):
                    full=full[b.isin(PRIMARY)]
                    n,minimum=5,4
                output=[]
                for condition,g in full.groupby(level="condition"):
                    row={"Condition":condition_name(condition)}
                    outcome=[]
                    for ref in (margin,unit):
                        gains=(g[support]-g[ref]).dropna().round(7)
                        row[NAMES[ref]]=f"{gains.mean():+.2f} pp · {gains.gt(0).sum()}W / {len(gains)}" if len(gains) else "Pending"
                        outcome.append(None if len(gains)!=n else gains.mean()>=.5-1e-8 and gains.gt(0).sum()>=minimum)
                    row[f"Both ≥0.50 pp and ≥{minimum}/{n} wins"]="Pending" if None in outcome else "Meets criterion" if all(outcome) else "Below criterion"
                    output.append(row)
                st.dataframe(pd.DataFrame(output),hide_index=True,width="stretch")
                st.caption("The 17-budget window includes every 100 labels from 400 through 2,000. The five-budget screen above remains fixed.")
        if measured.empty:
            return
        fresh_dir=folder/"weight_only/confirmation"
        if any((fresh_dir/name).is_file() for name in ("one_nn.csv","accuracy.csv")):
            with st.expander("Independent evaluation inside released U-Herding",expanded=True):
                st.caption("These arms share the published selector, its first 100, BYOL features and adaptive bandwidth. The primary analysis regenerates H and matched-unit labeled images on two new asymmetric 40% draws and scores each 17-budget curve. The five-budget study varies the evaluation head for clean, fixed human and asymmetric 40%.")
                readout=st.selectbox("Fresh released U readout",list(HERD_METRICS),format_func=HERD_METRICS.get,key="released_fresh_metric")
                suffix="accuracy.csv" if readout=="mlp" else "one_nn.csv"
                points=fresh_dir/suffix
                if not points.is_file():
                    st.info("Waiting for verified fresh checkpoints for this readout.")
                else:
                    arms=pd.read_csv(points,dtype={"noise_draw":str})
                    baseline=pd.read_csv(folder/"confirmation"/suffix,dtype={"noise_draw":str})
                    for cohort in (arms,baseline):
                        cohort["noise_draw"]=cohort.noise_draw.fillna("fixed")
                    keys=["scope","replicate","seed","condition","budget","annotation_sha256","noise_draw"]
                    check=arms.merge(baseline[keys],on=keys,validate="many_to_one")
                    if len(check)!=len(arms):
                        raise ValueError("Fresh released U comparison has an unmatched head or annotation draw")
                    combined=pd.concat([arms,baseline],ignore_index=True)
                    cold=combined[combined.budget.eq(100)]
                    if cold.groupby(["scope","replicate","condition"]).membership_key.nunique().gt(1).any():
                        raise ValueError("Fresh released U arms acquired different first batches")
                    wide=combined[combined.budget.ge(400)].pivot(index=keys,columns="method",values=readout).reindex(columns=[support,unit,margin])
                    results=[]
                    for (scope,fold,c),g in wide.groupby(level=["scope","replicate","condition"]):
                        row={"Study":"17 budgets · fresh draw" if scope=="primary" else "5 budgets · head seeds","Fold":fold,"Condition":condition_name(c)}
                        gate=[]
                        for arm,ref,label in ((support,margin,"H − paper margin"),(support,unit,"H − matched unit"),(unit,margin,"Unit − margin")):
                            d=(g[arm]-g[ref]).dropna().round(7)
                            row[label]=f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                            if arm==support:
                                gate.append(None if len(d)!=(17 if scope=="primary" else 5) else d.mean()>=.5-1e-8 and d.gt(0).sum()>=(14 if scope=="primary" else 4))
                        row["H vs both controls"]="Pending" if None in gate else "Meets criterion" if all(gate) else "Below criterion"
                        results.append(row)
                    table=pd.DataFrame(results)
                    st.dataframe(table,hide_index=True,width="stretch")
                    study=st.selectbox("Fresh released U budget series",list(wide.groupby(level=["scope","replicate","condition"]).groups),
                        format_func=lambda k:f"{'17 budgets' if k[0]=='primary' else '5 budgets'} · Fold {k[1]} · {condition_name(k[2])}",key="released_fresh_series")
                    selected=wide.xs(study,level=("scope","replicate","condition")).reset_index().sort_values("budget")
                    st.dataframe(selected[["budget",support,unit,margin]].rename(columns={"budget":"Labels",**NAMES}).round(3),hide_index=True,width="stretch")
                    st.caption("A native condition confirms when H gains at least 0.50 pp over both controls and wins at least 14/17 or 4/5 against each, on both folds. Repeated clean and human heads each use a single annotation vector.")
        family_dir=folder/"weight_only/asymmetric_rates"
        family_pairs=family_dir/"paired_summary.csv"
        if family_pairs.is_file():
            with st.expander("Released U-Herding · asymmetric 20–50% replication",expanded=True):
                st.caption("Five matched budgets at two evaluation seeds and independent synthetic draws. Asymmetric 20%, 30% and 50% are newly acquired. The five-budget asymmetric 40%, clean and fixed human controls reuse the matching independent cohort. The 17-budget asymmetric 40% curves have their own analysis above.")
                readout=st.selectbox("Asymmetric family readout",list(HERD_METRICS),format_func=HERD_METRICS.get,key="released_rates_metric")
                rates=pd.read_csv(family_pairs).query("metric==@readout").copy()
                if rates.empty:
                    st.info("Waiting for matched results for this readout.")
                else:
                    rates["Contrast"]=[f"{a} − {b}" for a,b in zip(rates.method.map({support:"H",unit:"Unit"}),rates.reference.map({margin:"original margin",unit:"matched unit"}))]
                    rates["Gain and strict wins"]=[f"{a:+.2f} pp · {w}W / {n}" for a,w,n in zip(rates.gain_pp,rates.wins,rates.budgets)]
                    f="fold" if "fold" in rates else "replicate"
                    table=rates.pivot(index=["condition",f],columns="Contrast",values="Gain and strict wins")
                    if "simultaneous_wins" in rates:
                        table["Joint wins vs both controls"]=rates[rates.method.eq(support)].groupby(["condition",f]).simultaneous_wins.first()
                    table=table.reset_index()
                    if readout=="mlp":
                        selected=[f"asym{i}" for i in (20,30,40,50)]
                        decision=family_dir/"decisions.csv"
                        if decision.is_file():
                            certified=pd.read_csv(decision).query("metric=='mlp' and tests==4 and condition in @selected")
                            if not certified.empty:
                                wins=certified[certified.passes_both_refs_both_folds]
                                detail=", ".join(condition_name(c) for c in wins.condition) or "none"
                                st.markdown(f"**{len(wins)}/4 asymmetric rates confirm on both folds** ({len(certified)}/4 with verified native decisions). Qualifying rates: {detail}.")
                            else:
                                st.caption("No complete two-fold native decisions are available yet.")
                    table["condition"]=table.condition.map(condition_name)
                    st.dataframe(table.rename(columns={"condition":"Condition",f:"Fold"}),hide_index=True,width="stretch")
                    raw=family_dir/"paired_cells.csv"
                    if raw.is_file():
                        st.download_button("Download asymmetric family budget pairs",raw.read_bytes(),"released_u_asymmetric_family.csv","text/csv")
        with st.expander("Released U-Herding · secondary cosine 1NN",expanded=True):
            cos=frame[frame.budget.between(400,2000)].pivot(index=["condition","budget"],columns="method",values="one_nn").reindex(columns=[support,unit,margin])
            summaries = []
            domains = {"All ten settings":cos,**{condition_name(c):g for c,g in cos.groupby(level="condition")}}
            for name,g in domains.items():
                row={"Condition":name}
                for ref in (margin,unit):
                    diff=(g[support]-g[ref]).dropna().round(7)
                    row[NAMES[ref]]=f"{diff.mean():+.3f} pp · {diff.gt(0).sum()}W / {len(diff)}" if len(diff) else "Pending"
                summaries.append(row)
            st.dataframe(pd.DataFrame(summaries),hide_index=True,width="stretch")
            st.caption("Each cell compares H with one released-selector control. Cosine 1NN evaluates the same labeled images at 400–2,000 labels. The native classifier decides whether the experiment advances.")
            file=folder/"weight_only/noise_draws/draw_probabilities.csv"
            if file.is_file() and st.checkbox("Show annotation-draw sensitivity for H vs matched unit",key="released_u_noise_draws"):
                draws=pd.read_csv(file)
                if not draws.method.eq(support).all() or not draws.reference.eq(unit).all() or draws.condition.duplicated().any():
                    raise ValueError("Unexpected release H vs matched unit noise-draw analysis")
                synthetic=draws[draws.condition.str.startswith(("sym","asym"))].copy()
                if not synthetic.draws.eq(4096).all():
                    raise ValueError("Wrong number of synthetic annotation draws")
                synthetic["Chance of passing (%)"]=100*synthetic.prob_pass
                synthetic["condition"]=synthetic.condition.map(condition_name)
                labels={"condition":"Synthetic noise","original_pp":"Original-draw gain (pp)","exact_mean_pp":"Expected gain (pp)","low_05":"5th percentile (pp)","high_95":"95th percentile (pp)","Chance of passing (%)":"Chance of passing (%)"}
                st.dataframe(synthetic[list(labels)].rename(columns=labels).round(3),hide_index=True,width="stretch")
                fixed=draws[draws.condition.isin(["clean","cifar100n"])]
                if not fixed.empty:
                    st.caption("Fixed-label gains: "+", ".join(f"{condition_name(r.condition)} {r.original_pp:+.2f} pp" for r in fixed.itertuples())+".")
                st.caption("Both arms have geometry-only labeling orders. At each synthetic rate, evaluate the same 4,096 training-label draws on both orders. Passing requires a mean gain of ≥0.50 pp and ≥14 of 17 wins. This probability is conditional on these labeled images, this test set and the specified noise model.")
                observed=file.with_name("draw_observed.csv")
                if observed.is_file():
                    st.download_button("Download 170 original-draw budget differences",observed.read_bytes(),"released_u_original_draws.csv","text/csv")
        with st.expander("Context with MaxHerding, lab U, 1+u, NPC and ProbCover"):
            st.caption("These selectors buy their own first batches. Each pair uses the same budget, BYOL bank, head seed, annotation vector and test images. The NPC columns use the original acquisitions with the common all-label evaluator.")
            left,right = st.columns(2)
            c = left.selectbox("Context condition",conditions_in(reference),format_func=condition_name,key="released_u_context_c")
            metric = right.selectbox("Context evaluation",list(HERD_METRICS),format_func=HERD_METRICS.get,key="released_u_context_m")
            orig_context=folder/"weight_only/context_summary.csv"
            fresh_context=folder/"weight_only/confirmation/context_summary.csv"
            sources={label:path for label,path in [("Original discovery grid",orig_context),("Independent draws and heads",fresh_context)] if path.is_file()}
            if sources:
                panel=st.selectbox("Context evaluation cohort",list(sources),key="released_context_source")
                allrows=pd.read_csv(sources[panel]).query("metric == @metric")
                groups=list(allrows[["scope","window","replicate"]].drop_duplicates().itertuples(index=False,name=None))
                if groups:
                    scopes={"original":"Original grid","five":"Independent head seeds","primary":"New asymmetric 40% draw"}
                    scope,window,rep=st.selectbox("Paired context budget window",groups,
                        format_func=lambda x:f"{scopes.get(x[0],x[0])} · {5 if x[1]=='five' else 17} budgets"+(f" · fold {x[2]}" if x[2] else ""),key="released_context_scope")
                    audited=allrows.query("scope==@scope and window==@window and replicate==@rep").copy()
                    n=audited.groupby("condition").first()
                    asy=n[n.index.str.startswith("asym")]
                    if not asy.empty:
                        st.markdown(f"**{int(asy.joint_lab_wins.sum())}/{int(asy.budgets.sum())} asymmetric checkpoints beat MaxHerding, fixed-bandwidth lab U and 1+u simultaneously** in this window.")
                    sums=audited.assign(mass=audited.gain_pp*audited.budgets).groupby("reference").agg(mass=("mass","sum"),wins=("wins","sum"),budgets=("budgets","sum"))
                    overall=pd.DataFrame({"reference":sums.index,"condition":"all_ten","gain_pp":(sums.mass/sums.budgets).to_numpy(),"wins":sums.wins.to_numpy(),"budgets":sums.budgets.to_numpy()})
                    audited=pd.concat([audited,overall],ignore_index=True)
                    audited["Gain and strict wins"]=[f"{a:+.2f} pp · {w}W / {i}" for a,w,i in zip(audited.gain_pp,audited.wins,audited.budgets)]
                    table=audited.pivot(index="condition",columns="reference",values="Gain and strict wins").drop(columns=margin,errors="ignore")
                    order=["all_ten",*conditions_in(reference)]
                    table=table.reindex([name for name in order if name in table.index])
                    table.index=["All available settings" if v=="all_ten" else condition_name(v) for v in table.index]
                    labels={**NAMES,"npc":"NPC labeled images · shared readout","weighted_npc":"Weighted NPC labeled images · shared readout"}
                    st.dataframe(table.rename(columns=labels).rename_axis("Condition").reset_index(),hide_index=True,width="stretch")
                if panel=="Independent draws and heads":
                    return
            base = measured[measured.method.eq(support)&measured.condition.eq(c)].dropna(subset=[metric])
            details = base[["budget",metric]].set_index("budget").rename(columns={metric:"Released U with H (%)"})
            for source,m,label in [(folder.parent/"support/accuracy.csv","uncovered_support","Full-pool H"),(DATA/"all_label/probcover_native.csv","probcover","Plain ProbCover")]:
                if source.is_file():
                    ext = pd.read_csv(source)
                    pair = base.merge(ext[ext.method.eq(m)],on=["condition","budget","seed","annotation_sha256"],suffixes=("","_external"),validate="one_to_one").set_index("budget")
                    details[label+" (%)"] = pair[metric+"_external"]
                    details["H minus "+label+" (pp)"] = pair[metric]-pair[metric+"_external"]
            st.dataframe(details.sort_index().round(3),width="stretch")
    show_comparison(frame,HERD_METRICS,view,margin,"released_u",leading_scorecard=scorecard,
                    baseline_methods=[margin,unit],featured_methods=[support],reference_choices=[margin,unit])


def all_label_page():
    st.title("CIFAR-100 · All-label acquisition")
    views = ["Accuracy","Accuracy vs. reference","Pseudocode"]
    view = st.segmented_control("View", views, default="Accuracy", key="all_labels_view") or "Accuracy"
    probcover_ready = (DATA / "all_label/probcover_native.csv").is_file() or (DATA / "probcover_all/one_nn.csv").is_file()
    family_names = ["Plain ProbCover", "Herding", "Backup agreement ablation", "Adaptive coverage weights", "Discounted repeat ProbCover", "ProbCover tie-break", "Released U-Herding · weight only"]
    if any((DATA/"adaptive_coverage/probcover_gaussian_support"/f).is_file() for f in ("accuracy.csv","one_nn.csv")):
        family_names.append("ProbCover start · Gaussian support")
    default_family = {"adaptive":3, "repeat":4, "ties":5, "released-u":6, "pc-gaussian":7}.get(st.query_params.get("study"), 0 if probcover_ready else 1)
    family = st.selectbox("Acquisition family",family_names,index=default_family if default_family<len(family_names) else 0,key="all_labels_family")
    st.caption("Each classifier uses all annotations, with a shared seed, feature bank and evaluation protocol.")
    if family == "Released U-Herding · weight only":
        released_weight_page(view)
        return
    if family == "ProbCover start · Gaussian support":
        probcover_support_page(view)
        return
    focus = st.query_params.get("weight")
    if focus not in ADAPTIVE_NAMES:
        focus = "uncovered_support"
    if view == "Pseudocode":
        direct = {"Discounted repeat ProbCover":"repeat_probcover", "ProbCover tie-break":"probcover_ties"}
        if family in direct:
            file = DATA / "adaptive_coverage" / direct[family] / "PROTOCOL.md"
        else:
            titles = {"Plain ProbCover":"PROBCOVER", "Herding":"HERDING", "Backup agreement ablation":"BACKUP_AGREEMENT", "Adaptive coverage weights":"ADAPTIVE_COVERAGE"}
            file = Path(__file__).with_name(f"ALL_LABEL_{titles[family]}.md")
        document = file.read_text(encoding="utf-8")
        if family == "Adaptive coverage weights":
            adaptive_pseudocode(document, focus)
            return
        st.markdown(document)
        if family == "Discounted repeat ProbCover":
            st.markdown(r"""**Symmetric-error inversion ablation.** Keep the shared first 100, radius, greedy score and classifiers above. Let $d=(D+1)/(T+2)$ be the observed disagreement rate of co-covering label pairs. Two independent observations of the same true class under symmetric 100-way errors of probability $q$ disagree with probability $2q-100q^2/99$. Invert this relation to give $q=(99/100)[1-\sqrt{\max(0,1-100d/99)}]$. This arm uses the resulting discount for every condition. Different true classes inside the same neighborhood can also contribute to $d$.""")
        return
    if family == "Plain ProbCover":
        data = plain_probcover_data()
        candidates, references = ["additive_probcover"], ["probcover"]
    elif family == "Discounted repeat ProbCover":
        data = plain_probcover_data("repeat")
        candidates, references = ["repeat_probcover", "fixed_repeat_probcover", "error_repeat_probcover"], ["probcover", "additive_probcover"]
    elif family == "ProbCover tie-break":
        data = plain_probcover_data("ties")
        candidates, references = ["gaussian_tie_probcover"], ["probcover", "additive_probcover"]
    elif family == "Backup agreement ablation":
        candidates = ["backup_consensus", "backup_plurality", "margin_bootstrap"]
        references = ["maxherding", "bootstrap", "uherding", "js"]
        data = matched_herding_data(references, "backup_consensus", {
            "accuracy.csv": candidates[:2], "margin_accuracy.csv": candidates[2:],
        })
        if not data.method.isin(candidates).any():
            st.info("Candidate measurements are pending. The charts currently show the four matched references.")
    elif family == "Adaptive coverage weights":
        references = ["maxherding", "bootstrap", "uherding", "js"]
        candidates = list(ADAPTIVE_NAMES)
        data = matched_herding_data(references, "adaptive_coverage", ADAPTIVE_FILES)
        data = include_1nn_checkpoints(data, DATA / "adaptive_coverage")
        if not data.method.isin(candidates).any():
            st.info("Waiting for the first verified adaptive-weight checkpoints. The charts show the matched references.")
    else:
        candidates, references = ["additive_herding"], ["maxherding","uherding","js"]
        native = measured_table("results/accuracy.csv")
        data = native[native.method.isin([*references,"bootstrap"])].copy()
        data["method"] = data.method.replace({"bootstrap":candidates[0]})
    if data.empty:
        st.info("Waiting for verified plain ProbCover measurements. The comparison uses the original ProbCover selector, the all-label MLP and cosine 1NN.")
        return
    if view == "Accuracy":
        if family == "Adaptive coverage weights":
            rows = data[data.method.isin(candidates)]
            planned = 200 * len(candidates)
            neural_planned = planned - 150 * len(FIVE_BUDGET_ARMS)
            st.caption(f"{rows.mlp.count():,} / {neural_planned:,} planned neural checkpoints (selected arms have five-budget screens) · {rows.one_nn.count():,} / {planned:,} planned 1NN checkpoints · {len(data)-len(rows):,} matched reference checkpoints.")
        elif family == "Backup agreement ablation":
            candidate_rows = data[data.method.isin(candidates)]
            st.caption(f"{len(candidate_rows):,} / {200 * len(candidates)} verified new-weight checkpoints · {len(data) - len(candidate_rows):,} archived reference checkpoints. Each checkpoint includes the neural classifier and cosine 1NN.")
        else:
            native_done = data.mlp.notna().sum()
            nn_done = data.one_nn.notna().sum()
            st.caption(f"{native_done:,} verified all-label MLP checkpoints · {nn_done:,} verified all-label 1NN checkpoints")
        candidates_for_progress = [m for m in candidates if m not in FIVE_BUDGET_ARMS]
        candidate_progress(data, candidates_for_progress, list(HERD_METRICS))
    widget_key = "all_labels_" + family
    def scorecard():
        if family == "Adaptive coverage weights":
            selected = adaptive_scorecard(data, NAMES, HERD_METRICS, conditions_in(data), condition_name,
                               DATA / "all_label/probcover_native.csv", DATA / "adaptive_coverage", focus)
        elif family in ("Discounted repeat ProbCover", "ProbCover tie-break"):
            herding = measured_table("results/accuracy.csv")
            selected = direct_probcover_scorecard(data, candidates, NAMES, HERD_METRICS, conditions_in(data), condition_name, herding, DATA / "adaptive_coverage")
            direct_herding_context(data, selected, herding, NAMES, HERD_METRICS, condition_name)
        else:
            additive_scorecard(data, candidates, references, widget_key)
            return
        npc_context(data, selected, measured_table("results/published.csv"), DATA / "adaptive_coverage/published_npc/accuracy.csv",
                    NAMES, HERD_METRICS, condition_name)

    extra = None
    if family == "Adaptive coverage weights":
        def extra():
            density_confirmation(DATA / "adaptive_coverage", NAMES, HERD_METRICS, condition_name)
            rival_pilot(data, DATA / "adaptive_coverage", NAMES, condition_name)
            native_pool_confirmation(DATA / "adaptive_coverage", NAMES, conditions_in(data), condition_name, focus)
            support_pool_confirmation(DATA / "adaptive_coverage", NAMES, condition_name, focus)
            density_profile(DATA / "adaptive_coverage", HERD_METRICS)
            independent_confirmations(DATA / "adaptive_coverage", data, NAMES, HERD_METRICS, condition_name, conditions_in(data), focus)
            cold_start_factorial(DATA / "adaptive_coverage", data, NAMES, HERD_METRICS, conditions_in(data), condition_name, DATA / "all_label/probcover_native.csv")
            metric_neighborhoods(DATA / "adaptive_coverage", data, NAMES, HERD_METRICS, conditions_in(data), condition_name, DATA / "all_label/probcover_native.csv")
            transfer_and_forks(DATA / "adaptive_coverage", NAMES, HERD_METRICS, condition_name, conditions_in(data))
            expected_noise_curves(DATA / "adaptive_coverage", NAMES, condition_name)
            partition_pilot(DATA / "adaptive_coverage/partition", NAMES, condition_name)
    elif family == "Backup agreement ablation":
        extra = backup_replication
    show_comparison(data, HERD_METRICS, view, references[0], widget_key,
                    leading_scorecard=scorecard, extra_scorecard=extra,
                    baseline_methods=references, featured_methods=[focus, "outer_bootstrap_support", "uncovered_support", "vote_discount_support", "sqrt_radius_degree"] if family == "Adaptive coverage weights" else ())


def risk_page():
    show_study("Risk-only herding")


def broadcast_page():
    show_study("Broadcast uncertainty")


def npc_page():
    show_study("Published controls")


def main():
    kind = st.sidebar.selectbox("Experiment", PAGES, key="omega_experiment",
                                format_func=lambda k: TITLES.get(k, k))
    show_study(kind)


if __name__ == "__main__":
    main()
