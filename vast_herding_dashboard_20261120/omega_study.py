"""Uncertainty scores and paired acquisition trials on the frozen CIFAR-100 BYOL features."""
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "matched_research/omega_search"
PRIMARY = [400, 800, 1200, 1600, 2000]
NAMES = {
    "maxherding": "MaxHerding", "uherding": "U-Herding · lab fixed bandwidth",
    "js": "Base neighbor JS", "broadcast_js": "Broadcast JS",
    "robust_margin": "Worst broadcast margin", "midpoint_margin": "Mean broadcast margin",
    "rank_broadcast": "Percentile broadcast JS", "entropy": "Mean broadcast entropy",
    "mlp_margin": "Classifier margin", "random": "Random",
    "bootstrap": "Bootstrap backup disagreement", "second": "Single backup disagreement",
    "gain": "Local correction gain", "risk_only": "Risk-only coverage",
    "concentration": "Shared nearest-label coverage", "split_js": "Split-label broadcast JS",
    "all_anchors": "Kernel variance · all purchased images", "nearest": "Kernel variance · nearest purchased image",
    "class_utility": "Class-count utility", "takeover": "Risk per expected takeover gain",
    "takeover_uniform": "Takeover normalization alone",
    "npc": "Netta NPC", "weighted_npc": "Weighted NPC", "probcover": "ProbCover",
    "npc_risk_only": "NPC with risk weight", "npc_additive": "NPC with additive risk",
    "broadcast_only": "Broadcast JS without offset",
    **{f"broadcast_js_{d:02}": f"Broadcast JS · {d} steps" for d in (5, 7, 10)},
}


def herding_data(metric):
    frame = pd.read_csv(DATA / "results/accuracy.csv")
    sparse = DATA / "results/sparse.csv"
    if metric == "one_nn" and sparse.exists():
        frame = pd.concat([frame, pd.read_csv(sparse)]).drop_duplicates(["condition", "method", "budget"])
    published = DATA / "results/published.csv"
    if metric == "one_nn" and published.is_file():
        ref = pd.read_csv(published).rename(columns={"one_nn_all":"one_nn"})
        frame = pd.concat([frame, ref], ignore_index=True)
    return frame.dropna(subset=[metric])


def risk_candidate():
    st.markdown("**Question.** Can we spend more labels where the current nearest-label prediction depends on a single example?")
    condition = st.selectbox("Annotation condition", ["cifar100n", "sym30", "sym50", "sym20", "asym30", "asym50", "asym20", "clean"],
                             format_func=lambda s: "CIFAR-100N · human" if s == "cifar100n" else s)
    steps, stats, delta, replicas = st.tabs(["Pseudocode", "Accuracy", "Accuracy vs reference", "Replication"])
    with steps:
        st.markdown("**Start from MaxHerding.** Every image is a unit-length BYOL vector. An image covers nearby images in proportion to their Gaussian similarity.")
        st.latex(r"S_{ji}=\exp(-\|z_j-z_i\|^2)")
        st.latex(r"i^*=\arg\max_{i\notin L\cup B}\sum_j\omega_j\max\!\left(0,S_{ji}-\max_{a\in L\cup B} S_{ja}\right)")
        st.caption("L contains previously purchased images. B contains the images chosen so far in the current batch. Empty coverage is zero.")
        st.code("""Start with no labels. Use weight 1 to choose the same first 100 images as MaxHerding.
At the start of each later batch, for each target image j:
    Sort the m purchased images from nearest to farthest.
    Call their observed labels y1, y2, ..., ym. The 1NN prediction is y1.
    Temporarily hide the closest image. Draw m times, with replacement, from the rest.
    u[j] = probability the nearest drawn image has a label different from y1.
    Set target weight[j] = u[j]. Compute the probability exactly using the formula below.
    If every target has zero risk, use weight 1 for this batch.
Repeat 100 times with these weights held fixed:
    coverage[j] = greatest similarity to any previously selected image.
    Select i maximizing sum_j weight[j] * max(0, S[j,i] - coverage[j]).
    Update coverage. Break exact ties by lowest pool index.
Buy one stored annotation per selected image. Repeat to 2,000 labels.""", language=None)
        st.latex(r"b_k=\left(\frac{m-k}{m-1}\right)^m-\left(\frac{m-k-1}{m-1}\right)^m,\qquad u_j=\sum_{k=1}^{m-1} b_k\,\mathbf{1}[y_{k+1}\ne y_1]")
        st.markdown("With three neighbors labeled **A, B, A**, removing the first A leaves B and A. "
                    "In three draws the closer B appears with probability $1-(1/2)^3=7/8$. "
                    "This target gets weight **0.875**. Three agreeing neighbors would get weight **0**. "
                    "MaxHerding gives both targets weight 1. The matched additive control gives them 1.875 and 1.")
        st.markdown("For hypothetical instability events with probabilities $u_j$, the weighted objective equals the expected similarity coverage over unstable targets. "
                    "This interpretation concerns sensitivity to the purchased labels. The experiment measures whether it improves clean test accuracy.")
        with st.expander("Why ordinary bootstrap resampling gives the same risk-only purchases"):
            st.markdown("A standard resample draws from all $m$ purchased images. If it includes the closest image, the nearest-label prediction stays the same. "
                        "The change probability is $(1-1/m)^m u_j$. Every target gets the same multiplier, so the greedy maximizer stays the same. "
                        "This equivalence holds for risk-only coverage. The additive control uses the conditional probability $u_j$ shown above.")
    data = herding_data("one_nn")
    controls = ["maxherding", "uherding", "js", "bootstrap", "second", "risk_only", "npc", "weighted_npc", "probcover"]
    for view, changes in ((stats, False), (delta, True)):
        with view:
            metric = st.radio("Test classifier", ["one_nn", "mlp"], key=f"risk_readout_{changes}",
                              format_func=lambda m: "Cosine 1NN" if m == "one_nn" else "300-epoch classifier", horizontal=True)
            actual = data if metric == "one_nn" else herding_data(metric)
            cut = actual[(actual.condition == condition) & (actual.method.isin(controls)) & actual.budget.isin(PRIMARY)]
            table = cut.pivot(index="budget", columns="method", values=metric)
            if "risk_only" not in table:
                st.info("The risk-only trajectory has no exported primary checkpoint for this classifier yet.")
                continue
            if changes:
                table = table.drop(columns="risk_only").rsub(table.risk_only, axis="index")
                st.caption("Each cell is risk-only accuracy minus the column's reference at the same budget, in percentage points.")
            else:
                st.caption("Accuracy on all 10,000 clean CIFAR-100 test images. All methods query the same stored annotation pool for the selected condition.")
            table = table.rename(columns=NAMES)
            st.dataframe(table.round(2))
            if changes:
                st.dataframe(pd.DataFrame({"Mean gain (pp)": table.mean(), "Winning budgets": (table.round(8) > 0).sum(),
                                           "Paired budgets": table.count()}).round(2))
            st.line_chart(table, x_label="Purchased labels", y_label="Difference (pp)" if changes else "Test accuracy (%)")
            if changes:
                with st.expander("Mean gain across all annotation settings"):
                    primary = actual[actual.budget.isin(PRIMARY)]
                    every = primary.pivot(index=["condition","budget"], columns="method", values=metric)
                    available = [m for m in ("maxherding","bootstrap","uherding","js","npc","weighted_npc","probcover") if m in every]
                    gains = every[available].rsub(every.risk_only, axis="index")
                    means = gains.groupby(level=0).mean().round(2)
                    counts = gains.groupby(level=0).count()
                    st.caption("Each cell gives the mean difference in percentage points and the number of paired budgets out of five.")
                    st.dataframe((means.astype(str) + " (" + counts.astype(str) + "/5)").where(counts > 0, "").rename(columns=NAMES))
    with replicas:
        ci = DATA / "results/human_paired_ci.csv"
        if condition == "cifar100n" and ci.is_file():
            st.markdown("**Sampling uncertainty on the original test images**")
            st.caption("95% paired bootstrap intervals for the mean gain across five budgets. Each draw keeps the class counts fixed and carries each test image across all five budgets. These intervals condition on the fitted acquisition histories.")
            st.dataframe(pd.read_csv(ci).assign(reference=lambda d: d.reference.map(NAMES)).round(3))
        effect = DATA / "results/human_effect.csv"
        if condition == "cifar100n" and effect.is_file():
            with st.expander("How annotation errors affected 1NN"):
                st.caption("Post-acquisition diagnostic. Keep each method's selected images fixed and compute what 1NN would have scored if their purchased labels had been clean. Actual test accuracies use human labels.")
                st.dataframe(pd.read_csv(effect).groupby("method").mean(numeric_only=True).drop(columns="budget").rename(index=NAMES).round(2))
        st.markdown("The original acquisition pool contains 45,000 images. The 5,000-image pilots and fresh synthetic noise draws appear under **5,000-image pilots**.")
        repfile = DATA / "results/large_replicas.csv"
        if repfile.exists():
            d = pd.read_csv(repfile)
            d = d[(d.condition == condition) & d.budget.isin(PRIMARY)]
            if not d.empty:
                st.caption("The two 40,000-image pools share 35,576 images. They use the original condition's annotations and test set. Each pool has its own initial 100 MaxHerding purchases.")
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


def accuracy(frame, metric):
    condition = st.selectbox("Annotation condition", frame.condition.drop_duplicates())
    scope = frame[frame.condition == condition]
    scores = scope.pivot(index="budget", columns="method", values=metric).sort_index().rename(columns=NAMES)
    st.line_chart(scores, y_label="Clean test accuracy (%)", x_label="Acquired labels")
    st.dataframe(scores.round(2))


def broadcast_candidate():
    steps, stats, gains, fresh = st.tabs(["Pseudocode", "Accuracy", "Accuracy vs reference", "Replication"])
    with steps:
        st.markdown("Each image has two predicted class distributions, $p$ and $q$. JS measures how much the predicted class tells us about which prediction rule produced it.")
        st.latex(r"h=(p+q)/2,\qquad u=\frac{D_{KL}(p\|h)+D_{KL}(q\|h)}{2\ln 2}")
        st.markdown("If both rules say 50% cat and 50% dog, $u=0$. If one says certainly cat and the other certainly dog, $u=1$.")
        st.code("""Start with the common 100 MaxHerding labels. For each later round:
  Build predictions on the original BYOL 13-nearest-neighbor graph.
  Original: both rules see every purchased annotation.
  Split-label change: send a fixed random half of each purchased batch to each rule.
    Keep an image with its assigned rule for the rest of the experiment.
  Propagate each rule for 3 steps. The first keeps broadcasting observed classes.
    The second allows its labeled sources to broadcast soft class probabilities.
  Compute u[j] = normalized JS(p[j], q[j]) at each target j.
  Herding experiment: set weight[j] = 1 + u[j]. Buy the batch of 100 greedily
    using the same weighted increase in kernel coverage as MaxHerding.
  Standalone experiment: instead buy the 100 unqueried images with the largest u.
  Read the purchased annotations and repeat until the budget is reached.""", language=None)
        st.caption("The split changes which labels the two rules see. The two scores share the propagation rules, normalization and downstream classifier within each acquisition experiment.")
    modes = st.radio("How the uncertainty is used", ["Herding weight", "Standalone query"], horizontal=True)
    metric = "one_nn"
    if modes == "Herding weight":
        metric = st.radio("Test classifier", ["one_nn", "mlp"], format_func=lambda m: "Cosine 1NN" if m == "one_nn" else "300-epoch classifier", horizontal=True)
        native = herding_data(metric)
        frame = native[native.method.isin(["maxherding","broadcast_js","broadcast_only","rank_broadcast","split_js","risk_only"])]
    else:
        native = herding_data(metric)
        frame = pd.concat([native[native.method == "maxherding"], pd.read_csv(DATA / "results/direct.csv")], ignore_index=True)
    table = frame[frame.budget.isin(PRIMARY)].pivot(index=["condition","budget"], columns="method", values=metric)
    with stats:
        condition = st.selectbox("Annotation condition", sorted(table.index.get_level_values(0).unique()))
        st.dataframe(table.loc[condition].rename(columns=NAMES).round(2))
    with gains:
        baseline = st.selectbox("Reference", [m for m in ["maxherding","broadcast_js","random","risk_only"] if m in table], format_func=NAMES.get)
        diff = table.drop(columns=baseline).sub(table[baseline],axis=0)
        means, counts = diff.groupby(level=0).mean(), diff.groupby(level=0).count()
        st.caption("Mean gain in test accuracy, in percentage points. Counts give paired budgets out of five.")
        st.dataframe((means.round(2).astype(str) + " (" + counts.astype(str) + "/5)").where(counts.gt(0),"").rename(columns=NAMES))
        with st.expander("Every paired budget"):
            st.dataframe(diff.rename(columns=NAMES).round(2))
    with fresh:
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


def paired(frame, metric):
    names = frame.method.drop_duplicates().tolist()
    baseline = st.selectbox("Reference", names, format_func=lambda x: NAMES.get(x, x))
    budgets = st.multiselect("Budgets in mean", sorted(frame.budget.unique().tolist()),
                             default=[x for x in PRIMARY if x in frame.budget.values])
    scores = frame[frame.budget.isin(budgets)].pivot(index=["condition", "budget"], columns="method", values=metric)
    if baseline not in scores or scores.empty:
        return
    diff = scores.drop(columns=[baseline]).sub(scores[baseline], axis=0).dropna(how="all")
    st.caption("Percentage points above the selected reference. Each mean uses the available paired budgets. Counts appear below.")
    st.dataframe(diff.groupby(level=0).mean().rename(columns=NAMES).round(2))
    wins = diff.round(8).gt(0).groupby(level=0).sum()
    counts = diff.groupby(level=0).count()
    st.caption("Budgets won / budgets with both measurements.")
    st.dataframe((wins.astype(str) + "/" + counts.astype(str)).where(counts > 0, "").rename(columns=NAMES))
    with st.expander("Paired budget counts and every difference"):
        st.dataframe(diff.groupby(level=0).count().rename(columns=NAMES))
        st.dataframe(diff.rename(columns=NAMES).round(2))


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
                "Starting from purchased labels, propagate class evidence for three rounds in two ways. "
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
                "5. **Split-label JS** keeps the JS formula and both broadcast rules. In each purchased batch, a fixed randomized split sends 50 labels to the first rule and 50 to the second. Each view keeps its assigned labels in future batches.")
    st.markdown("**Nearest-label family.** Sort the purchased images from closest to farthest for each target. "
                "Call the closest annotation y. Temporarily exclude that first image and draw m times, with replacement, "
                "from the remaining m−1, where m is the number of purchased labels. "
                "Let q be the probabilities of each class winning as the nearest surviving image. The implementation computes q exactly.")
    st.latex(r"P(\text{nearest backup has rank }k)=\left(\frac{m-k}{m-1}\right)^m-\left(\frac{m-k-1}{m-1}\right)^m,\quad k=1,\ldots,m-1")
    st.markdown("1. **Single backup** uses $\\omega=1+\\mathbf{1}[y_2\\ne y]$, where $y_2$ is the next closest label.\n"
                "2. **Bootstrap backup** uses $\\omega=1+(1-q_y)$. It gives more coverage to targets with an unstable closest label.\n"
                "3. **Local correction gain** uses $\\omega=1+\\sum_c q_c^2-q_y$. Under independent draws from q, "
                "the old label is correct with probability $q_y$ and a newly drawn label is correct with probability $\\sum_c q_c^2$.\n"
                "4. **Risk-only coverage** removes the uniform term and uses $\\omega=1-q_y$. This gives all coverage weight to estimated instability.\n"
                "5. **Shared nearest-label coverage** ignores class labels. Map each target to its nearest purchased image, then weight the target by the fraction of the pool sharing that image.")
    st.markdown("**Kernel variance.** A target the purchased images already represent gets less weight. The all-image version uses "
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
                "The sequential experiment uses each method's own purchases from the common initial 100 onward.")
    st.markdown("**Broadcast JS without offset.** Keep the two original broadcast rules and use $\\omega=\\mathrm{JS}(p,q)/\\ln 2$ in herding. When every target has zero weight, use uniform coverage for that batch.")


def main():
    st.title("Uncertainty and herding")
    st.caption("CIFAR-100 · frozen BYOL features · clean test labels. CIFAR-100N uses the original human annotations.")
    kind = st.radio("Experiment", ["Risk-only herding", "Broadcast uncertainty", "Full-pool herding", "Standalone acquisition", "Single-batch purchases",
                                   "5,000-image pilots", "Error ranking", "Published controls"], horizontal=True)
    if kind == "Risk-only herding":
        risk_candidate()
        return
    if kind == "Broadcast uncertainty":
        broadcast_candidate()
        return
    if kind == "Published controls":
        st.subheader("Paired gains on Netta’s original classifier")
        st.caption("Only the acquisition weight changes. Additive NPC counts each uncovered target as 1 + its nearest-label instability. AUM and the released 500-epoch classifier stay fixed.")
        pairs = pd.read_csv(DATA / "npc_risk/paired.csv")
        arm = st.radio("NPC acquisition weight", ["additive", "risk_only"], horizontal=True)
        pairs = pairs[(pairs["mode"] == arm) & (pairs.readout == "released_linear") & pairs.budget.isin(PRIMARY)]
        grid = pairs.pivot(index="condition", columns="budget", values="delta_pp").reindex(["cifar100n","sym50","asym50","sym30"])
        grid["Mean gain (pp)"] = grid.mean(axis=1)
        grid["Budgets won"] = grid[PRIMARY].gt(0).sum(axis=1)
        st.dataframe(grid.round(2))
        st.caption("Each entry is candidate minus ordinary NPC in percentage points. Human CIFAR-100N and symmetric 50% were pilots. Asymmetric 50% and symmetric 30% were preregistered holdouts. All use seed 0.")
        st.markdown("**Same pool, annotator, label budget and clean test set.** Netta's NPC, Weighted NPC and ProbCover "
                    "start empty and choose their own first 100 images. All-label 1NN compares acquisition with a common classifier. "
                    "NPC also filters purchased labels using AUM. Its released classifier and retained-label 1NN are shown separately.")
        file = DATA / "results/published.csv"
        if not file.exists():
            st.info("The released baseline jobs have been submitted. Paired checkpoints will appear as they are verified.")
            return
        frame = pd.read_csv(file)
        condition = st.selectbox("Annotation condition", frame.condition.unique())
        d = frame[frame.condition == condition].copy()
        d.method = d.method.map(NAMES)
        st.dataframe(d[["budget","method","one_nn_all","one_nn_kept","released_linear","kept"]].sort_values(["budget","method"]).round(2))
        st.caption("For ProbCover, the two AUM-filtered readouts are auxiliary evaluations of its original acquisition history.")
        with st.expander("Change only the coverage weight inside Netta’s NPC"):
            st.code("""Run released NPC on the same BYOL features. Start empty.
Buy an ordinary NPC first batch. In each subsequent round:
  Run the released AUM filter. Keep the same annotations NPC would keep given this history.
  Compute u[j] from those retained anchors using the risk-only herding formula.
  For each candidate i, find the uncovered targets in its original radius ball.
  Original NPC: score[i] = number of such targets.
  Risk-weighted NPC: score[i] = sum of u[j] over these targets.
  Additive control: score[i] = sum of (1 + u[j]) over these targets.
  Buy greedily with the released tie rule. If all remaining weight is zero, use original counts.
  Use the released NPC filter and classifier. Repeat at the same budgets.""", language=None)
            for metric in ["one_nn_all","one_nn_kept","released_linear"]:
                grid = frame[(frame.condition == condition) & frame.budget.isin(PRIMARY)].pivot(index="budget", columns="method", values=metric)
                if {"npc", "npc_risk_only"}.issubset(grid.columns):
                    refs = [m for m in ["npc","npc_additive","weighted_npc"] if m in grid]
                    st.caption(f"NPC with risk weight minus each reference in percentage points · {metric}")
                    st.dataframe(grid[refs].rsub(grid.npc_risk_only, axis="index").rename(columns=NAMES).round(2))
        forks_file = DATA / "npc_risk/forks.csv"
        if forks_file.exists():
            sample = pd.read_csv(forks_file)
            sample = sample[sample.condition == condition]
            if not sample.empty:
                with st.expander("One changed NPC batch from an identical history"):
                    st.caption("Start 100 labels before each listed budget from exactly the same released NPC history. Change the target weights for the final 100 purchases. Evaluate all-label cosine 1NN. Each row is a separate intervention.")
                    comp = sample.pivot(index="budget", columns="method", values="one_nn")
                    st.dataframe(comp.rename(columns={"npc":"Netta NPC","additive":"NPC with additive risk","risk_only":"NPC with risk weight"}).round(2))
        return
    if kind == "Error ranking":
        explain, results = st.tabs(["Pseudocode", "Error detection"])
        with explain:
            pseudocode()
        with results:
            graph, nearest, scale, geometry, audit = st.tabs(["Unqueried training pool", "Held-out 1NN errors", "Broadcast weights", "Geometric risk", "Purchased labels vs AUM"])
            with graph:
                d = pd.read_csv(DATA / "results/ranking.csv")
                target = st.selectbox("Error to detect", d.target.unique())
                d = d[d.target == target]
                st.caption("Mean AUROC across fixed MaxHerding checkpoints. 0.5 is chance. Clean annotation error has no positive examples.")
                st.dataframe(d.pivot_table(index="condition", columns="score", values="auroc").rename(columns=NAMES).round(3))
                st.dataframe(d)
            with nearest:
                d = pd.read_csv(DATA / "weights/diagnostic.csv")
                st.caption("Each row uses the same 10,000 clean test images. The released Trust Score requires two purchased labels per class. Sparse fallback rows have a separate name.")
                st.dataframe(d.pivot_table(index="condition", columns="score", values="error_auroc").round(3))
                st.dataframe(d)
            with scale:
                st.caption("A weight of 1 is MaxHerding. Overlap is the fraction of the acquired set or the next batch that matches MaxHerding.")
                st.dataframe(pd.read_csv(DATA / "disagreement/broadcast_scale.csv"))
            with geometry:
                st.caption("Uses the Gaussian probability of crossing the boundary between the closest and backup images to discount the bootstrap risk. Accuracy90 and accuracy80 measure retained accuracy after setting aside the most uncertain 10% or 20%.")
                st.dataframe(pd.read_csv(DATA / "geometric_risk/summary.csv"))
            with audit:
                st.caption("Each score ranks the same purchased NPC labels by suspicion of an annotation error. The graph predicts each image from the other four folds. AUM comes from Netta’s original fit. Higher AUROC and average precision are better.")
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
    elif kind == "Single-batch purchases":
        file = DATA / "disagreement/forks_paired.csv"
    else:
        file = DATA / "gain/pilot_20261129.csv"
    if not file.is_file():
        st.info("This experiment has no exported measurements yet.")
        pseudocode()
        return
    frame = pd.read_csv(file)
    metric = "one_nn"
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
    elif kind == "Single-batch purchases":
        frame = frame.rename(columns={"start": "budget", "after_accuracy": "one_nn"})
        st.caption("Horizontal axis gives the common starting budget. Accuracy is measured after buying 100 additional labels.")
    elif kind == "Full-pool herding":
        metric = st.radio("Test classifier", ["mlp", "one_nn"], horizontal=True,
                          format_func=lambda m: "300-epoch classifier" if m == "mlp" else "Cosine 1NN")
        st.caption("One acquisition seed. Checkpoint selection uses the shared 5,000-image clean validation set. A blank cell means the paired metric is pending.")
        frame = herding_data(metric)
        if metric == "one_nn":
            st.caption("Additional 1NN checkpoints use the sparse implementation. Its selected order reproduced all 76 archived validation batches. The exporter checks each overlapping native fit.")
    else:
        st.caption("Every method takes 20 successive batches of 100. Each completed accuracy uses all 10,000 clean test images and the method's own acquisition history.")
        references = pd.read_csv(DATA / "results/accuracy.csv")
        frame = pd.concat([references[references.method.isin(["maxherding", "uherding"])], frame])
    panes = st.tabs(["Pseudocode", "Accuracy", "Accuracy vs reference"])
    with panes[0]:
        pseudocode()
    with panes[1]:
        accuracy(frame, metric)
    with panes[2]:
        paired(frame, metric)


if __name__ == "__main__":
    main()
