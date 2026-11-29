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
}


def accuracy(frame, metric):
    condition = st.selectbox("Annotation condition", frame.condition.drop_duplicates())
    scope = frame[frame.condition == condition]
    scores = scope.pivot(index="budget", columns="method", values=metric).sort_index().rename(columns=NAMES)
    st.line_chart(scores, y_label="Clean test accuracy (%)", x_label="Acquired labels")
    st.dataframe(scores.round(2))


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
                "the calibrated classifier's top-two probability gap. Base JS uses the mean JS divergence "
                "between a target's one-step class distribution and its graph neighbors.")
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
    st.markdown("**Standalone uncertainty.** Buy the 100 unqueried images with the highest uncertainty score directly. "
                "Random ties are shared by all methods. The single-batch experiment branches once from each common MaxHerding history. "
                "The sequential experiment uses each method's own purchases from the common initial 100 onward.")


def main():
    st.title("Uncertainty and herding")
    st.caption("CIFAR-100 · frozen BYOL features · clean test labels. CIFAR-100N uses the original human annotations.")
    kind = st.radio("Experiment", ["Full-pool herding", "Standalone acquisition", "Single-batch purchases",
                                   "5,000-image pilots", "Error ranking"], horizontal=True)
    if kind == "Error ranking":
        explain, results = st.tabs(["Pseudocode", "Error detection"])
        with explain:
            pseudocode()
        with results:
            graph, nearest, scale = st.tabs(["Unqueried training pool", "Held-out 1NN errors", "Broadcast weights"])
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
        seed = st.selectbox("Acquisition pool seed", [20261129, 20261130, 20261201, 20261202, 20261203])
        if seed >= 20261202:
            frame = pd.read_csv(DATA / f"unit_risk/replicate_{seed}.csv")
            st.caption("Fresh pool and synthetic noise draws, including 40%. The human annotations stay fixed across arms and seeds.")
        else:
            frame = pd.read_csv(DATA / f"gain/pilot_{seed}.csv")
            risk = pd.read_csv(DATA / f"unit_risk/pilot_{seed}.csv")
            mass = pd.read_csv(DATA / "weights/concentration.csv").rename(columns={"one_nn_percent": "one_nn"})
            kernel = pd.read_csv(DATA / f"kernel_variance/pilot_{seed}.csv")
            frame = pd.concat([frame, risk, mass[(mass.pool_seed == seed) & (mass.method == "concentration")],
                               kernel[kernel.method != "maxherding"]])
            st.caption("Independent 5,000-image subsets of the eligible training pool. The three original pools use the same fixed synthetic noise draw.")
    elif kind == "Single-batch purchases":
        frame = frame.rename(columns={"start": "budget", "after_accuracy": "one_nn"})
        st.caption("Horizontal axis gives the common starting budget. Accuracy is measured after buying 100 additional labels.")
    elif kind == "Full-pool herding":
        metric = st.radio("Test classifier", ["mlp", "one_nn"], horizontal=True,
                          format_func=lambda m: "300-epoch classifier" if m == "mlp" else "Cosine 1NN")
        st.caption("One acquisition seed. Checkpoint selection uses the shared 5,000-image clean validation set. A blank cell means the paired metric is pending.")
        sparse = DATA / "results/sparse.csv"
        if metric == "one_nn" and sparse.exists():
            frame = pd.concat([frame, pd.read_csv(sparse)]).drop_duplicates(["condition", "method", "budget"])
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
