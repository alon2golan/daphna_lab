"""Paired acquisition and readout experiments from released NPC."""

from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
NAMES = {
    "npc": "Released NPC",
    "weighted_root_local": "Weighted NPC labels · Hellinger local",
    "weighted_root_global": "Weighted NPC labels · Hellinger global",
    "weighted": "Released Weighted NPC",
    "credit": "Inverse-degree NPC",
    "support": "Degree-weighted NPC",
    "lin_global": "NPC linear · global covariance",
    "lin_local": "NPC linear · local covariance",
    "nn": "Cosine 1NN",
    "raw6": "Raw six-hop",
    "lloyd": "Unweighted recentering",
    "margin": "Rival-margin recentering",
    "proto_simple": "SimpleShot CL2N",
    "pt_ncm": "Hu et al. · inductive PT+NCM",
    "proto_plain": "Centered angular prototypes",
    "proto_global": "Global-metric prototypes",
    "proto_local": "Local-metric prototypes",
    "proto_root": "Hellinger prototypes",
    "proto_root_global": "Hellinger · global metric",
    "proto_root_local": "Hellinger · local metric",
}
ARMS = {
    "Degree-weighted acquisition": (["support", "npc", "weighted", "credit"], "npc"),
    "Inverse-degree acquisition": (["credit", "npc", "weighted"], "npc"),
    "Released linear classifier": (
        ["lin_local", "lin_global", "npc", "nn", "raw6"],
        "npc",
    ),
    "Class prototypes": (
        [
            "proto_root_local",
            "proto_root_global",
            "proto_root",
            "proto_local",
            "proto_global",
            "proto_plain",
            "proto_simple",
            "pt_ncm",
            "npc",
            "weighted",
            "weighted_root_global",
            "weighted_root_local",
            "raw6",
            "nn",
        ],
        "proto_root_global",
    ),
    "Rival-margin recentering": (["margin", "lloyd", "nn", "raw6", "npc"], "lloyd"),
}
CONDITIONS = {
    "clean": "Clean",
    **{
        f"{kind}{n}": f"{label} {n}%"
        for kind, label in (("sym", "Symmetric"), ("asym", "Asymmetric"))
        for n in (30, 40, 50)
    },
}

TRANSFER = HERE.parent / "matched_research/omega_search/prototype_transfer_20261211"
TRANSFER_NAMES = {
    "local": "Local covariance prototypes", "root_local": "Hellinger · local covariance",
    "global": "Global covariance prototypes", "root_global": "Hellinger · global covariance",
    "simple": "SimpleShot", "one_nn_kept": "Cosine 1NN on AUM-kept labels",
    "npc_original": "NPC · original classifier", "weighted_npc_original": "Weighted NPC · original classifier",
    "maxherding": "MaxHerding", "uherding": "Classifier U-Herding", "probcover": "ProbCover",
    "pc_calibrated": "Calibrated ProbCover", "best_available": "Strongest available at each budget",
    "typiclust": "Released TypiClust", "released_uherding": "Released adaptive U-Herding",
    "npc_local": "NPC labels · local prototype", "weighted_npc_local": "Weighted NPC labels · local prototype",
    "min_npc_weighted": "Both acquisitions · lower prototype accuracy",
    "best_across_acquisitions": "Strongest including both acquisitions’ same-label classifiers",
    "best_heldout_readouts": "Strongest available held-out classifier",
    "one_rejected_mean": "Add one mean of rejected labels per class",
    "all_observations": "Use every observed label", "local_kept": "Use only AUM-kept labels",
    "fallback_only": "Restore classes with no kept labels", "best_including_matched": "Strongest including simpler fixes",
    "maxherding_local": "MaxHerding labels · local prototype", "one_nn_all": "Cosine 1NN · all labeled images",
    "best_native_plus_screen": "Strongest native and 1NN controls",
    "local_vs_global": "Global covariance prototype on the same NPC labels",
    "local_vs_npc": "Original NPC classifier on the same NPC labels",
    "both_vs_strongest_npc_and_simpleshot": "Strongest original classifier or SimpleShot on either acquisition",
    "npc_npc_linear": "NPC · original classifier", "weighted_npc_npc_linear": "Weighted NPC · original classifier",
    "npc_simple": "SimpleShot · NPC labels", "weighted_npc_simple": "SimpleShot · Weighted NPC labels",
    "npc_retained_1nn": "1NN · NPC AUM-kept labels", "weighted_npc_retained_1nn": "1NN · Weighted NPC AUM-kept labels",
    "centered_angular": "Centered cosine prototype", "hu_pt_ncm": "Hu et al. · power-transform prototype",
    "wu_weighted_knn": "Wu et al. · weighted nearest neighbors",
    "min_six_local": "All six selectors · lowest prototype accuracy",
    "min_two_herding_local": "MaxHerding and full-pool U-Herding · lower accuracy",
    "best_shared_head": "Best other selector with the same local classifier",
    "best_gallery": "Strongest fixed-gallery 1NN or SimpleShot",
    "best_available_with_readouts": "Strongest native and same-label controls",
    "best_gallery_with_readouts": "Strongest gallery and same-label controls",
    "best_including_diffusion": "Strongest reference including graph diffusion",
    "best_with_global_and_diffusion": "Strongest reference including global covariance and diffusion",
    "frozen_diffusion": "Frozen-feature graph diffusion",
    "loo_metric": "Covariance chosen by leave-one-out agreement",
    "best_fixed_geometry": "Better fixed covariance on this noise curve",
    "typiclust_original": "Released TypiClust · native MLP",
    "best_full_native_panel": "Strongest full native panel and same-label readouts",
    "best_full_plus_npc_readouts": "Strongest full panel including alternate classifiers on NPC labels",
    "best_with_imagenet_npc": "Strongest native control including fresh ImageNet50 NPC",
}
for _selector in ("maxherding","uherding","typiclust","probcover","pc_calibrated","released_uherding"):
    for _suffix, _head in (("_local","local prototype"),("_native","native MLP"),("_one_nn","cosine 1NN")):
        TRANSFER_NAMES.setdefault(_selector + _suffix, TRANSFER_NAMES[_selector] + " · " + _head)


def prototype_transfer(view):
    studies = {"Original NPC labels": TRANSFER, "NPC and Weighted NPC labels": TRANSFER / "confirmation",
               "Restoring class coverage": TRANSFER.parent / "prototype_class_support_20261211",
               "Fresh noise draws · NPC labels": TRANSFER.parent / "prototype_fresh_draws_20261211",
               "NPC labels against the expanded references": TRANSFER / "expanded",
               "MaxHerding labels": TRANSFER.parent / "prototype_maxherding_20261211",
               "Fresh noise draws · MaxHerding labels": TRANSFER.parent / "prototype_maxherding_20261211/confirmation",
               "Same classifier across six selectors": TRANSFER.parent / "prototype_common_head_20261211",
               "Choose covariance from the observed labels": TRANSFER.parent / "prototype_loo_metric_20261211",
               "Fresh noise draws · herding family": TRANSFER.parent / "prototype_common_head_20261211/confirmation"}
    files = {label: folder / "paired.csv" for label, folder in studies.items()}
    stl = TRANSFER.parent / "prototype_stl10_20261211"
    files["STL-10 · independent transfer"] = next((stl / f for f in ("all_paired.csv","screen_paired.csv")
                                                  if (stl / f).is_file()), stl / "screen_paired.csv")
    available = [label for label, path in files.items() if path.is_file()]
    study = st.selectbox("Experiment comparison", available, index=available.index("MaxHerding labels") if "MaxHerding labels" in available else 0)
    pairs = pd.read_csv(files[study]).rename(columns={"noise_draw":"draw"})
    graph_file = TRANSFER.parent / "prototype_diffusion_control_20261211/paired.csv"
    if graph_file.is_file() and study in ("MaxHerding labels","Fresh noise draws · MaxHerding labels","STL-10 · independent transfer"):
        graph = pd.read_csv(graph_file)
        if study == "STL-10 · independent transfer":
            graph = graph[graph.bank.eq("stl10")].assign(candidate="local")
        elif study == "MaxHerding labels":
            graph = graph[graph.draw.eq(0)].drop(columns="draw").assign(sample="official_test")
        else:
            graph = graph[graph.draw.gt(100)].assign(sample="official_test")
        pairs = pd.concat([pairs,graph],ignore_index=True)
    if study == "Fresh noise draws · NPC labels":
        pairs["candidate"] = pairs.comparison.map({"local_vs_global":"npc_local", "local_vs_npc":"npc_local",
                                                   "both_vs_strongest_npc_and_simpleshot":"min_npc_weighted"})
        pairs["reference"] = pairs.comparison
    banks = {"byol": "CIFAR-100 · BYOL", "simclr": "CIFAR-100 · SimCLR", "imagenet50": "ImageNet50 · BYOL",
             "tinyimagenet": "Tiny ImageNet · BYOL", "tiny": "Tiny ImageNet · BYOL", "stl10":"STL-10 · SimCLR"}
    name = lambda value: TRANSFER_NAMES.get(value, value)
    bank = st.selectbox("Dataset and feature bank", pairs.bank.unique(), format_func=banks.get)
    block = pairs[pairs.bank.eq(bank)]
    if "draw" in block:
        draw = st.selectbox("Independent noise draw", sorted(block.draw.unique()),
                            format_func=lambda d: "Clean · fixed labels" if d == -1 else "Original draw" if d == 0 else str(d))
        block = block[block.draw.eq(draw)]
    if "sample" in block:
        samples = sorted(block["sample"].unique(), key=lambda s:(s.startswith("heldout"), s))
        sample = st.radio("Assessment images", samples, horizontal=True,
                          format_func=lambda s: "Held-out training images" if s.startswith("heldout") else "Official evaluation set")
        block = block[block["sample"].eq(sample)]
    candidates = sorted(block.candidate.unique(), key=lambda m: (m not in ("local","min_npc_weighted","min_six_local"), m))
    candidate = st.selectbox("Prototype classifier", candidates, format_func=name)
    block = block[block.candidate.eq(candidate)]
    first_ref = {"NPC and Weighted NPC labels":"best_across_acquisitions",
                 "Restoring class coverage":"best_including_matched"}.get(study, "best_available")
    if "best_including_diffusion" in set(block.reference):
        first_ref = "best_including_diffusion"
    refs = sorted(block.reference.unique(), key=lambda r: (r != first_ref, not r.startswith("best"), r not in ("global", "root_global"), r))
    ref = st.selectbox("Reference", refs, format_func=name)
    shown = block[block.reference.eq(ref)].copy()
    fresh_max = study == "Fresh noise draws · MaxHerding labels"
    if fresh_max and ref in ("best_available","best_available_with_readouts","best_full_native_panel","best_full_plus_npc_readouts",
                             "best_including_diffusion","best_with_global_and_diffusion"):
        status = pd.read_csv(studies[study] / "availability.csv")
        status = status[status.bank.eq(bank) & status.draw.eq(draw)].set_index("condition")
        flag = "all_declared_native" if ref in ("best_available","best_available_with_readouts") else "all_full_native_panel"
        missing = status[~status[flag]]
        if not missing.empty:
            st.caption("Native reference coverage is still partial for " + ", ".join(missing.index) + ".")
            with st.expander("Which native comparisons are still missing?"):
                st.dataframe(missing[["missing_or_partial"]], width="stretch")
    scope = st.radio("Labeled-image budget", ["100–1,400", "100–400"], horizontal=True)
    if scope == "100–400":
        shown = shown[shown.budget.le(400)]
    conditions = {"clean": "Clean", **{f"sym{p}": f"Symmetric {p}%" for p in (20, 30, 40, 50)},
                  "cifar100n": "CIFAR-100N · human labels"}
    choices = [c for c in conditions if c in set(shown.condition)]
    condition = st.selectbox("Labels", choices, format_func=conditions.get)
    notes = {"Original NPC labels": "Local and global prototypes use identical AUM-kept labels from the same NPC trajectory.",
             "NPC and Weighted NPC labels": "Each acquisition has its own AUM-kept labels. The family score uses the lower of their two accuracies at each budget. Held-out controls were evaluated on those same images.",
             "Restoring class coverage": "Keep NPC acquisition fixed. Add the mean transformed feature of rejected observations once per observed class. The matched controls vary which labels enter the class vector.",
             "Fresh noise draws · NPC labels": "Both acquisitions start over and train on the fresh annotations. The reference includes only classifiers evaluated on this draw. Fixed human and clean labels appear in the original grid.",
             "NPC labels against the expanded references": "Compare each NPC prototype to the strongest measured control at each budget, including diffusion on raw MaxHerding labels. NPC retains its own selection and AUM filtering.",
             "MaxHerding labels": "Use the original MaxHerding acquisitions and all observed labels. Only the classifier changes.",
             "Same classifier across six selectors": "Each selector keeps its own labels. All six use the identical local classifier. A family score takes the lowest accuracy among its members at each budget. The two-herding subgroup was chosen after seeing the six comparisons. ImageNet50’s two ProbCover radii produced identical selections.",
             "Fresh noise draws · herding family": "Each U-Herding variant starts from zero on the new observed labels. The combined reference shows only settings with the complete preregistered native panel and a measured diffusion score. A two-method family uses the lower of MaxHerding and full-pool U-Herding at each budget.",
             "Choose covariance from the observed labels": "Hide each observed label in turn. Predict it from the remaining labels using both geometries. More agreements chooses the classifier. Ties go to global covariance. This rule was developed after viewing earlier results.",
             "STL-10 · independent transfer": "The published SimCLR encoder is frozen. Each selector receives labels only from the 5,000 training images. The four screening budgets are 100, 400, 800 and 1,400. Results use the 8,000 official test images.",
             "Fresh noise draws · MaxHerding labels": "The two independent annotation draws share the original MaxHerding image order. The native classifier comparisons use 200, 400, 800 and 1,400 labels. The nearest-neighbor and SimpleShot comparisons cover 14 budgets."}
    st.caption(notes[study] + " End-to-end controls use their own acquired labels and classifiers.")
    if "native_complete" in shown and not shown.native_complete.all():
        missing = sorted(shown.loc[~shown.native_complete,"condition"].unique())
        st.caption("Native reference coverage is still partial for " + ", ".join(missing) + ".")
    if study == "MaxHerding labels" and bank == "tinyimagenet":
        st.caption("The first Tiny ImageNet comparison uses the paper acquisitions with cosine 1NN and MaxHerding with SimpleShot. "
                   "Only qualifying settings advance to a native MLP comparison.")
    curves, scorecard = st.tabs(["Learning curves", "Scorecard"])
    points = shown[shown.condition.eq(condition)].sort_values("budget").set_index("budget")
    with curves:
        if view == "Accuracy vs. reference":
            frame = points[["delta_pp"]].rename(columns={"delta_pp": "Gain (pp)"})
        else:
            frame = points[["candidate_accuracy", "reference_accuracy"]].rename(
                columns={"candidate_accuracy": name(candidate), "reference_accuracy": name(ref)})
        st.line_chart(frame, x_label="Labeled images")
        st.dataframe(points[["candidate_accuracy", "winning_reference", "reference_accuracy", "delta_pp"]]
                     .assign(winning_reference=points.winning_reference.map(name))
                     .rename(columns={"candidate_accuracy":"Prototype (%)", "winning_reference":"Reference",
                                      "reference_accuracy":"Reference (%)", "delta_pp":"Gain (pp)"}).round(3), width="stretch")
        if "chosen" in points:
            st.dataframe(points[["chosen","local_loo_correct","global_loo_correct"]].rename(columns={
                "chosen":"Selected covariance","local_loo_correct":"Correct with local","global_loo_correct":"Correct with global"}),width="stretch")
    with scorecard:
        stats = shown.groupby("condition").delta_pp.agg(
            Budgets="count", Wins=lambda values: (values > 0).sum(), Ties=lambda values: (values == 0).sum(),
            **{"Mean gain (pp)": "mean"})
        stats = stats.reindex(choices).rename(index=conditions)
        st.dataframe(stats.round(3), width="stretch")
        if (study == "MaxHerding labels" or fresh_max) and graph_file.is_file():
            with st.expander("Across datasets · 20–50% symmetric noise", expanded=True):
                broad = pd.read_csv(graph_file)
                broad_ref = "best_with_global_and_diffusion" if ref == "best_with_global_and_diffusion" else "best_including_diffusion"
                draws = broad.draw.gt(100) if fresh_max else broad.draw.isin([0,21,22])
                broad = broad[broad.reference.eq(broad_ref) & draws & broad.condition.str.startswith("sym")].copy()
                broad["Dataset"] = broad.bank.map(banks)
                broad["Noise"] = broad.condition.map(lambda c: "50%" if c == "sym50" else "20–40%")
                totals = broad.groupby(["Dataset","Noise"]).delta_pp.agg(
                    Wins=lambda x:x.gt(0).sum(), Comparisons="size", **{"Mean gain (pp)":"mean"})
                cohort = ("Both fresh annotation draws at 200, 400, 800 and 1,400 labels." if fresh_max else
                          "Original CIFAR-100 and ImageNet50 draw, two independent STL-10 draws. Budgets run from 100 to 1,400.")
                st.caption(cohort + " Each budget uses its strongest measured external reference, including graph diffusion. The global-covariance reference option also includes the matched classifier ablation.")
                st.dataframe(totals.round(2), width="stretch")
        if study == "STL-10 · independent transfer" and (stl / "bootstrap.csv").is_file():
            with st.expander("Uncertainty across the 8,000 test images"):
                intervals = pd.read_csv(stl / "bootstrap.csv")
                intervals["Reference"] = intervals.reference.map(name)
                st.caption("The same test images are resampled together across the 14 budgets and both annotation draws, within class. These intervals describe variability across test images.")
                st.dataframe(intervals[["scope","Reference","mean_pp","percentile_2p5","percentile_97p5"]].rename(
                    columns={"scope":"Noise","mean_pp":"Gain (pp)","percentile_2p5":"95% lower","percentile_97p5":"95% upper"}).round(2),
                    hide_index=True,width="stretch")
        fresh_intervals = TRANSFER.parent / "prototype_maxherding_20261211/confirmation/test_image_intervals.csv"
        if fresh_max and fresh_intervals.is_file():
            with st.expander("Paired test-image intervals across both draws"):
                intervals = pd.read_csv(fresh_intervals)
                intervals = intervals[intervals.bank.eq(bank)].copy()
                intervals["Reference"] = intervals.reference.map(name)
                st.caption("Resample the same official test images jointly across all 14 budgets and both noise draws, within class, 10,000 times.")
                st.dataframe(intervals[["rates","Reference","mean_pp","lo95_pp","hi95_pp"]].rename(columns={
                    "rates":"Symmetric noise","mean_pp":"Gain (pp)","lo95_pp":"95% lower","hi95_pp":"95% upper"}).round(2),
                    hide_index=True,width="stretch")
        if study in ("Original NPC labels","MaxHerding labels"):
            with st.expander("Do local and global prototypes both beat every available paper reference?"):
                st.caption("At each budget subtract the strongest available reference from the lower accuracy of the two prototypes. "
                           "Positive means both prototypes beat every displayed paper control. This family comparison is exploratory.")
                key = ["condition", "budget", "seed", "annotation_sha256"]
                ablation = "root_global" if candidate == "root_local" else "global"
                local_global = block[block.reference.eq(ablation)].set_index(key)
                ceiling = block[block.reference.eq(first_ref)].set_index(key)
                family = local_global[["candidate_accuracy", "reference_accuracy"]].min(axis=1).sub(ceiling.reference_accuracy).round(6)
                if scope == "100–400":
                    family = family[family.index.get_level_values("budget") <= 400]
                simultaneous = family.groupby(level="condition").agg(
                    Budgets="count", Wins=lambda d: d.gt(0).sum(), Ties=lambda d: d.eq(0).sum(),
                    **{"Mean gain (pp)": "mean"})
                st.dataframe(simultaneous.reindex([c for c in conditions if c in simultaneous.index])
                             .rename(index=conditions).round(3), width="stretch")
        with st.expander("Reference coverage at each budget"):
            coverage = block[block.condition.eq(condition) & block.budget.isin(points.index)].copy()
            coverage["Reference"] = coverage.reference.map(name)
            st.dataframe(coverage.pivot(index="Reference", columns="budget", values="reference_accuracy").round(2),
                         width="stretch")


def show():
    st.title("Paired NPC experiments")
    view = st.segmented_control(
        "View",
        ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
        default="Accuracy",
        selection_mode="single",
    )
    selected = st.selectbox(
        "Experiment", list(ARMS), index=list(ARMS).index("Class prototypes")
    )
    methods, default_ref = ARMS[selected]
    if view == "Pseudocode":
        sections = (HERE / "NPC_PAIRED_METHODS.md").read_text().split("\n## ")
        st.markdown(sections[0])
        section = next(x for x in sections[1:] if x.splitlines()[0] == selected)
        st.markdown("## " + section)
        with st.expander("Pilot inventory"):
            st.markdown((HERE / "NPC_PAIRED_PILOTS.md").read_text())
        return
    grids = ["100–400 labels · seeds 80–82", "400–2,000 labels · seeds 77–79"]
    if (TRANSFER / "paired.csv").is_file():
        grids.append("Cross-dataset · 100–1,400 labels")
    grid = st.radio("Confirmation grid", grids, index=len(grids)-1 if len(grids)==3 else 0,
                    horizontal=True) if selected == "Class prototypes" else None
    if grid == "Cross-dataset · 100–1,400 labels":
        prototype_transfer(view)
        return
    small = grid == grids[0]
    if small:
        st.caption(
            "The 12 symmetric-noise cells were specified before scoring seeds 80–82. The other 16 cells are secondary."
        )
    candidate = methods[0]
    filename = "npc_low_budget.csv" if small else "npc_paired_trials.csv"
    pairs = pd.read_csv(HERE / filename)
    conditions = list(CONDITIONS)
    if (
        selected == "Degree-weighted acquisition"
        and st.radio(
            "Settings",
            ["Primary · noisy, 800–2,000 labels", "All budgets and conditions"],
            horizontal=True,
        )
        == "Primary · noisy, 800–2,000 labels"
    ):
        conditions = [condition for condition in conditions if condition != "clean"]
        pairs = pairs[pairs.condition.isin(conditions) & pairs.budget.ge(800)]
    if (
        small
        and st.radio(
            "Settings",
            ["Primary · symmetric noise", "All noise conditions"],
            horizontal=True,
        )
        == "Primary · symmetric noise"
    ):
        conditions = ["sym30", "sym40", "sym50"]
        pairs = pairs[pairs.condition.isin(conditions)]
    cols = [f"{m}_pct" for m in methods]
    scores = pairs.groupby(["condition", "budget"], sort=False)[cols].mean()
    st.caption(
        f"CIFAR-100 BYOL · 10,000 test images · seeds {min(pairs.seed)}–{max(pairs.seed)} · {len(scores)} settings · zero clean rechecks"
    )
    if selected == "Class prototypes":
        st.caption(
            "Released NPC measures the full predictor change. Hellinger · global metric isolates the local covariance. "
            "Weighted NPC has its own paired acquisition trajectory."
        )
        candidate = st.selectbox(
            "Prediction rule",
            ["proto_root_local", "weighted_root_local", "proto_local"],
            format_func=NAMES.get,
        )
        default_ref = {
            "proto_root_local": "proto_root_global",
            "weighted_root_local": "weighted_root_global",
            "proto_local": "proto_global",
        }[candidate]
    ref = default_ref
    if view == "Accuracy vs. reference":
        ref = st.selectbox(
            "Reference",
            methods,
            index=methods.index(default_ref),
            format_func=NAMES.get,
        )
    delta = scores[candidate + "_pct"].sub(scores[ref + "_pct"]).round(8)
    per_seed = (
        pairs.assign(gain=pairs[candidate + "_pct"] - pairs[ref + "_pct"])
        .groupby("seed")
        .gain.mean()
    )
    if view == "Accuracy vs. reference":
        st.write(
            f"**{NAMES[candidate]} vs. {NAMES[ref]}** · {delta.mean():+.2f} pp · "
            f"{int((delta > 0).sum())}/{len(scores)} wins · {int((delta >= 1).sum())}/{len(scores)} gains of at least 1 pp."
        )
        st.caption(
            "Mean paired gain by seed · "
            + " · ".join(f"{seed} {d:+.2f} pp" for seed, d in per_seed.items())
        )
    if view == "Accuracy":
        curve_panel, scorecard = st.tabs(["Learning curves", "Scorecard"])
        with scorecard:
            budgets = sorted(pairs.budget.unique())
            budget = st.selectbox(
                "Acquired labels for comparison", budgets, index=len(budgets) - 1
            )
            frame = scores.xs(budget, level="budget").reindex(conditions)
            st.dataframe(
                frame.rename(
                    index=CONDITIONS, columns={m + "_pct": NAMES[m] for m in methods}
                ).round(2),
                width="stretch",
            )
    else:
        curve_panel = st.container()
    with curve_panel:
        condition = st.selectbox(
            "Noise condition",
            conditions,
            index=conditions.index("sym50"),
            format_func=CONDITIONS.get,
        )
        chart = scores.loc[condition].copy()
        if view == "Accuracy vs. reference":
            chart = chart.sub(chart[ref + "_pct"], axis=0)
        chart = chart.rename(columns={m + "_pct": NAMES[m] for m in methods})
        displayed = st.multiselect(
            "Curves",
            methods,
            default=list(dict.fromkeys([candidate, ref, "npc"])),
            format_func=NAMES.get,
        )
        if displayed:
            st.line_chart(
                chart[[NAMES[m] for m in displayed]],
                x_label="Acquired labels",
                y_label="Paired difference (pp)"
                if view == "Accuracy vs. reference"
                else "Test accuracy (%)",
            )
        st.dataframe(chart.round(2), width="stretch")
    st.subheader(f"All {len(scores)} paired settings")
    all_cells = (
        delta if view == "Accuracy vs. reference" else scores[candidate + "_pct"]
    )
    st.dataframe(
        all_cells.unstack().reindex(conditions).rename(index=CONDITIONS).round(2),
        width="stretch",
    )
    with st.expander("Individual seed pairs"):
        seed_rows = pairs[["condition", "budget", "seed", *cols]].copy()
        seed_rows.insert(
            3,
            "Paired gain (pp)",
            (pairs[candidate + "_pct"] - pairs[ref + "_pct"]).round(2),
        )
        st.dataframe(
            seed_rows.rename(columns={m + "_pct": NAMES[m] for m in methods}),
            hide_index=True,
        )
    st.download_button(
        "Download all paired accuracies",
        pairs.to_csv(index=False),
        filename,
        mime="text/csv",
    )


if __name__ == "__main__":
    show()
