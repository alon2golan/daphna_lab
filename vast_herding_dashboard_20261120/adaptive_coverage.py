"""Paired adaptive target-weight study on the original MaxHerding acquisition pool."""
import pandas as pd
import streamlit as st

ADAPTIVE_FILES = {
    "density/accuracy.csv": ["radius_degree", "sqrt_radius_degree"],
    "partition/accuracy.csv": ["partition_population", "partition_uniform"],
    "partition/static_accuracy.csv": ["partition_static"],
    "information/accuracy.csv": ["linear_vopt", "neighbor_vopt"],
    "saturation/accuracy.csv": ["open_target", "sqrt_open_target"],
    "support/accuracy.csv": ["uncovered_support", "vote_discount_support"],
    "partition/posterior/native_accuracy.csv": ["posterior_variance", "count_variance"],
}
ADAPTIVE_NAMES = {
    "radius_degree":"Radius neighbor count",
    "sqrt_radius_degree":"Square-root radius neighbor count",
    "open_target":"Open targets only",
    "sqrt_open_target":"Square-root count on open targets",
    "partition_population":"Match cluster population shares",
    "partition_uniform":"Match equal cluster shares",
    "partition_static":"Fixed inverse cluster size",
    "linear_vopt":"Variance reduction · image features",
    "neighbor_vopt":"Variance reduction · neighbor-mean features",
    "uncovered_support":"Radius support · uncovered targets",
    "vote_discount_support":"Radius support · discounted by vote margin",
    "posterior_variance":"Cluster class-proportion variance",
    "count_variance":"Cluster variance · count-only control",
}
REQUIRED = ("maxherding", "uherding", "bootstrap")


def include_1nn_checkpoints(data, directory):
    identity = ["condition", "method", "budget", "seed", "annotation_sha256", "membership_key"]
    early = []
    for filename, arms in ADAPTIVE_FILES.items():
        path = directory / filename.replace("accuracy.csv", "one_nn.csv")
        if path.is_file():
            rows = pd.read_csv(path, usecols=[*identity, "one_nn"])
            if rows.isna().any().any() or not rows.method.isin(arms).all() or not rows.seed.eq(0).all():
                raise ValueError(f"Invalid independent 1NN export {filename}")
            early.append(rows)
    if not early:
        return data
    paired = data.merge(pd.concat(early, ignore_index=True), how="outer", on=identity,
                        validate="one_to_one", suffixes=("", "_early"))
    if paired.duplicated(["condition","method","budget"]).any() or (
        paired.one_nn.sub(paired.one_nn_early).abs().gt(.021).any()
    ):
        raise ValueError("Independent 1NN results differ from the native acquisition history")
    pool = data[data.method.eq("maxherding")]
    same_draw = ["condition","budget","seed","annotation_sha256"]
    if len(paired.merge(pool[same_draw], on=same_draw, validate="many_to_one")) != len(paired):
        raise ValueError("Unmatched 1NN annotation condition or budget")
    if paired[paired.budget.eq(100)].groupby("condition").membership_key.nunique().gt(1).any():
        raise ValueError("The first 1NN acquisition histories differ")
    paired["one_nn"] = paired.one_nn.combine_first(paired.one_nn_early)
    return paired.drop(columns="one_nn_early")


def condition_results(frame, metric, candidates, conditions):
    scores = frame[frame.budget.between(400, 2000)].pivot(index=["condition", "budget"], columns="method", values=metric)
    output = []
    for candidate in candidates:
        for condition in conditions:
            subset = scores.loc[condition].reindex(columns=[candidate, *REQUIRED, "js"]).dropna()
            deltas = subset[list(REQUIRED) + ["js"]].rsub(subset[candidate], axis="index").round(8)
            wins, gains = deltas.gt(0).sum(), deltas.mean()
            comparable = len(subset)
            passed = gains.loc[list(REQUIRED)].ge(0.5-1e-10).all() and wins.loc[list(REQUIRED)].ge(14).all()
            record = dict(candidate=candidate, condition=condition, pairs=comparable,
                          joint=int(deltas[list(REQUIRED)].gt(0).all(axis=1).sum()),
                          result=("Meets criterion" if passed else "Below criterion") if comparable==17 else "Pending")
            for ref in [*REQUIRED, "js"]:
                record[f"{ref}_gain"] = gains[ref]
                record[f"{ref}_wins"] = int(wins[ref])
                record[f"{ref}_ties"] = int(deltas[ref].eq(0).sum())
            output.append(record)
    return pd.DataFrame(output)


def adaptive_scorecard(data, names, metrics, conditions, condition_name, probcover_path):
    st.subheader("Adaptive weights by annotation condition")
    metric = st.selectbox("Scorecard readout", list(metrics), format_func=metrics.get, key="adaptive_scorecard_metric")
    st.caption("The primary readout is the 300-epoch neural classifier. Cosine 1NN is a separate evaluation of the same purchases. Each fixed condition contributes 17 paired budgets from 400 to 2,000 labels. A condition meets the threshold at a mean gain of at least 0.50 percentage points and at least 14 strict wins against each required reference.")
    results = condition_results(data, metric, ADAPTIVE_NAMES, conditions)
    summary = []
    for method, rows in results.groupby("candidate", sort=False):
        met = rows.loc[rows.result.eq("Meets criterion"), "condition"].map(condition_name).tolist()
        summary.append({"Weight": names[method], "Complete conditions": f"{rows.pairs.eq(17).sum()} / {len(rows)}",
                        "Conditions meeting criterion": ", ".join(met) if met else "—",
                        "Budgets beating all three": f"{rows.joint.sum()} / {rows.pairs.sum()}"})
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    candidate = st.selectbox("Weight for paired results", list(ADAPTIVE_NAMES), index=list(ADAPTIVE_NAMES).index("sqrt_radius_degree"), format_func=names.get, key="adaptive_scorecard_candidate")
    displayed = []
    for _, row in results[results.candidate.eq(candidate)].iterrows():
        out = {"Condition":condition_name(row.condition), "Pairs":f"{row.pairs} / 17"}
        for ref in [*REQUIRED, "js"]:
            out[names[ref]] = f"{row[ref+'_gain']:+.2f} · {row[ref+'_wins']}W / {row[ref+'_ties']}T" if row.pairs else "Pending"
        out["Budgets beating all three"] = f"{row.joint} / {row.pairs}"
        out["Result"] = row.result
        displayed.append(out)
    st.caption("Each reference cell gives mean gain (pp), strict wins (W) and ties (T). Joint wins count budgets where the candidate beats MaxHerding, lab U-Herding and the original 1+u at the same time. Base JS is an additional reference.")
    st.dataframe(pd.DataFrame(displayed), hide_index=True, width="stretch")
    decision_file, checkpoints = st.columns(2)
    decision_file.download_button("Download condition scorecard", results.to_csv(index=False), "adaptive_"+metric+"_summary.csv", "text/csv")
    checkpoints.download_button("Download measured checkpoints", data.to_csv(index=False), "adaptive_native_checkpoints.csv", "text/csv")

    if probcover_path.is_file():
        with st.expander("Contextual comparison with plain ProbCover"):
            st.caption("Plain ProbCover uses the same pool, annotation draw, trainer and test set. Its radius-based acquisition rule and first purchases differ from MaxHerding. This comparison is reported separately from the target-weight ablation.")
            reference = pd.read_csv(probcover_path).query("method == 'probcover'")
            pair_keys = ["condition", "budget", "seed", "annotation_sha256"]
            observed = data[data.method.eq(candidate) & data.budget.between(400, 2000)].dropna(subset=[metric])
            pairs = observed.merge(reference[pair_keys+[metric]], on=pair_keys, suffixes=("", "_probcover"), validate="one_to_one")
            if len(pairs) != len(observed):
                raise ValueError("ProbCover context uses different annotation draws or budgets")
            if pairs.empty:
                st.info("Waiting for candidate measurements.")
            else:
                pairs["gain"] = (pairs[metric] - pairs[metric+"_probcover"]).round(8)
                by_condition = pairs.groupby("condition").gain.agg(**{"Mean gain (pp)":"mean", "Wins":lambda v:v.gt(0).sum(),
                                                                     "Ties":lambda v:v.eq(0).sum(), "Pairs":"count"}).reset_index()
                by_condition["condition"] = by_condition.condition.map(condition_name)
                st.dataframe(by_condition.rename(columns={"condition":"Noise condition"}).round(3), hide_index=True, width="stretch")


def partition_pilot(directory, names, condition_name):
    seeds = [20261221, 20261222]
    files = [directory / f"small_{seed}.csv" for seed in seeds]
    if not all(path.is_file() for path in files):
        return
    with st.expander("Cluster share ablation · two 5,000-image pools · cosine 1NN"):
        st.caption("Each pool has its own fixed partition and matching first 100 purchases. Synthetic noise draws vary across pools. The human condition uses the fixed aligned CIFAR-100N labels. The two pools overlap by 531 training images and share the 10,000 clean test images.")
        data = pd.concat([pd.read_csv(path) for path in files])
        keys = ["pool_seed", "pool_sha256", "condition", "budget"]
        candidate_ids = ["partition_population", "partition_uniform"]
        display_names = names
        static = [directory / f"static_{seed}.csv" for seed in seeds]
        if all(path.is_file() for path in static):
            extra = pd.concat([pd.read_csv(path) for path in static])
            data = data.merge(extra[keys + ["partition_static"]], on=keys, validate="one_to_one")
            candidate_ids.append("partition_static")
            st.markdown(r"The fixed inverse-size ablation uses $\omega_j=N/(G n_g)$ for each target in cluster $g$. Unlike the two adaptive weights, its value stays fixed after the shared first batch.")
        if len(data) != 400 or data.duplicated(keys).any() or data.isna().any().any():
            raise ValueError("Incomplete 5,000-image-pool cluster study")
        weight, ref = st.columns(2)
        candidate = weight.selectbox("Cluster weight", candidate_ids, format_func=display_names.get, key="adaptive_small_partition")
        options = [m for m in ["maxherding", "bootstrap", *candidate_ids] if m != candidate]
        reference = ref.selectbox("Small-pool reference", options, format_func=display_names.get, key="adaptive_small_reference")
        pairs = data.loc[data.budget.between(400, 2000)].copy()
        pairs["gain"] = (pairs[candidate] - pairs[reference]).round(8)
        stats = {"Mean gain (pp)":"mean", "Wins":lambda v:v.gt(0).sum(), "Ties":lambda v:v.eq(0).sum(), "Pairs":"count"}
        pooled = pairs.groupby("pool_seed").gain.agg(**stats).reset_index()
        st.dataframe(pooled.rename(columns={"pool_seed":"Pool"}).round(3), hide_index=True, width="stretch")
        split = pairs.groupby(["pool_seed", "condition"]).gain.agg(**stats).reset_index()
        split["condition"] = split.condition.map(condition_name)
        st.dataframe(split.rename(columns={"pool_seed":"Pool", "condition":"Noise condition"}).round(3), hide_index=True, width="stretch")
        st.download_button("Download paired 5,000-image cluster results", data.to_csv(index=False), "small_partition_results.csv", "text/csv")

    posterior = directory / "posterior/summary.csv"
    if posterior.is_file():
        with st.expander("Cluster label uncertainty · two fresh 5,000-image pools · cosine 1NN"):
            st.caption("Each pool has its own 100-way spherical partition and fresh synthetic annotation draws. Four weights isolate the effects of class disagreement and purchased count in each cluster. The full-pool tables above use the neural classifier and 1NN on a separate set of histories.")
            summary = pd.read_csv(posterior)
            labels = {**names, "posterior_reduction":"One-purchase variance reduction", "count_reduction":"Count-only reduction"}
            domains = list(summary.domain.unique())
            domain = st.selectbox("Posterior pilot condition", domains, index=domains.index("overall"),
                                  format_func=lambda d: {"overall":"All settings", "all_symmetric":"All symmetric", "all_asymmetric":"All asymmetric"}.get(d, condition_name(d)), key="adaptive_posterior_domain")
            table = summary[summary.domain.eq(domain)].drop(columns="domain").copy()
            table["method"] = table.method.map(labels)
            table["reference"] = table.reference.map(labels)
            st.dataframe(table.rename(columns={"seed":"Pool", "method":"Weight", "reference":"Reference", "mean_pp":"Mean gain (pp)",
                                                "wins":"Wins", "ties":"Ties", "budgets":"Pairs"}).round(3), hide_index=True, width="stretch")
            st.download_button("Download posterior pilot comparisons", posterior.read_bytes(), "posterior_pilot_summary.csv", "text/csv")


def density_confirmation(directory, names, metrics, condition_name):
    path = directory / "density/confirmation/accuracy.csv"
    if not path.exists():
        return
    with st.expander("Square-root radius count · two classifier and noise replications"):
        st.caption("Each arm uses the same pool, annotations and neural head seed within a replication. Evaluate at 400, 800, 1,200, 1,600 and 2,000 purchases. The clean and fixed human annotations are reused. For synthetic settings, both the annotation draw and head seed change between replications.")
        metric = st.selectbox("Density replication readout", list(metrics), format_func=metrics.get, key="adaptive_density_repl_metric")
        reference = st.selectbox("Density replication reference", list(REQUIRED), format_func=names.get, key="adaptive_density_repl_ref")
        measured = pd.read_csv(path)
        keys = ["replicate", "seed", "condition", "budget", "annotation_sha256"]
        query = measured[measured.method.eq("sqrt_radius_degree")]
        comparison = measured[measured.method.eq(reference)]
        paired = query.merge(comparison[keys+[metric, "membership_key"]], on=keys, validate="one_to_one", suffixes=("", "_ref"))
        if paired.empty:
            st.info("Waiting for matching candidate and reference checkpoints.")
            return
        paired["Gain (pp)"] = (paired[metric]-paired[metric+"_ref"]).round(8)
        unique = paired
        if metric == "one_nn":
            unique = paired.drop_duplicates(["condition", "budget", "annotation_sha256", "membership_key", "membership_key_ref"])
            st.caption("The overall 1NN summary counts identical candidate and reference histories once. The two neural seeds do not change 1NN for a fixed labeled set.")
        gain = unique["Gain (pp)"]
        st.markdown(f"**Across matched checkpoints** · {gain.mean():+.3f} pp · {gain.gt(0).sum()} strict wins · {gain.eq(0).sum()} ties · {len(gain)} pairs")
        per_setting = paired.groupby(["seed", "condition"], sort=False)["Gain (pp)"].agg(**{
            "Mean gain (pp)":"mean", "Wins":lambda v:v.gt(0).sum(), "Ties":lambda v:v.eq(0).sum(), "Pairs":"count"
        }).reset_index()
        per_setting["condition"] = per_setting.condition.map(condition_name)
        st.dataframe(per_setting.rename(columns={"seed":"Head seed", "condition":"Noise condition"}).round(3), hide_index=True, width="stretch")
        st.download_button("Download density replication checkpoints", path.read_bytes(), "density_replication_accuracy.csv", "text/csv")
