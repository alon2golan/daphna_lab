"""Paired adaptive target-weight study on the original MaxHerding acquisition pool."""
import pandas as pd
import streamlit as st

ADAPTIVE_FILES = {
    "density/accuracy.csv": ["radius_degree", "sqrt_radius_degree"],
    "partition/accuracy.csv": ["partition_population", "partition_uniform"],
    "information/accuracy.csv": ["linear_vopt", "neighbor_vopt"],
}
ADAPTIVE_NAMES = {
    "radius_degree":"Radius neighbor count",
    "sqrt_radius_degree":"Square-root radius neighbor count",
    "partition_population":"Match cluster population shares",
    "partition_uniform":"Match equal cluster shares",
    "linear_vopt":"Variance reduction · image features",
    "neighbor_vopt":"Variance reduction · neighbor-mean features",
}
REQUIRED = ("maxherding", "uherding", "bootstrap")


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
    candidate = st.selectbox("Weight for paired results", list(ADAPTIVE_NAMES), format_func=names.get, key="adaptive_scorecard_candidate")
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
            observed = data[data.method.eq(candidate) & data.budget.between(400, 2000)]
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
