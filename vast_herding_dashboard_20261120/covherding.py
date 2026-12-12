from pathlib import Path

import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import graph_variance, recent_acquisitions
from vast_herding_dashboard_20261120 import omega_study as ui


# Names are local to this page so existing legends retain their original wording.
ARMS = {
    "uncovered_support": "Uncovered-neighbor MaxHerding",
    "inner_bootstrap_support": "Uncertainty-weighted neighbors",
    "outer_bootstrap_support": "Uncertainty-weighted center",
    "uherding": "U-Herding (full pool)",
    "maxherding": "MaxHerding",
    "probcover": "ProbCover",
    "npc": "Netta NPC",
    "weighted_npc": "Netta Weighted NPC",
}
STYLES = {
    ARMS["npc"]: ("#332288", "solid", "star"),
    ARMS["weighted_npc"]: ("#008899", "solid", "x"),
    ARMS["probcover"]: ("#CB402D", "solid", "triangle-down"),
    ARMS["uncovered_support"]: ("#0072B2", "solid", "circle"),
    ARMS["inner_bootstrap_support"]: ("#E69F00", "solid", "diamond"),
    ARMS["outer_bootstrap_support"]: ("#A33FA1", "solid", "triangle-up"),
    ARMS["uherding"]: ("#009E73", "solid", "cross"),
    ARMS["maxherding"]: ("#808080", "solid", "square"),
}
FILES = {
    "adaptive_coverage/published_npc/accuracy.csv": ["npc", "weighted_npc"],
    "all_label/probcover_native.csv": ["probcover"],
    "results/accuracy.csv": ["maxherding", "uherding"],
    "adaptive_coverage/support/accuracy.csv": ["uncovered_support"],
    "adaptive_coverage/uncertain_uncovered/accuracy.csv": ["inner_bootstrap_support", "outer_bootstrap_support"],
}


def measurements():
    parts = []
    for path, methods in FILES.items():
        df = pd.read_csv(ui.DATA / path)
        parts.append(df[df.method.isin(methods) & df.budget.between(100, 2000)])
    data = pd.concat(parts, ignore_index=True)
    keys = ["condition", "budget", "seed"]
    groups = data.groupby(keys)
    if (len(groups) != 200 or not groups.method.nunique().eq(len(ARMS)).all()
            or not groups.annotation_sha256.nunique().eq(1).all()
            or data.duplicated(keys + ["method"]).any() or data[["mlp", "one_nn"]].isna().any().any()):
        raise ValueError("Incomplete or mismatched CovHerding comparisons")
    return data


ENCODERS = {"BYOL": "byol", "Barlow Twins": "barlow", "MoCo v2+": "moco", "SimCLR": "simclr", "ImageNet50 · BYOL": "imagenet50"}
FAMILIES = {"gaussian": "Gaussian", "radius": "Radius", "hybrid": "Original hybrid", "literal": "Kernel-weighted radius"}
VARIANTS = {"count": "plain", "inner_bootstrap": "neighbors · bootstrap", "outer_bootstrap": "center · bootstrap",
            "inner_lc5": "neighbors · 5-NN", "outer_lc5": "center · 5-NN"}
NAMES = {**ARMS, **{f"{f}_{v}": f"{family} · {variant}" for f, family in FAMILIES.items()
                    for v, variant in VARIANTS.items()}}
NEW_METHODS = {
    "local_ball": "MaxHerding · local ball",
    "density_vote": "MaxHerding · density vote",
    "radius_outer_bootstrap_exp": "Radius · center bootstrap · exponential",
    "radius_outer_bootstrap_log": "Radius · center bootstrap · logarithmic",
}
NAMES.update(NEW_METHODS)
STYLES.update({NEW_METHODS[m]: style for m, style in zip(NEW_METHODS, [
    ("#174F8C", "solid", "star"), ("#A33D5C", "solid", "hexagon"),
    ("#92392C", "solid", "triangle-up"), ("#5D337D", "solid", "triangle-down")])})
NEW_STUDY = "local_ball_20261211"
GROUPS = ["Original comparisons", "ProbCover", "MaxHerding"]

FAMILY_COLORS = {"gaussian": "#375A9E", "radius": "#A5511F", "hybrid": "#307E54", "literal": "#8A549E"}
PLACEMENT_MARKERS = {"count": "square", "inner_bootstrap": "circle", "outer_bootstrap": "diamond",
                     "inner_lc5": "triangle-up", "outer_lc5": "triangle-down"}
for family, color in FAMILY_COLORS.items():
    for placement, marker in PLACEMENT_MARKERS.items():
        STYLES[NAMES[f"{family}_{placement}"]] = (color, "solid", marker)


def encoder_results(encoder):
    base = ui.DATA / "adaptive_coverage"
    frames = []
    if encoder == "byol":
        frames.append(measurements())
    path = base / "split_20261208/exports" / encoder / "accuracy.csv"
    if path.exists():
        # Compare heads fitted within the same campaign, including its references.
        frames = [pd.read_csv(path)]
    elif encoder == "barlow":
        archived = pd.read_csv(base / "barlow_transfer/accuracy.csv")
        frames.append(archived[archived.method.isin(ARMS)])
    candidates = ui.DATA / NEW_STUDY / "candidate_accuracy.csv"
    if candidates.is_file():
        rows = pd.read_csv(candidates)
        rows = rows.loc[rows.bank.eq(encoder)].drop(columns="bank")
        if (not rows.method.isin(NEW_METHODS).all() or not rows.budget.isin(range(100,1401,100)).all()
                or not rows.seed.eq(0).all() or rows[["annotation_sha256","membership_key","mlp","one_nn"]].isna().any().any()):
            raise ValueError("Unexpected candidate checkpoint")
        frames.append(rows)
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    keys = ["method", "condition", "budget", "seed"]
    if frame.groupby(["condition","seed"]).annotation_sha256.nunique().gt(1).any():
        raise ValueError("Mismatched annotation vectors")
    if frame.groupby(keys)[["mlp","one_nn","membership_key"]].nunique().gt(1).any().any():
        raise ValueError("Conflicting archived checkpoint")
    return frame.groupby(keys, as_index=False, sort=False).first()


def matched_summary(data):
    rows = []
    keys = ["condition", "budget", "seed", "annotation_sha256"]
    for method in data.method.unique():
        family, _, variant = method.partition("_")
        original_refs = {"uncovered_support": ["maxherding", "probcover", "npc"],
                         "inner_bootstrap_support": ["uncovered_support", "maxherding"],
                         "outer_bootstrap_support": ["uncovered_support", "maxherding"],
                         "local_ball": ["maxherding"], "density_vote": ["maxherding"],
                         "radius_outer_bootstrap_exp": ["radius_outer_bootstrap"],
                         "radius_outer_bootstrap_log": ["radius_outer_bootstrap"]}
        if family not in FAMILIES and method not in original_refs:
            continue
        reference = "probcover" if family == "radius" else "maxherding"
        refs = [reference]
        if variant != "count":
            refs.append("uncovered_support" if family == "hybrid" else family+"_count")
        if variant.endswith("lc5"):
            placement = variant.split("_")[0]
            refs.append(placement+"_bootstrap_support" if family == "hybrid" else method.replace("lc5","bootstrap"))
        refs = original_refs.get(method, refs) + ["maxherding", "uherding", "probcover", "npc"]
        for ref in dict.fromkeys(refs):
            changed_first = method in ("local_ball", "density_vote")
            pair = data[(data.method==method)&(data.budget >= (100 if changed_first else 200))].merge(data[data.method==ref], on=keys, validate="one_to_one")
            for metric in ("mlp","one_nn"):
                delta = (pair[metric+"_x"]-pair[metric+"_y"]).round(6).dropna()
                if len(delta):
                    wins = delta.gt(0).groupby(pair.loc[delta.index,"condition"]).mean()
                    rows.append([NAMES[method], NAMES[ref], metric, len(delta), int((delta>0).sum()),
                                 round(delta.mean(),2), int((wins>.5).sum()), len(wins)])
    return pd.DataFrame(rows, columns=["Method","Reference","Evaluation","Paired budgets × conditions","Wins",
                                       "Mean gain (pp)","Conditions winning most available budgets","Paired conditions"])


def research_screen(bank, candidates, field):
    path = ui.DATA / NEW_STUDY / "candidate_screen.csv"
    if not candidates or not path.is_file():
        return
    scores = pd.read_csv(path)
    rows = scores[scores.bank.eq(bank) & scores.metric.eq(field) & scores.method.isin(candidates)].copy()
    if rows.empty:
        return
    rows["Result"] = ["Incomplete" if n < 14 else "Pass" if passed else "Below criterion"
                      for n, passed in zip(rows.paired, rows.passed)]
    labels = {"method":"Method", "condition":"Condition", "paired":"Paired budgets",
              "joint_wins":"Wins vs all three", "mean_joint_pp":"Mean vs best reference (pp)", "Result":"Result",
              "linear_paired":"Pairs vs linear", "linear_wins":"Wins vs linear", "linear_pp":"Mean vs linear (pp)"}
    rows["method"] = rows.method.map(NAMES)
    rows["condition"] = rows.condition.map(ui.condition_name)
    columns = [c for c in labels if c in rows and rows[c].notna().any()]
    st.subheader("New methods at 100–1,400 labels")
    st.caption("At each budget, the candidate must beat MaxHerding, full-pool U-Herding and ProbCover simultaneously. A condition passes with at least 12/14 strict wins and a mean gain of at least 0.50 points over the strongest reference at each budget. Curvature comparisons with the linear weight use the 13 budgets after the shared first 100.")
    st.dataframe(rows[columns].rename(columns=labels).round(3), hide_index=True, width="stretch")


BALANCED_ARMS = {"pc_balanced_coverage": "Balanced radius", "gaussian_balanced_coverage": "Balanced Gaussian"}
BALANCED_REFS = {"pc_calibrated": "Calibrated ProbCover", "probcover": "Fixed 0.65 ProbCover",
                 "maxherding": "MaxHerding", "uherding": "Classifier U-Herding"}
PILOT_BUDGETS = (100, 400, 800, 1400)


def balanced_pilot(bank, archive, field="mlp"):
    if bank not in ("byol", "simclr", "imagenet50"):
        return
    with st.expander("Calibrated, balanced coverage pilot", expanded=True):
        evaluation = "Primary native MLP" if field == "mlp" else "Secondary cosine 1NN"
        st.caption(f"{evaluation} at 100, 400, 800 and 1,400 labels. Each candidate must strictly beat the strongest "
                   "of fixed 0.65 ProbCover, calibrated ProbCover, full-pool classifier U-Herding and MaxHerding "
                   "at ≥3/4 budgets, with a mean gain ≥0.50 percentage points. Symmetric noise requires ≥3/4 rates. "
                   "All nominated members must pass each claimed setting.")
        file = "pilot_accuracy.csv" if field == "mlp" else "pilot_nearest.csv"
        if bank == "imagenet50":
            st.caption("ImageNet50 calibration returned 0.65. The fixed and calibrated ProbCover controls have the same labeled sets at all four budgets.")
        path = ui.DATA / "balanced_coverage_20261211" / file
        primary = ["clean", "sym20", "sym30", "sym40", "sym50"]
        secondary = ["asym40"] + ([] if bank == "imagenet50" else ["cifar100n"])
        arms = list(BALANCED_ARMS)
        refs = list(BALANCED_REFS)
        if not path.is_file():
            st.info(f"{evaluation} results are pending for this bank.")
            return
        pilot = pd.read_csv(path)
        pilot = pilot.loc[pilot.bank.eq(bank)]
        measured = pilot.method.value_counts()
        expected = len(PILOT_BUDGETS) * (len(primary) + len(secondary))
        st.caption("Verified checkpoints · " + " · ".join(
            f"{label} {measured.get(method, 0)}/{expected}"
            for method, label in {"pc_calibrated": BALANCED_REFS["pc_calibrated"], **BALANCED_ARMS}.items()))
        if not pilot.method.isin(arms).any():
            st.info(f"{evaluation} results are pending for this bank.")
            return
        historical = archive[archive.method.isin(refs) & archive.budget.isin(PILOT_BUDGETS)
                             & archive.condition.isin(primary + secondary)]
        data = pd.concat([historical, pilot], ignore_index=True)
        keys = ["condition", "budget", "seed", "method"]
        if (not data.method.isin(arms + refs).all() or not data.seed.eq(0).all()
                or not data.budget.isin(PILOT_BUDGETS).all() or not data.condition.isin(primary + secondary).all()
                or data[["annotation_sha256", "membership_key", field]].isna().any().any()
                or data.groupby("condition").annotation_sha256.nunique().gt(1).any()
                or data.groupby(keys)[[field, "membership_key"]].nunique().gt(1).any().any()):
            raise ValueError("Inconsistent matched calibrated coverage checkpoints")
        wide = (data.drop_duplicates(keys).pivot(index=["condition", "budget"], columns="method", values=field)
                .reindex(columns=arms + refs))
        choose = st.radio("Pilot conditions", ["Clean and symmetric", "Secondary checks"],
                          key="cov_balanced_regime", horizontal=True)
        conditions = primary if choose == "Clean and symmetric" else secondary
        grid = pd.MultiIndex.from_product([conditions, PILOT_BUDGETS], names=["condition", "budget"])
        wide = wide.reindex(grid)
        strongest = wide[refs].max(axis=1, skipna=False)
        direct = ["pc_calibrated", "maxherding"]
        worst_label = "Both members at the same budget"
        summary = []
        for cond in conditions:
            deltas = wide.loc[cond, arms].sub(strongest.loc[cond], axis=0).round(6)
            comparisons = [(arm, deltas[arm], ref) for arm, ref in zip(arms, direct)]
            comparisons.append((worst_label, deltas.min(axis=1, skipna=False), None))
            for name, gap, ref in comparisons:
                paired = gap.dropna()
                wins = int(paired.gt(0).sum())
                row = {"Condition": ui.condition_name(cond), "Member": BALANCED_ARMS.get(name, name),
                       "Paired budgets": f"{len(paired)}/4", "Wins vs all four": wins if len(paired) else None,
                       "Mean vs best (pp)": paired.mean()}
                if ref:
                    diffs = (wide.loc[cond, name] - wide.loc[cond, ref]).round(6).dropna()
                    row.update({"Direct control": BALANCED_REFS[ref], "Pairs vs direct": f"{len(diffs)}/4",
                                "Wins vs direct": int(diffs.gt(0).sum()) if len(diffs) else None,
                                "Mean vs direct (pp)": diffs.mean()})
                row["Result"] = ("Pending" if len(paired)<4 else "Pass" if wins>=3 and paired.sum().round(6)>=2
                                 else "Below criterion")
                summary.append(row)
        outcomes = pd.DataFrame(summary)
        if choose == "Clean and symmetric":
            symmetric = outcomes[outcomes.Condition.ne(ui.condition_name("clean"))]
            parts = []
            for member, rows in symmetric.groupby("Member", sort=False):
                measured = int(rows.Result.ne("Pending").sum())
                passed = int(rows.Result.eq("Pass").sum())
                parts.append(f"{member}: {passed} passed, {measured}/4 rates complete")
            st.caption("Symmetric 20–50% · " + " · ".join(parts))
        st.dataframe(outcomes.round(3), hide_index=True, width="stretch")
        st.caption("The both-members row compares the lower of the two accuracies with the strongest reference "
                   "at each budget. A joint win requires both members to win at that budget.")
        with st.expander(f"{evaluation} accuracy at each budget"):
            st.dataframe(wide.rename(columns={**BALANCED_ARMS, **BALANCED_REFS}).reset_index()
                         .rename(columns={"condition":"Condition","budget":"Budget"}), hide_index=True, width="stretch")


def barlow_replication(field):
    root = ui.DATA / "barlow_symmetric_confirmation_20261211"
    with st.expander("Barlow Twins · independent symmetric-noise draws"):
        if field == "mlp":
            path = root / "gate.csv"
            if path.is_file():
                st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
                return
            early = root / "early_mlp.csv"
            if not early.is_file():
                st.info("The native MLP replication is pending. Choose 1NN for results on the saved selections.")
                return
            data = pd.read_csv(early)
            members = {"Inner bootstrap": "inner", "Outer bootstrap": "outer", "Both simultaneously": "joint"}
            member = st.radio("MLP comparison", list(members), index=2, horizontal=True, key="cov_barlow_member")
            gap = members[member] + "_gain_upper_pp"
            st.caption("At 100, 400, 800 and 1,400 labeled images, compare with the best of MaxHerding, "
                       "classifier U-Herding, fixed-radius ProbCover and calibrated ProbCover. "
                       "Both simultaneously uses the weaker of the two candidates at each budget. "
                       "With any missing reference, ≤ marks an upper bound over the observed budgets.")
            table = []
            for (draw, condition), block in data.groupby(["draw", "condition"]):
                observed = block.dropna(subset=[gap])
                n = len(observed)
                exact = int(observed.reference_count.eq(4).sum())
                prefix = "≤ " if exact < n else ""
                table.append({"Draw": draw, "Condition": ui.condition_name(condition), "Member": member,
                              "Wins / observed budgets": f"{prefix}{int(observed[gap].gt(0).sum())}/{n}" if n else "Pending",
                              "Mean gain (pp)": f"{prefix}{observed[gap].mean():+.2f}" if n else "Pending",
                              "Budgets with all four references": f"{exact}/4"})
            st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
            return
        path = root / "early_nn.csv"
        if not path.is_file():
            st.info("The secondary 1NN readout is pending.")
            return
        data = pd.read_csv(path)
        refs = ["maxherding", "probcover", "pc_calibrated"]
        if data.query("draw > 0 and method == 'uherding'").shape[0] == 32:
            refs.append("uherding")
        label = "MaxHerding, fixed-radius and calibrated ProbCover"
        label += ", and classifier U-Herding" if "uherding" in refs else ". Classifier U-Herding is pending"
        st.caption(f"Across all draws, compare the weaker of the two hybrid methods with the strongest of {label}. "
                   "Budgets are 100, 400, 800 and 1,400. Draw 0 is the original experiment.")
        table = []
        for (draw, c), block in data[data.condition.str.startswith("sym")].groupby(["draw","condition"]):
            wide = block.pivot(index=["budget","annotation_sha256"],columns="method",values="one_nn")
            delta = (wide[["inner_bootstrap_support","outer_bootstrap_support"]].min(axis=1,skipna=False)
                     - wide[refs].max(axis=1,skipna=False)).round(6).dropna()
            table.append({"Noise draw":draw, "Condition":ui.condition_name(c), "Paired budgets":len(delta),
                          "Both win":int(delta.gt(0).sum()), "Mean gap (pp)":round(delta.mean(),3)})
        st.dataframe(pd.DataFrame(table),hide_index=True,width="stretch")


def family_screen(bank):
    folder = ui.DATA / "balanced_coverage_20261211"
    paths = [folder / name for name in ("family_ceiling.csv", "family_conditions.csv")]
    if not all(path.is_file() for path in paths):
        return
    with st.expander("Four coverage families vs. all three references", expanded=True):
        regime = st.selectbox("Noise regime", ["symmetric", "asymmetric", "clean"] +
            ([] if bank == "imagenet50" else ["fixed human"]), key="cov_family_regime")
        ceilings, scores = (pd.read_csv(path) for path in paths)
        ceilings = ceilings[ceilings.bank.eq(bank) & ceilings.regime.eq(regime)].copy()
        scores = scores[scores.bank.eq(bank) & scores.regime.eq(regime)].copy()
        st.caption("Uses every original variant on this bank. At each of 14 budgets (100–1,400), compare its native MLP "
                   "accuracy with the strongest of MaxHerding, full-pool classifier U-Herding and plain ProbCover. "
                   "The archived radius is fixed at 0.65. A setting passes with ≥12 strict wins and ≥0.50 percentage points "
                   "mean gain. Ties count as zero wins. Each bank uses one training seed.")
        st.markdown("**Best fixed variant in hindsight.** Choose one of five variants per family for the entire regime. "
                    "Rank by settings passed, then total wins, then mean gain. A family-wide claim requires every nominated "
                    "variant to pass on every claimed setting. This retrospective choice gives an optimistic bound.")
        ceilings["Family"] = ceilings.family.map(FAMILIES)
        ceilings["Variant"] = ceilings.method.map(NAMES)
        ceilings["Settings passed"] = [f"{int(p)}/{int(n)}" if pd.notna(p) else "Incomplete"
                                       for p, n in zip(ceilings.passed_rates, ceilings.rates)]
        ceilings["Variants passing every setting"] = [f"{int(p)}/{int(n)}" if pd.notna(n) else "Incomplete"
            for p, n in zip(ceilings.variants_passing_all, ceilings.complete_variants)]
        headings = {"joint_wins": "Joint wins", "paired": "Paired budgets", "mean_joint_pp": "Mean vs best (pp)"}
        st.dataframe(ceilings[["Family", "Variant", "Settings passed", "Variants passing every setting",
                              *headings]].rename(columns=headings).round(3), hide_index=True, width="stretch")
        family = st.selectbox("Inspect individual variants", list(FAMILIES), format_func=FAMILIES.get,
                              index=2, key="cov_family_detail")
        detail = scores[scores.family.eq(family)].copy()
        detail["Variant"] = detail.method.map(NAMES)
        detail["Condition"] = detail.condition.map(ui.condition_name)
        detail["Result"] = ["Incomplete" if not complete else "Pass" if passed else "Below criterion"
                            for complete, passed in zip(detail.complete, detail.passed)]
        st.dataframe(detail[["Variant", "Condition", *headings, "Result"]].rename(columns=headings).round(3),
                     hide_index=True, width="stretch")
        if bank == "barlow" and regime == "symmetric" and family == "hybrid":
            st.caption("In the original Barlow draw, the images selected by the center and neighbor bootstrap variants "
                       "had 1.98 and 1.62 percentage points fewer label errors at 40% symmetric noise, respectively, "
                       "and 1.50 and 1.26 points fewer at 50%. Each comparison uses the reference with the highest "
                       "MLP accuracy at that budget. This association comes from a single annotation draw.")
        choices = detail.method.drop_duplicates().tolist()
        defaults = [m for m in choices if "bootstrap" in m]
        members = st.multiselect("Variants that must win at the same budget", choices, default=defaults,
                                 format_func=NAMES.get, key=f"cov_joint_members_{family}")
        if members:
            source = ui.DATA / "adaptive_coverage/split_20261208/exports" / bank / "accuracy.csv"
            raw = pd.read_csv(source)
            references = ["probcover", "maxherding", "uherding"]
            paired = raw.loc[raw.condition.isin(detail.condition) & raw.budget.between(100,1400) & raw.seed.eq(0)]
            table = paired.pivot(index=["condition","budget","annotation_sha256"], columns="method", values="mlp")
            table = table[members + references].dropna()
            gap = (table[members].min(axis=1) - table[references].max(axis=1)).round(6)
            shared = gap.groupby(level="condition").agg(
                budgets="size", wins=lambda x:int(x.gt(0).sum()), mean="mean")
            shared.index = shared.index.map(ui.condition_name)
            st.caption("Each budget compares the lowest accuracy among the chosen variants with the highest accuracy among the three references. Every variant must win for the budget to count.")
            st.dataframe(shared.rename(columns={"budgets":"Paired budgets", "wins":"All variants win",
                         "mean":"Mean gap (pp)"}).round(3), width="stretch")


def curvature_results(data, field, calibrated=False):
    base = "radius_outer_bootstrap"
    methods = {base: "Linear", base + "_exp": "Exponential", base + "_log": "Logarithmic"}
    refs = ["maxherding", "uherding", "probcover"]
    conditions = ["clean", "sym20", "sym30", "sym40", "sym50"]
    if calibrated:
        refs.append("pc_calibrated")
    budgets = PILOT_BUDGETS if calibrated else range(100, 1401, 100)
    required_wins = 3 if calibrated else 12
    subset = data[data.method.isin([*methods, *refs]) & data.condition.isin(conditions)
                  & data.budget.isin(budgets) & data.seed.eq(0)]
    keys = ["condition", "budget", "seed", "annotation_sha256"]
    scores = subset.pivot(index=keys, columns="method", values=field).reindex(columns=[*methods, *refs])
    gains = scores[list(methods)].sub(scores[refs].max(axis=1, skipna=False), axis=0).round(6)
    gains.columns = methods.values()
    gains["All three simultaneously"] = gains.min(axis=1, skipna=False)
    result = []
    for condition in conditions:
        rows = gains.loc[gains.index.get_level_values("condition") == condition]
        for curve, values in rows.items():
            paired = values.dropna()
            wins = int(paired.gt(0).sum())
            n = len(paired)
            if n > len(budgets) or paired.index.get_level_values("budget").has_duplicates:
                raise ValueError("Multiple matched draws for one curvature budget")
            status = ("Pending" if n == 0 else "Incomplete" if n < len(budgets)
                      else "Pass" if wins >= required_wins and paired.mean().round(6) >= .5 else "Below criterion")
            result.append({"Condition": ui.condition_name(condition), "Curvature": curve,
                           "Wins / paired budgets": f"{wins}/{n}" if n else "—",
                           "Labeled-image budgets observed": f"{n}/{len(budgets)}",
                           "Mean vs strongest (pp)": paired.mean(), "Result": status})
    return pd.DataFrame(result)


def simclr_confirmation(field):
    path = ui.DATA / "simclr_curvature_confirmation_20261211/paired.csv"
    if not path.is_file():
        return
    with st.expander("SimCLR uncertainty curves · 40,000-image subpool and fresh noise", expanded=True):
        st.caption("This pool contains 40,000 of the original 45,000 eligible images. It uses a fresh "
                   "symmetric noise draw (seed 3), four budgets and the original clean test images. "
                   "At each budget the strongest reference is the best of MaxHerding, classifier U-Herding, "
                   "fixed-radius ProbCover and recalibrated ProbCover. The joint rows use the weakest selected "
                   "curve at each budget. The linear curve is the direct control for each nonlinear version.")
        data = pd.read_csv(path)
        base = "radius_outer_bootstrap"
        names = {base: "Linear", base + "_exp": "Exponential", base + "_log": "Logarithmic",
                 "both": "Both nonlinear curves", "all_three": "All three simultaneously"}
        best = field + "_best_reference_gain"
        linear = field + "_minus_" + base
        shared = data[data.candidate.isin([base,"both"])].pivot(index=["condition","budget"],columns="candidate",
                                                                values=[best,linear])
        shared = pd.DataFrame({k:shared[k].reindex(columns=[base,"both"]).min(axis=1,skipna=False)
                               for k in (best,linear)}).dropna().reset_index()
        data = pd.concat([data,shared.assign(candidate="all_three")],ignore_index=True)
        summary = data.groupby(["condition", "candidate"], as_index=False).agg(
            budgets=("budget", "nunique"), wins=(best, lambda v: v.gt(0).sum()),
            ties=(best, lambda v: v.eq(0).sum()), mean_pp=(best, "mean"), linear_pp=(linear, "mean"))
        summary["Condition"] = summary.condition.map(ui.condition_name)
        summary["Curve"] = summary.candidate.map(names)
        labels = {"budgets":"Budgets", "wins":"Wins vs strongest", "ties":"Ties vs strongest",
                  "mean_pp":"Mean vs strongest (pp)", "linear_pp":"Mean vs linear (pp)"}
        st.dataframe(summary[["Condition", "Curve", *labels]].rename(columns=labels).round(3),
                     hide_index=True, width="stretch")
        if field == "mlp":
            st.caption("A nonlinear curve qualifies at a rate with ≥3/4 wins, ≥0.50 points vs the strongest reference "
                       "and a positive mean gain over linear. The symmetric claim requires ≥3/4 rates. "
                       "Clean and fixed human labels are separate secondary conditions.")
        with st.expander("Differences at each labeled-image budget"):
            table = data[["condition", "candidate", "budget", best, linear]].copy()
            table["condition"] = table.condition.map(ui.condition_name)
            table["candidate"] = table.candidate.map(names)
            st.dataframe(table.rename(columns={"condition":"Condition", "candidate":"Curve", "budget":"Budget",
                         best:"Gain vs strongest (pp)", linear:"Gain vs linear (pp)"}).round(3),
                         hide_index=True, width="stretch")


def imagenet_anchor_screen(field):
    options = {"Nearest labeled image probability deficit": ui.DATA / "anchor_regret_20261211/paired.csv",
               "Local logit margin variation": ui.DATA / "local_margin_20261211/paired.csv"}
    options = {name: path for name, path in options.items() if path.is_file()}
    if not options:
        return
    with st.expander("ImageNet50 · change the last 100 U-Herding selections", expanded=True):
        if len(options) == 1:
            name = next(iter(options))
            st.markdown(f"**{name}**")
        else:
            name = st.radio("Final-batch weight", list(options), horizontal=True, key="cov_final_batch")
        st.caption("Each budget starts from its own verified U-Herding selections through budget minus 100. "
                   "Only the final batch changes. The four budgets describe four independent changes to the "
                   "archived acquisition history.")
        table = pd.read_csv(options[name])
        table["Condition"] = table.condition.map(ui.condition_name)
        candidate, control = ("candidate_mlp", "u_mlp") if field == "mlp" else ("candidate_1nn", "u_1nn")
        table["Gain vs U (pp)"] = (table[candidate] - table[control]).round(6)
        columns = {"budget":"Budget", candidate:"Candidate (%)", control:"U-Herding (%)"}
        if field == "mlp":
            columns.update({"strongest_reference":"Strongest reference", "gain_vs_best":"Gain vs strongest (pp)"})
            table["strongest_reference"] = table.strongest_reference.map(NAMES)
            st.caption("The strongest native MLP reference is chosen separately at each budget among MaxHerding, "
                       "classifier U-Herding, ProbCover, NPC and Weighted NPC.")
        st.dataframe(table[["Condition", *columns, "Gain vs U (pp)"]].rename(columns=columns).round(3),
                     hide_index=True, width="stretch")


def maxherding_geometry_trials(bank, field):
    if bank not in ("byol", "simclr", "imagenet50"):
        return
    studies = {"two_representative":"backup_coverage_20261211"}
    if bank != "byol":
        studies["consensus_target"] = "consensus_target_20261211"
    labels = {"consensus_target":"Consensus targets", "two_representative":"Two representatives"}
    keys = ["bank", "condition", "budget", "seed", "annotation_sha256"]
    conditions = ["clean", "sym20", "sym30", "sym40", "sym50"] + ([] if bank == "imagenet50" else ["cifar100n"])
    tables = []
    for arm, folder in studies.items():
        path = ui.DATA / folder / bank / "accuracy.csv"
        if path.is_file():
            rows = pd.read_csv(path)
            if (not rows.method.eq(arm).all() or not rows.bank.eq(bank).all() or not rows.seed.eq(0).all()
                    or not rows.budget.isin(PILOT_BUDGETS).all() or not rows.condition.isin(conditions).all()
                    or rows[keys + ["membership_key", field]].isna().any().any()):
                raise ValueError(f"Unexpected {arm} checkpoint for {bank}")
            if len(rows):
                tables.append(rows)
    if not tables:
        return
    control_path = ui.DATA / "balanced_coverage_20261211/pilot_accuracy.csv"
    control = pd.read_csv(control_path) if control_path.is_file() else pd.DataFrame(columns=keys+["method",field])
    control = control[control.bank.eq(bank) & control.method.isin(BALANCED_REFS) & control.seed.eq(0)
                      & control.condition.isin(conditions) & control.budget.isin(PILOT_BUDGETS)]
    candidates = pd.concat(tables)
    raw = candidates.pivot(index=keys, columns="method", values=field).reindex(columns=list(studies))
    refs = control.pivot(index=keys, columns="method", values=field).reindex(index=raw.index, columns=list(BALANCED_REFS))
    wide = raw.join(refs)
    if wide.index.droplevel("annotation_sha256").has_duplicates:
        raise ValueError("Geometry trials have different annotation vectors at one budget")
    strongest = refs.max(axis=1, skipna=False)
    gains = raw.sub(strongest, axis=0).round(6)
    if len(tables) == 2 and raw.notna().all(axis=1).any():
        gains["both"] = gains.min(axis=1, skipna=False)
    with st.expander("MaxHerding · consensus targets and two representatives"):
        st.caption("Same training pool and original classifiers at 100, 400, 800 and 1,400 labeled images. "
                   "Each gain uses the strongest of MaxHerding, classifier U-Herding, fixed-radius ProbCover "
                   "and calibrated ProbCover at the same budget. The joint gain uses the lower candidate accuracy. "
                   "Native MLP needs ≥3/4 strict wins and ≥0.50 mean percentage points. Cosine 1NN is secondary.")
        summary = []
        for condition in conditions:
            cond = gains.loc[gains.index.get_level_values("condition") == condition]
            for arm, values in cond.items():
                seen = values.dropna()
                wins = int(seen.gt(0).sum())
                n = len(seen)
                status = "Pending" if not n else "Incomplete" if n < 4 else "Complete"
                if n == 4 and field == "mlp":
                    status = "Pass" if wins >= 3 and seen.sum().round(6) >= 2 else "Below criterion"
                summary.append({"Condition": ui.condition_name(condition), "Method": labels.get(arm, "Both simultaneously"),
                                "Pairs / planned budgets": f"{n}/4", "Wins vs strongest": wins if n else None,
                                "Mean vs strongest (pp)": seen.mean(), "Result": status})
        st.dataframe(pd.DataFrame(summary).round(3), hide_index=True, width="stretch")
        with st.expander("Raw accuracy at each available labeled-image budget"):
            actual = wide.droplevel(["bank","seed","annotation_sha256"]).reset_index()
            actual["condition"] = actual.condition.map(ui.condition_name)
            st.dataframe(actual.rename(columns={"condition":"Condition", "budget":"Budget", **labels, **BALANCED_REFS})
                         .round(3), hide_index=True, width="stretch")


def imagenet_consensus_nn():
    folder = ui.DATA / "consensus_target_20261211/imagenet50"
    if not (folder/"exploratory_nn.csv").is_file():
        return
    with st.expander("Consensus targets · ImageNet50 1NN at all 14 budgets", expanded=True):
        raw = pd.read_csv(folder/"exploratory_nn.csv")
        cells = raw[raw.reference.eq("best_reference")].copy()
        assert not cells.duplicated(["condition","budget"]).any()
        cells["Condition"] = cells.condition.map(ui.condition_name)
        by_condition = cells.groupby("Condition", sort=False).one_nn_delta.agg(
            budgets="size", wins=lambda s:int(s.round(6).gt(0).sum()), mean="mean")
        st.caption("All methods use cosine 1NN on the original features. Each budget compares with the strongest "
                   "of MaxHerding, classifier U-Herding and ProbCover. The fixed and calibrated ProbCover "
                   "orders coincide on ImageNet50. This secondary analysis used 2,500 clean test images.")
        st.dataframe(by_condition.rename(columns={"budgets":"Budgets","wins":"Wins vs strongest",
                     "mean":"Mean vs strongest (pp)"}).round(3), width="stretch")
        ci = folder/"exploratory_clean_bootstrap.csv"
        if ci.is_file():
            intervals = pd.read_csv(ci)
            row = intervals[intervals.reference.eq("best_reference") & intervals.budget.eq("mean_14")].iloc[0]
            st.caption(f"Clean mean gap, 95% test-image resampling range [{row.low_pp:+.2f}, {row.high_pp:+.2f}] pp. "
                       "Each resample holds the acquisition orders fixed and reselects the strongest reference at each budget.")
        validation = folder / "validation_summary.csv"
        if validation.is_file():
            check = pd.read_csv(validation).query("reference == 'best_reference'").set_index("metric")
            check.index = check.index.map({"overall": "Each image equally", "macro": "Each class equally"})
            st.markdown("**Clean replication on held-out images**")
            st.caption("The same selected images and 14 budgets were evaluated on a second set of 6,427 images. "
                       "These images were excluded from acquisition and 1NN. The MLP used this set for checkpoint selection.")
            st.dataframe(check.rename(columns={"budget_count":"Budgets", "wins":"Wins vs strongest",
                         "mean_delta":"Mean gain (pp)", "ci_low":"95% lower (pp)", "ci_high":"95% upper (pp)"})
                         [["Budgets", "Wins vs strongest", "Mean gain (pp)", "95% lower (pp)", "95% upper (pp)"]]
                         .round(3), width="stretch")
            budgets = folder / "validation_nn.csv"
            if budgets.is_file():
                with st.expander("Clean held-out accuracy at each budget"):
                    details = pd.read_csv(budgets).query("reference == 'best_reference' and metric == 'overall'").copy()
                    details["strongest"] = details.strongest.map({**NAMES, **BALANCED_REFS})
                    st.dataframe(details[["budget", "accuracy", "strongest", "reference_accuracy", "delta"]].rename(columns={
                        "budget":"Labeled images", "accuracy":"Consensus targets (%)", "strongest":"Strongest reference",
                        "reference_accuracy":"Reference (%)", "delta":"Gain (pp)"}).round(3),
                        hide_index=True, width="stretch")
        condition = st.selectbox("Inspect 1NN budget differences", list(cells.condition.unique()),
                                 format_func=ui.condition_name,key="cov_consensus_full_nn_condition")
        block = cells[cells.condition.eq(condition)].sort_values("budget").copy()
        block["Strongest reference"] = block.selected_reference.map({**NAMES, **BALANCED_REFS})
        st.dataframe(block[["budget","one_nn","Strongest reference","reference_one_nn","one_nn_delta"]].rename(
            columns={"budget":"Labeled images","one_nn":"Consensus targets (%)","reference_one_nn":"Reference (%)",
                     "one_nn_delta":"Gain (pp)"}).round(3),hide_index=True,width="stretch")


def consensus_paper_assessment(bank):
    if bank == "byol":
        folder = ui.DATA / "consensus_1nn_confirmation_20261211"
        source = folder / "summary.csv"
        detail_path = folder / "paired.csv"
        default = "best_four"
    else:
        folder = ui.DATA / "consensus_target_20261211/imagenet50"
        expanded = (folder/"paper_all_summary.csv").is_file()
        prefix = "paper_all" if expanded else "paper"
        source = folder / (prefix+"_summary.csv")
        detail_path = folder / (prefix+"_nn.csv")
        default = "best_all_published" if expanded else "best_with_typiclust_and_npc"
    if not source.is_file():
        return
    names = {**NAMES, **BALANCED_REFS, "typiclust":"Released TypiClust",
             "released_uherding_byol":"Released adaptive U-Herding", "best_four":"Strongest of four controls",
             "released_uherding":"Released adaptive U-Herding", "best_all_published":"Strongest of eight controls",
             "best_six":"Strongest including TypiClust and released U-Herding",
             "best_with_typiclust":"Strongest including TypiClust",
             "best_with_typiclust_and_npc":"Strongest including TypiClust and NPC"}
    with st.expander("Consensus targets · published controls on clean cosine 1NN", expanded=True):
        summary = pd.read_csv(source)
        if bank == "byol":
            condition = st.selectbox("CIFAR-100 BYOL assessment", list(summary.condition.unique()),
                                     format_func=ui.condition_name, key="cov_byol_assessment")
            summary = summary[summary.condition.eq(condition)].copy()
            ci = folder / "intervals.csv"
            if ci.is_file():
                bounds = pd.read_csv(ci)[["sample", "condition", "reference", "low_pp", "high_pp"]]
                summary = summary.merge(bounds, on=["sample", "condition", "reference"], validate="one_to_one")
            summary["Split"] = summary["sample"].map({"test":"Official test (10,000)", "validation":"Held-out (5,000)"})
            st.caption("Clean test cosine 1NN is the prospective CIFAR-100 BYOL endpoint. The candidate must beat the strongest of the four "
                       "matched controls in ≥12/14 budgets with ≥0.50 mean percentage points. TypiClust and "
                       "released adaptive U-Herding are additional controls. Symmetric and fixed human labels "
                       "are secondary. The held-out assessment and paired test-image intervals use clean labels.")
        else:
            summary = summary[summary.metric.eq("overall")].rename(columns={"win_count":"wins", "mean_gain":"mean_pp",
                                                                         "ci_low":"low_pp", "ci_high":"high_pp"})
            summary["Split"] = summary.split.map({"official_test":"Official test (2,500)", "held_out_train":"Held-out (6,427)"})
            st.caption("ImageNet50 BYOL. All selections, including released TypiClust and NPC, use the same "
                       "cosine 1NN readout. Each image counts equally.")
            if expanded:
                st.caption("The eight controls include released adaptive U-Herding and Weighted NPC. The two "
                           "ProbCover radius choices produce the same selections on ImageNet50. The intervals use "
                           "2,000 paired test-image resamples within classes, reselecting the strongest reference "
                           "at each budget in each resample.")
        summary["Reference"] = summary.reference.map(names)
        summary = summary.sort_values("reference", key=lambda x: x.ne(default), kind="stable")
        cols = {"wins":"Wins", "ties":"Ties", "budgets":"Budgets", "mean_pp":"Mean gain (pp)",
                "low_pp":"95% lower", "high_pp":"95% upper"}
        cols = {k:v for k,v in cols.items() if k in summary}
        st.dataframe(summary[["Split","Reference",*cols]].rename(columns=cols).round(3), hide_index=True, width="stretch")
        if detail_path.is_file():
            with st.expander("Inspect published-control results by labeled-image budget"):
                options = summary.reference.drop_duplicates().tolist()
                ref = st.selectbox("Consensus target reference", options, index=options.index(default),
                                   format_func=names.get, key="cov_paper_ref_" + bank)
                details = pd.read_csv(detail_path)
                if bank == "byol":
                    details = details[details.condition.eq(condition)].rename(columns={"sample":"split",
                        "one_nn":"candidate", "reference_one_nn":"reference_accuracy", "delta_pp":"gain",
                        "selected_reference":"winner"})
                else:
                    details = details[details.metric.eq("overall")]
                details = details[details.reference.eq(ref)].copy()
                details["split"] = details.split.map({"test":"Official test", "validation":"Held-out",
                                                       "official_test":"Official test", "held_out_train":"Held-out"})
                details["winner"] = details.winner.map(names)
                labels = {"split":"Split", "budget":"Labeled images", "winner":"Reference at budget",
                          "candidate":"Consensus targets (%)", "reference_accuracy":"Reference (%)", "gain":"Gain (pp)"}
                st.dataframe(details[list(labels)].rename(columns=labels).round(3), hide_index=True, width="stretch")


def consensus_probcover(bank, archive, field):
    folder = ui.DATA / "consensus_probcover_20261211" / bank
    path = folder / ("nearest.csv" if field == "one_nn" else "accuracy.csv")
    if not path.is_file():
        return
    arm = "pc_consensus_target"
    keys = ["condition", "budget", "seed", "annotation_sha256"]
    measured = pd.read_csv(path)
    measured = measured[measured.bank.eq(bank) & measured.seed.eq(0)]
    values = measured[measured.method.eq(arm)].set_index(keys)[field]
    if values.empty:
        return
    refs = list(BALANCED_REFS)
    controls = archive[archive.method.isin([*refs, "npc", "weighted_npc"])]
    direct = measured[measured.method.eq("pc_calibrated")]
    pilot = ui.DATA / "balanced_coverage_20261211/pilot_accuracy.csv"
    if direct.empty and pilot.is_file():
        source = pd.read_csv(pilot)
        direct = source[source.bank.eq(bank) & source.method.eq("pc_calibrated")]
    table = pd.concat([controls, direct]).pivot(index=keys, columns="method", values=field)
    if not values.index.is_unique or values.index.droplevel("annotation_sha256").has_duplicates:
        raise ValueError("Duplicate matched-target ProbCover observation")
    table = table.reindex(index=values.index, columns=[*refs, "npc", "weighted_npc"])
    table[arm] = values
    table["Gain vs calibrated (pp)"] = (values - table.pc_calibrated).round(6)
    table["Gain vs strongest (pp)"] = (values - table[refs].max(axis=1, skipna=False)).round(6)
    with st.expander("Consensus targets · calibrated ProbCover", expanded=True):
        st.caption("Each candidate keeps its raw feature. Only the target end of the coverage test is smoothed. "
                   "The direct control is calibrated ProbCover at the same radius. The strongest reference at each "
                   "budget also includes fixed 0.65 ProbCover, classifier U-Herding and MaxHerding. "
                   "NPC and Weighted NPC appear as contextual controls in the budget table.")
        expected = 14 if field == "one_nn" else 4
        summary = []
        for condition, g in table.groupby(level="condition", sort=False):
            diff = g["Gain vs strongest (pp)"].dropna()
            wins = int(diff.gt(0).sum())
            required = 12 if expected == 14 else 3
            status = ("Incomplete" if len(diff) != expected else "Pass" if wins >= required
                      and diff.sum().round(6) >= .5*expected else "Below criterion")
            summary.append({"Condition":ui.condition_name(condition), "Pairs / planned":f"{len(diff)}/{expected}",
                            "Wins vs strongest":wins if len(diff) else None, "Mean vs strongest (pp)":diff.mean(),
                            "Wins vs calibrated":int(g["Gain vs calibrated (pp)"].gt(0).sum()),
                            "Pairs vs calibrated":g["Gain vs calibrated (pp)"].count(),
                            "Mean vs calibrated (pp)":g["Gain vs calibrated (pp)"].mean(), "Result":status})
        st.dataframe(pd.DataFrame(summary).round(3), hide_index=True, width="stretch")
        with st.expander("Matched accuracy by labeled-image budget"):
            details = table.droplevel(["seed", "annotation_sha256"]).reset_index()
            details["condition"] = details.condition.map(ui.condition_name)
            st.dataframe(details.rename(columns={"condition":"Condition", "budget":"Labeled images",
                         **NAMES, **BALANCED_REFS, arm:"Consensus ProbCover (%)"}).round(3),
                         hide_index=True, width="stretch")


def geometry_control_results(bank, field, group, preserve_degrees=False):
    if group == "ProbCover":
        folder = ui.DATA / "consensus_probcover_fixed_20261211"
        summary_path, pair_path = folder / "summary.csv", folder / "paired.csv"
        title = "Fixed 0.65 ProbCover · smoothed versus raw targets"
        caption = "Both arms retain radius 0.65 on the same CIFAR bank. Only the target direction changes."
        strongest, direct = "best_four", "probcover"
        if preserve_degrees:
            folder = ui.DATA / "degree_preserving_probcover_20261211"
            summary_path, pair_path = folder / "summary.csv", folder / "paired.csv"
            title = "ProbCover · keep each target’s original number of neighbors"
            caption = ("Start with the original radius 0.65. Each target keeps its original number of eligible "
                       "representatives. Choose those representatives nearest its smoothed position, always including itself.")
            strongest = "best_with_npc"
    else:
        folder = ui.DATA / "nearest_rival_coverage_20261211" / bank
        summary_path, pair_path = folder / (field+"_summary.csv"), folder / (field+"_paired.csv")
        title = "Nearest-rival initialization · Gaussian MaxHerding"
        caption = ("Initialize each target’s coverage to its highest Gaussian similarity to a different feature "
                   "cluster. Ordinary MaxHerding starts coverage at zero. Subsequent greedy updates are identical.")
        strongest, direct = "strongest_four", "maxherding"
    if not summary_path.is_file():
        return
    rows = pd.read_csv(summary_path)
    metric_col = "head" if group == "ProbCover" else "metric"
    rows = rows[rows.bank.eq(bank) & rows[metric_col].eq(field)].copy()
    if rows.empty:
        return
    labels = {**NAMES, **BALANCED_REFS, "typiclust":"Released TypiClust", "released_uherding_byol":"Released adaptive U-Herding",
              "strongest_four":"Strongest of four controls", "best_four":"Strongest of four controls",
              "best_with_npc":"Strongest including NPC and Weighted NPC"}
    with st.expander(title):
        st.caption(caption + " Compare at each labeled-image budget against fixed and calibrated ProbCover, "
                   "MaxHerding and classifier U-Herding. The primary cosine 1NN screen uses 14 budgets. "
                   "Native MLP follow-ups use four budgets.")
        options = rows.reference.unique().tolist()
        ref = st.selectbox("Control for " + title, sorted(options, key=lambda name: (name != strongest, name != direct)),
                           format_func=lambda name:labels.get(name, name), key=f"cov_geom_control_{group}_{bank}_{preserve_degrees}")
        selected = rows[rows.reference.eq(ref)].copy()
        selected["Condition"] = selected.condition.map(ui.condition_name)
        selected["Result"] = selected["passed" if group=="ProbCover" else "passes"].map({True:"Pass", False:"Below criterion"})
        renames = {"wins":"Wins", "ties":"Ties", "budgets":"Budgets", "mean_pp":"Mean gain (pp)"}
        st.dataframe(selected[["Condition",*renames,"Result"]].rename(columns=renames).round(3), hide_index=True, width="stretch")
        if pair_path.is_file():
            paired = pd.read_csv(pair_path)
            paired = paired[paired.bank.eq(bank) & paired.reference.eq(ref)].copy()
            if group == "ProbCover":
                paired = paired[paired["head"].eq(field)].rename(columns={"winning_reference":"winner",
                    "candidate_accuracy":"candidate", "reference_accuracy":"baseline"})
            else:
                paired = paired.rename(columns={"method":"winner", field+"_candidate":"candidate", field+"_reference":"baseline"})
            paired["Condition"] = paired.condition.map(ui.condition_name)
            paired["Reference"] = paired.winner.map(labels)
            cols = {"budget":"Labeled images", "candidate":"Candidate (%)", "baseline":"Reference (%)", "delta_pp":"Gain (pp)"}
            with st.expander("Per-budget accuracy · " + title):
                st.dataframe(paired[["Condition","Reference",*cols]].rename(columns=cols).round(3), hide_index=True, width="stretch")


def prototype_acquisition_checks(bank, field):
    path = ui.DATA / "prototype_boundary_omega_20261211" / "paired.csv"
    if path.is_file():
        pairs = pd.read_csv(path)
        scope = pairs[pairs.bank.eq(bank)]
        if not scope.empty:
            with st.expander("MaxHerding · distance to a class boundary"):
                heads = [h for h in (field, "local") if h in set(scope["head"])]
                head = st.selectbox("Evaluation classifier for the boundary weight", heads,
                                    format_func=lambda h:{"local":"Same local prototype on every selector",
                                                         "mlp":"Same 300-epoch MLP","one_nn":"Same cosine 1NN"}[h])
                scope = scope[scope["head"].eq(head)]
                ref = st.selectbox("Boundary weight reference", sorted(scope.reference.unique(),key=lambda r:(r!="strongest",r)),
                                   format_func=lambda r:"Strongest selector at each budget" if r=="strongest" else NAMES.get(r,r))
                scope = scope[scope.reference.eq(ref)].copy()
                scope["Condition"] = scope.condition.map(ui.condition_name)
                totals = scope.groupby("Condition").delta_pp.agg(Budgets="count",Wins=lambda x:x.gt(0).sum(),
                                                                  **{"Mean gain (pp)":"mean"})
                st.dataframe(totals.round(3), width="stretch")
                st.dataframe(scope[["Condition","budget","candidate_accuracy","winning_reference","reference_accuracy","delta_pp"]]
                             .rename(columns={"budget":"Labeled images","candidate_accuracy":"Candidate (%)",
                                              "winning_reference":"Reference","reference_accuracy":"Reference (%)","delta_pp":"Gain (pp)"})
                             .round(3), hide_index=True, width="stretch")
    folder = ui.DATA / "residual_metric_herding_20261211" / bank
    scores = folder / ("paired.csv" if field == "one_nn" else "native_paired.csv")
    if scores.is_file():
        with st.expander("MaxHerding · local covariance in acquisition"):
            st.caption("Only the selection metric changes. Both downstream classifiers use the original features. "
                       "Compare with MaxHerding, U-Herding, both ProbCover radii, NPC and Weighted NPC.")
            table = pd.read_csv(scores)
            summary = table.groupby("condition").gain.agg(Budgets="size", Wins=lambda g:g.gt(0).sum(),
                                                           **{"Mean vs strongest (pp)":"mean"})
            summary.index = summary.index.map(ui.condition_name)
            st.dataframe(summary.round(3), width="stretch")
            names = {"condition":"Condition", "budget":"Labeled images", "residual_metric":"Local metric (%)",
                     "global_metric":"Global metric (%)", "mlp":"Local metric MLP (%)", "strongest":"Best reference",
                     "gain":"Gain (pp)", "gain_vs_global":"vs global (pp)"}
            columns = [c for c in names if c in table]
            st.dataframe(table[columns].rename(columns=names).round(3), hide_index=True, width="stretch")
    folder = ui.DATA / "prototype_update_omega_20261211"
    if bank == "imagenet50" and (folder / "paired.csv").is_file():
        data = pd.read_csv(folder / "paired.csv")
        data = data[data["head"].eq(field)]
        if data.empty:
            return
        with st.expander("U-Herding · expected change in a class mean"):
            st.caption("Change only the target weight. Both the candidate and count-only control select their own batches. "
                       "The original classifier produces the probabilities and the final evaluation uses the same native head in every arm.")
            refs = sorted(data.reference.unique(), key=lambda r:(r != "strongest", r != "count_only", r))
            ref = st.selectbox("Weight experiment reference", refs,
                               format_func=lambda r:{"strongest":"Strongest measured paper control",
                                                     "count_only":"Class-count ablation"}.get(r, NAMES.get(r,r)))
            shown = data[data.reference.eq(ref)].copy()
            shown["Condition"] = shown.condition.map(ui.condition_name)
            st.dataframe(shown[["Condition","budget","accuracy","reference_accuracy","delta_pp"]].rename(columns={
                "budget":"Labeled images","accuracy":"Candidate (%)","reference_accuracy":"Reference (%)","delta_pp":"Gain (pp)"
            }).round(3), hide_index=True, width="stretch")


def npc_two_mask_results(field):
    folder = ui.DATA / "npc_two_masks_20261211"
    if not (folder / "summary.csv").is_file():
        return
    head = "one_nn_all" if field == "one_nn" else "released_linear"
    labels = {**ARMS, "strongest":"Strongest at each budget"}
    with st.expander("NPC · two AUM masks for acquisition"):
        st.caption("Both AUM fits already run inside NPC. Give each target the average of the coverage gains "
                   "under the two masks. The released outer AUM mask still controls final classifier training.")
        st.markdown("**Cosine 1NN on all labeled images**" if head == "one_nn_all" else
                    "**Original NPC classifier · AUM-filtered, 500-epoch linear head**")
        ref = st.selectbox("NPC acquisition reference", ["strongest","npc","weighted_npc","probcover"],
                           format_func=labels.get,key="cov_two_aum_ref")
        data = pd.read_csv(folder / "summary.csv")
        data = data[data["head"].eq(head) & data.reference.eq(ref)].copy()
        data["Condition"] = data.condition.map(ui.condition_name)
        st.dataframe(data[["Condition","budgets","wins","ties","mean_pp"]].rename(columns={
            "budgets":"Budgets scored (of 14)", "wins":"Wins", "ties":"Ties", "mean_pp":"Mean gain (pp)"
        }).round(3), hide_index=True, width="stretch")
        if (folder / "paired.csv").is_file():
            paired = pd.read_csv(folder / "paired.csv")
            paired = paired[paired["head"].eq(head) & paired.reference.eq(ref)].copy()
            paired["Condition"] = paired.condition.map(ui.condition_name)
            paired["Reference"] = paired.actual_reference.map(labels)
            with st.expander("NPC accuracy at each budget"):
                st.dataframe(paired[["Condition","budget","accuracy","Reference","reference_accuracy","delta_pp"]].rename(columns={
                    "budget":"Labeled images","accuracy":"Two-mask NPC (%)","reference_accuracy":"Reference (%)","delta_pp":"Gain (pp)"
                }).round(3),hide_index=True,width="stretch")


def matched_degree_results(bank, field):
    folder = ui.DATA / "consensus_degree_check_20261211" / bank
    if field == "one_nn":
        path = folder/"paired_nearest.csv"
        if not path.is_file():
            return
        table = pd.read_csv(path)
    else:
        candidate_path = ui.DATA / "consensus_probcover_20261211" / bank / "accuracy.csv"
        if not (folder/"accuracy.csv").is_file() or not candidate_path.is_file():
            return
        key = ["bank","condition","budget","seed","annotation_sha256","test_count"]
        candidate = pd.read_csv(candidate_path).query("method == 'pc_consensus_target'")
        control = pd.read_csv(folder/"accuracy.csv").query("method == 'pc_raw_matched_target_degree'")
        table = candidate[key+["mlp"]].merge(control[key+["mlp"]], on=key, validate="one_to_one",
                                               suffixes=("_candidate","_control")).rename(columns={
                                               "mlp_candidate":"smooth","mlp_control":"degree_control"})
        table["gain"] = (table.smooth-table.degree_control).round(6)
    if table.empty:
        return
    with st.expander("Consensus ProbCover · same number of neighbors per target"):
        st.caption("For each smoothed target, count its incoming candidate edges. The control gives the original target "
                   "that same count using itself and its closest raw neighbors. Both run the same greedy ProbCover "
                   "selector. Positive gain favors smoothing.")
        table["Condition"] = table.condition.map(ui.condition_name)
        summary = table.groupby("Condition",sort=False).gain.agg(Budgets="count", Wins=lambda d:d.gt(0).sum(),
                                                               Ties=lambda d:d.eq(0).sum(), mean_pp="mean")
        st.dataframe(summary.rename(columns={"mean_pp":"Mean gain (pp)"}).round(3), width="stretch")
        with st.expander("Per-budget accuracy · matched-degree control"):
            labels = {"budget":"Labeled images","smooth":"Smoothed (%)","degree_control":"Raw matched degree (%)","gain":"Gain (pp)"}
            st.dataframe(table[["Condition",*labels]].rename(columns=labels).round(3),hide_index=True,width="stretch")


def neighborhood_js_screen(field):
    root = ui.DATA / "neighborhood_js_20261211"
    if not (root / "summary.csv").is_file():
        return
    with st.expander("Neighborhood JS · full acquisition on ImageNet50"):
        st.caption("Start with the same 100 labeled images as classifier U-Herding. Refit on the method’s own "
                   "labeled images after each batch. At 100, 400, 800 and 1,400 labeled images compare with the best "
                   "of MaxHerding, classifier U-Herding and fixed and calibrated ProbCover. The second comparison "
                   "also includes NPC. The two ProbCover selections agree on this bank.")
        results = pd.read_csv(root / "summary.csv")
        results = results[results["head"].eq(field)].copy()
        results["Condition"] = results.condition.map(ui.condition_name)
        results["Comparison"] = results.comparison.map({"primary_four":"Strongest of four", "plus_npc":"Strongest including NPC"})
        st.dataframe(results[["Condition","Comparison","wins","ties","budgets","mean_gain_pp"]].rename(columns={
            "wins":"Wins", "ties":"Ties", "budgets":"Budgets", "mean_gain_pp":"Mean gain (pp)"}).round(3),
            hide_index=True, width="stretch")
        source = root / "individual_pairs.csv"
        if source.is_file():
            rows = pd.read_csv(source)
            rows = rows[rows["head"].eq(field)]
            labels = {**NAMES, **BALANCED_REFS}
            ref = st.selectbox("Inspect neighborhood JS against", list(rows.reference.unique()),
                               format_func=labels.get, key="cov_js_control")
            selected = rows[rows.reference.eq(ref)].copy()
            selected["Condition"] = selected.condition.map(ui.condition_name)
            st.dataframe(selected[["Condition","budget","candidate","reference_score","gain_pp"]].rename(columns={
                "budget":"Labeled images","candidate":"JS (%)","reference_score":"Reference (%)","gain_pp":"Gain (pp)"
            }).round(3), hide_index=True, width="stretch")


def imagenet_density_replication(field):
    root = ui.DATA / "imagenet50_density_confirmation_20261211"
    if not (root / "accuracy_stage1.csv").is_file() or not (root / "summary_stage1.csv").is_file():
        return
    with st.expander("ImageNet50 density vote · two fresh noise draws"):
        data = pd.read_csv(root / "accuracy_stage1.csv")
        table = data.pivot(index=["noise_draw", "condition", "budget", "seed", "annotation_sha256"],
                           columns="method", values=field)
        gain = (table.density_vote - table[["maxherding", "probcover"]].max(axis=1, skipna=False)).round(6)
        if field == "mlp":
            result = pd.read_csv(root / "summary_stage1.csv")
            result["Result"] = result.pop("passes").map({True:"Pass", False:"Below criterion"})
        else:
            result = gain.groupby(level=["noise_draw","condition"]).agg(
                wins=lambda v: v.gt(0).sum(), budgets="count", mean_pp="mean").reset_index()
        result["condition"] = result.condition.map(ui.condition_name)
        st.caption("At 100, 200, 300 and 400 labeled images, compare density vote with the higher of MaxHerding "
                   "and plain ProbCover. Native MLP passed on two of four draw–rate combinations. The protocol "
                   "required all four before testing classifier U-Herding. Cosine 1NN is secondary.")
        st.dataframe(result.rename(columns={"noise_draw":"Noise draw", "condition":"Condition",
                     "wins":"Wins vs both", "budgets":"Paired budgets", "mean_pp":"Mean vs best (pp)"}).round(3),
                     hide_index=True, width="stretch")
        with st.expander("Paired accuracy by labeled-image budget"):
            detail = table.assign(gain=gain).reset_index()
            detail["condition"] = detail.condition.map(ui.condition_name)
            labels = {"noise_draw":"Noise draw", "condition":"Condition", "budget":"Budget",
                      "density_vote":"Density vote (%)", "maxherding":"MaxHerding (%)", "probcover":"ProbCover (%)",
                      "gain":"Gain vs best (pp)"}
            st.dataframe(detail[list(labels)].rename(columns=labels).round(3), hide_index=True, width="stretch")


def curve_readout(bank, selected):
    path = ui.DATA / NEW_STUDY / "curve_readout.csv"
    control = "radius_outer_bootstrap"
    if not path.is_file():
        return
    raw = pd.read_csv(path)
    raw = raw[raw.bank.eq(bank) & raw.budget.gt(100)]
    table = raw.pivot(index=["condition","budget","annotation_sha256"], columns="shape", values="one_nn")
    pairs = []
    for shape in ("exp", "log"):
        name = NAMES[control+"_"+shape]
        if name not in selected and NAMES[control] not in selected:
            continue
        delta = (table[shape]-table["linear"]).round(6)
        for condition, g in delta.groupby(level="condition"):
            pairs.append({"Condition":ui.condition_name(condition), "Curve":shape,
                          "Wins vs linear":int(g.gt(0).sum()), "Paired budgets":len(g),
                          "Mean gain (pp)":round(g.mean(), 3)})
    if pairs:
        st.subheader("Uncertainty curves vs. linear weighting")
        st.caption("Cosine 1NN on the same saved selections and clean test images. Compares the 13 budgets from 200 to 1,400. All weights select the same first 100 images.")
        st.dataframe(pd.DataFrame(pairs), hide_index=True, width="stretch")


def uncertainty_comparison(data, metric):
    scores = data[data.budget > 100].pivot(
        index=["condition", "budget", "seed", "annotation_sha256"], columns="method", values=metric)
    rows = []
    for name in scores.columns:
        if not name.endswith("_lc5"):
            continue
        family, placement, _ = name.split("_")
        bootstrap = placement + "_bootstrap_support" if family == "hybrid" else name.replace("_lc5", "_bootstrap")
        plain = "uncovered_support" if family == "hybrid" else family + "_count"
        if bootstrap not in scores or plain not in scores:
            continue
        paired = scores[[name, bootstrap, plain]].dropna()
        if paired.empty:
            continue
        vs_boot = (paired[name] - paired[bootstrap]).round(6)
        vs_plain = (paired[name] - paired[plain]).round(6)
        joint = (vs_boot > 0) & (vs_plain > 0)
        by_setting = joint.groupby(level="condition").mean()
        rows.append([NAMES[name], len(paired), int((vs_boot > 0).sum()), round(vs_boot.mean(), 2),
                     int((vs_plain > 0).sum()), round(vs_plain.mean(), 2), int(joint.sum()),
                     int((by_setting > 0.5).sum()), len(by_setting)])
    return pd.DataFrame(rows, columns=["5-NN variant", "Paired comparisons", "Wins vs bootstrap",
                        "Gain vs bootstrap (pp)", "Wins vs plain", "Gain vs plain (pp)", "Wins vs both",
                        "Settings beating both on >50% of budgets", "Settings evaluated"])


def tiny_imagenet_results(view, stage):
    root = ui.DATA / "tinyimagenet_consensus_20261211"
    summary = pd.read_csv(root / (stage + "_summary.csv"))
    pairs = pd.read_csv(root / (stage + "_paired.csv"))
    names = {**BALANCED_REFS, "released_typiclust":"Released TypiClust",
             "best_"+stage:"Strongest primary controls", "best_"+stage+"_plus_typiclust":"Strongest including TypiClust"}
    for c in pairs.condition.unique():
        names["uherding_"+c] = "Classifier U-Herding"
    st.caption("Cosine 1NN on raw Tiny ImageNet BYOL features. The eligible pool contains 90,000 training images. "
               "The official validation set and the separate held-out training set each contain 10,000 images.")
    if stage == "geometry":
        st.caption("Geometric controls are complete. The full comparison adds U-Herding with its own label-dependent trajectory at each noise level.")
    split = st.radio("Assessment images", list(summary["sample"].unique()),
                     format_func={"official_validation":"Official validation", "heldout_train":"Held-out training images"}.get,
                     horizontal=True)
    cases = list(summary.condition.unique())
    condition = st.selectbox("Noise condition", cases, index=cases.index("clean"), format_func=ui.condition_name)
    block = pairs[(pairs["sample"] == split) & pairs.condition.eq(condition)]
    options = list(block.reference.unique())
    ref = st.selectbox("Reference", options, index=options.index("best_"+stage+"_plus_typiclust"), format_func=names.get)
    chosen = block[block.reference.eq(ref)].set_index("budget").sort_index().copy()
    curves, scorecard = st.tabs(["Learning curves","Scorecard"])
    with curves:
        columns = {"consensus":"Consensus targets (%)","control":"Reference (%)"} if view == "Accuracy" else {"gain_pp":"Gain (pp)"}
        st.line_chart(chosen[list(columns)].rename(columns=columns), x_label="Labeled images")
    with scorecard:
        match_ref = summary.reference.str.startswith("uherding_") if ref.startswith("uherding_") else summary.reference.eq(ref)
        rows = summary[(summary["sample"] == split) & match_ref].copy()
        rows["Condition"] = rows.condition.map(ui.condition_name)
        st.dataframe(rows[["Condition","budgets","wins","ties","mean_gain_pp"]].rename(columns={
            "budgets":"Budgets","wins":"Wins","ties":"Ties","mean_gain_pp":"Mean gain (pp)"}).round(3), hide_index=True, width="stretch")
        chosen["Reference"] = chosen.strongest.map(names)
        st.dataframe(chosen[["consensus","Reference","control","gain_pp"]].rename(columns={
            "consensus":"Consensus targets (%)","control":"Reference (%)","gain_pp":"Gain (pp)"
        }).round(3),width="stretch")


def shortlist_budget_table(rows, refs):
    gains = rows.pivot(index="budget", columns="reference", values="delta_pp")
    table = rows.drop_duplicates("budget").set_index("budget")[["candidate_accuracy"]].rename(
        columns={"candidate_accuracy": "Accuracy (%)"})
    table = table.join(gains[[r for r in refs if r in gains]].rename(columns=refs))
    st.dataframe(table.sort_index().rename_axis("Labeled images").reset_index().round(2),
                 hide_index=True, width="stretch")


def relative_density_pairs(folder):
    names = {"cifar": "CIFAR-100 · SimCLR", "stl": "STL-10 · SimCLR"}
    methods = {"relative_maxherding": "Weighted MaxHerding", "relative_probcover": "Weighted ProbCover"}
    metrics = {"mlp": "Original MLP", "one_nn": "1NN"}
    left, right = st.columns(2)
    bank = left.selectbox("Dataset and features", list(names), format_func=names.get, key="cov_density_bank")
    method = right.selectbox("Acquisition", list(methods), format_func=methods.get, key="cov_density_method")
    metric = st.radio("Classifier", list(metrics), format_func=metrics.get, horizontal=True, key="cov_density_metric")
    path = folder / bank / "paired.csv"
    pairs = pd.read_csv(path)
    rows = pairs[pairs.candidate.eq(method) & pairs.metric.eq(metric)]
    cases = ["clean", *(f"sym{r}" for r in (20,30,40,50)), *(f"asym{r}" for r in (20,30,40,50)), "cifar100n"]
    case = st.selectbox("Label condition", [c for c in cases if c in set(rows.condition)],
                        format_func=ui.condition_name, key="cov_density_condition")
    rows = rows[rows.condition.eq(case)]
    draws = sorted(rows.draw.unique())
    if len(draws) > 1:
        draw = st.selectbox("Annotation draw", draws, key="cov_density_draw")
        rows = rows[rows.draw.eq(draw)]
    shortlist_budget_table(rows, {"maxherding": "vs MaxHerding", "uherding": "vs U-Herding",
                                  "probcover": "vs ProbCover", "strongest_three": "vs strongest of three"})
    st.caption("All reference classifiers use the same feature bank, seed and noise draw. "
               "Gains are accuracy percentage points at that label budget.")
    st.download_button("Download paired acquisition results", path.read_bytes(),
                       file_name=f"relative_density_{bank}.csv", mime="text/csv", key="cov_density_csv")


def prototype_shortlist_pairs():
    path = ui.DATA / "prototype_asymmetric_20261211" / "overview.csv"
    if not path.is_file():
        return
    st.markdown("**Local prototypes after MaxHerding, by label budget**")
    banks = {"byol": "CIFAR-100 · BYOL", "simclr": "CIFAR-100 · SimCLR", "imagenet50": "ImageNet50 · BYOL"}
    fresh_path = path.parent / "fresh_simclr" / "paired.csv"
    if fresh_path.is_file():
        banks["simclr_fresh"] = "CIFAR-100 · SimCLR · independent noise draw"
    left, right = st.columns(2)
    bank = left.selectbox("Prototype dataset and features", list(banks), format_func=banks.get,
                          key="cov_prototype_pairs_bank")
    if bank == "simclr_fresh":
        path = fresh_path
        rows = pd.read_csv(path)
    else:
        pairs = pd.read_csv(path)
        rows = pairs[pairs.bank.eq(bank)]
    conditions = ["clean", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50"]
    if bank != "imagenet50":
        conditions.append("cifar100n")
    case = right.selectbox("Prototype label condition", conditions, format_func=ui.condition_name,
                           key="cov_prototype_pairs_noise")
    rows = rows[rows.condition.eq(case)]
    refs = {"maxherding": "vs MaxHerding MLP", "global": "vs global prototype",
            "best_seven": "vs seven controls", "best_wider": "vs twelve controls",
            "best_including_diffusion": "vs expanded symmetric-study controls",
            "best_with_diffusion": "vs controls with diffusion",
            "complete_external": "vs all external controls",
            "best_core_native": "vs MaxHerding, U-Herding, ProbCover",
            "diffusion": "vs graph diffusion", "external_with_diffusion": "vs six external controls",
            "all_with_diffusion": "vs six controls and global prototype"}
    shortlist_budget_table(rows, refs)
    st.caption("Gains are test-accuracy percentage points. Each comparison uses the strongest included "
               "reference at that budget. The expanded symmetric-study controls include graph diffusion. "
               "An empty cell means a reference evaluation is still missing.")
    if bank == "simclr_fresh":
        st.caption("The six external controls on the independent draw are the original MaxHerding, U-Herding "
                   "and ProbCover MLPs, plus SimpleShot, 1NN and graph diffusion on the same MaxHerding labels.")
    st.download_button("Download paired prototype results", path.read_bytes(),
                       file_name="maxherding_prototype_pairs.csv", mime="text/csv", key="cov_prototype_pairs_csv")


def page():
    st.title("CovHerding")
    shortlist = ui.DATA / "SHORTLIST_20261211.md"
    if shortlist.is_file():
        with st.expander("Best methods so far"):
            narrative = shortlist.read_text().partition("### Supporting results")[0]
            overview, _, detail = narrative.partition("\n")[2].partition("### Detailed comparisons")
            short, budgets, full = st.tabs(["Summary", "By label budget", "Full comparisons"])
            with short:
                st.markdown(overview)
            with budgets:
                density = ui.DATA / "relative_density_weight_20261212"
                has_density = all((density / bank / "paired.csv").is_file() for bank in ("cifar", "stl"))
                studies = ["Class prototypes"]
                if has_density:
                    studies.append("Relative-density weighting")
                if any(recent_acquisitions.files(ui.DATA, name) for name in recent_acquisitions.STUDIES):
                    studies.append("Recent acquisition tests")
                study = st.radio("Study", studies, horizontal=True, key="cov_shortlist_study") if len(studies)>1 else studies[0]
                if study == "Class prototypes":
                    prototype_shortlist_pairs()
                elif study == "Relative-density weighting":
                    relative_density_pairs(density)
                else:
                    recent_acquisitions.render(ui.DATA, ui.condition_name)
            with full:
                st.markdown(detail)
    view = st.segmented_control("View", ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
                                default="Accuracy", key="cov_view") or "Accuracy"
    if view == "Pseudocode":
        group = st.radio("Comparison group", GROUPS, horizontal=True, key="cov_group")
        if group in ("MaxHerding", "ProbCover"):
            graph_variance.pseudocode(group)
        document = Path(__file__).with_name("COVHERDING.md").read_text()
        document, balanced_title, balanced_doc = document.partition("### Calibrated, balanced coverage")
        with st.expander("Calibrated, balanced coverage pilot", expanded=True):
            st.markdown(balanced_title + balanced_doc)
        original, max_title, new = document.partition("### New MaxHerding weights")
        max_steps, pc_title, pc_steps = new.partition("### New ProbCover uncertainty weights")
        if group=="Original comparisons":
            st.markdown(original)
        else:
            st.markdown(max_title+max_steps if group=="MaxHerding" else pc_title+pc_steps)
            with st.expander("Original methods and references"):
                st.markdown(original)
        return
    banks = list(ENCODERS)
    tiny = ui.DATA / "tinyimagenet_consensus_20261211"
    tiny_stage = next((s for s in ("full","geometry") if all((tiny/(s+"_"+f+".csv")).is_file() for f in ("paired","summary"))), None)
    if tiny_stage:
        banks.append("Tiny ImageNet · BYOL")
    graph_folder = ui.DATA / "graph_variance_weight_20261211"
    banks.extend(name for name, subdir in graph_variance.PORTABLE_BANKS.items() if
                 any((graph_folder / subdir / filename).is_file() for filename in graph_variance.PORTABLE_FILES))
    encoder = st.selectbox("Dataset and feature bank", banks)
    if encoder in graph_variance.PORTABLE_BANKS:
        graph_variance.portable_page(graph_folder / graph_variance.PORTABLE_BANKS[encoder], view, ui)
        return
    if encoder == "Tiny ImageNet · BYOL":
        tiny_imagenet_results(view, tiny_stage)
        return
    data = encoder_results(ENCODERS[encoder])
    if data.empty:
        st.info("No verified accuracy export for this feature bank yet.")
        return
    imagenet = ENCODERS[encoder] == "imagenet50"
    expected = 4500 if imagenet else 5000
    original_count = int((~data.method.isin(NEW_METHODS)).sum())
    st.caption(f"Original study · {original_count:,}/{expected:,} checkpoints · 25 methods · 100–2,000 labels.")
    if imagenet and original_count == 4495:
        st.caption("All evaluation jobs finished. At 50% asymmetric noise, Netta NPC’s AUM filter retained zero labels at budget 1,600. Its last available accuracy is at 1,500 labels.")
    group = st.radio("Comparison group", GROUPS, horizontal=True, key="cov_group")
    mixed = {"uncovered_support", "inner_bootstrap_support", "outer_bootstrap_support"}
    if group == "Original comparisons":
        keep = data.method.isin(ARMS)
    else:
        group_methods = (["radius_outer_bootstrap_exp","radius_outer_bootstrap_log"] if group=="ProbCover"
                         else ["local_ball","density_vote"])
        target = 14*(9 if imagenet else 10)
        counts = data.method.value_counts()
        st.caption("New study · 100–1,400 labels · seed 0 · "+" · ".join(
            f"{NAMES[m]} {counts.get(m,0)}/{target}" for m in group_methods))
        common = data.method.isin(mixed) | data.method.str.startswith(("hybrid_", "literal_"))
        if group == "ProbCover":
            keep = common | data.method.isin(["probcover", "npc", "weighted_npc"]) | data.method.str.startswith("radius_")
        else:
            keep = common | data.method.isin(["maxherding", "uherding",*group_methods]) | data.method.str.startswith("gaussian_")
    archive = data
    data = data.loc[keep].copy()
    choices = [name for method,name in NAMES.items() if method in set(data.method)]
    selected = st.multiselect("Methods to show", choices, default=choices, key=f"cov_methods_{group}")
    if not selected:
        st.info("Select at least one method to display.")
        return
    data = data[data.method.map(NAMES).isin(selected)].copy()
    curves, scorecard = st.tabs(["Learning curves", "Scorecard"])
    with scorecard:
        metric = st.radio("Evaluation", ["MLP", "1NN"], horizontal=True)
        field = "mlp" if metric == "MLP" else "one_nn"
        if group in graph_variance.FAMILIES:
            graph_folder = ui.DATA / "graph_variance_weight_20261211"
            graph_variance.results(graph_folder, ENCODERS[encoder], group, field, view, ui)
            if metric == "MLP":
                graph_variance.archive_background(graph_folder, ENCODERS[encoder], NAMES)
        if group == "ProbCover":
            with st.expander("Uncertainty curves vs. strongest reference", expanded=True):
                pilot = ui.DATA / "balanced_coverage_20261211/pilot_accuracy.csv"
                use_calibrated = ENCODERS[encoder] in {"byol", "simclr", "imagenet50"} and pilot.is_file() and st.checkbox(
                    "Include calibrated ProbCover at the four pilot budgets", key="cov_curve_calibrated")
                comparison_data = archive
                if use_calibrated:
                    calibrated = pd.read_csv(pilot)
                    mask = calibrated.bank.eq(ENCODERS[encoder]) & calibrated.method.eq("pc_calibrated")
                    comparison_data = pd.concat([archive, calibrated[mask]], ignore_index=True)
                st.caption("At each budget compare with the "
                           "highest accuracy of MaxHerding, classifier U-Herding and fixed-radius (0.65) ProbCover. "
                           "The simultaneous row uses the lowest accuracy of linear, exponential and logarithmic "
                           "weighting at that same budget. Incomplete rows average only available pairs.")
                st.caption("The four-budget pilot adds calibrated ProbCover at 100, 400, 800 and 1,400 labels. "
                           "A pilot pass requires ≥3/4 strict wins and ≥0.50 mean percentage points."
                           if use_calibrated else "The full curve includes 100–1,400 labels in steps of 100. "
                           "A pass requires ≥12/14 strict wins and ≥0.50 mean percentage points.")
                curve_table = curvature_results(comparison_data, field, use_calibrated)
                intervals = ui.DATA / NEW_STUDY / "simclr_intervals.csv"
                if encoder == "SimCLR" and field == "mlp" and not use_calibrated and intervals.is_file():
                    bounds = pd.read_csv(intervals)
                    bounds["Condition"] = bounds.condition.map(ui.condition_name)
                    bounds["Curvature"] = bounds.method.map({"radius_outer_bootstrap": "Linear",
                        "radius_outer_bootstrap_exp": "Exponential", "radius_outer_bootstrap_log": "Logarithmic",
                        "all_three": "All three simultaneously"})
                    bounds["95% test-image range (pp)"] = [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in
                        zip(bounds.test_lower_pp, bounds.test_upper_pp)]
                    curve_table = curve_table.merge(bounds[["Condition","Curvature","95% test-image range (pp)"]],
                        on=["Condition","Curvature"], how="left", validate="one_to_one")
                    st.caption("The range resamples the same clean test images together across methods and budgets, "
                               "within each class, 2,048 times. It describes variation across test images on this "
                               "one training pool, classifier seed and annotation draw.")
                st.dataframe(curve_table.round(3), hide_index=True, width="stretch")
        if ENCODERS[encoder] == "simclr" and group == "ProbCover":
            simclr_confirmation(field)
        if group == "ProbCover":
            consensus_probcover(ENCODERS[encoder], archive, field)
            matched_degree_results(ENCODERS[encoder], field)
            geometry_control_results(ENCODERS[encoder], field, group, preserve_degrees=True)
            if ENCODERS[encoder] == "byol":
                npc_two_mask_results(field)
        if group in ("ProbCover", "MaxHerding"):
            geometry_control_results(ENCODERS[encoder], field, group)
        if group == "MaxHerding":
            prototype_acquisition_checks(ENCODERS[encoder], field)
            maxherding_geometry_trials(ENCODERS[encoder], field)
            if field == "one_nn" and ENCODERS[encoder] in ("byol", "imagenet50"):
                consensus_paper_assessment(ENCODERS[encoder])
        if ENCODERS[encoder] == "imagenet50" and group == "MaxHerding":
            neighborhood_js_screen(field)
            if field == "one_nn":
                imagenet_consensus_nn()
            imagenet_density_replication(field)
            imagenet_anchor_screen(field)
        balanced_pilot(ENCODERS[encoder], archive, field)
        if ENCODERS[encoder] == "barlow":
            barlow_replication(field)
        if field == "mlp":
            family_screen(ENCODERS[encoder])
        if group == "ProbCover" and metric == "1NN":
            curve_readout(ENCODERS[encoder], selected)
        research_screen(ENCODERS[encoder], [m for m in NEW_METHODS if NAMES[m] in selected], field)
        comparison = uncertainty_comparison(data, field)
        if not comparison.empty:
            st.subheader("5-NN vs bootstrap and plain weighting")
            st.dataframe(comparison, hide_index=True)
        st.subheader("Matched results across noise settings")
        st.caption("Original comparisons cover 200–2,000 labels. Local ball and density vote cover 100–1,400 because their weights also change the first batch. Curvature comparisons cover 200–1,400 after the shared first batch.")
        summary = matched_summary(data)
        st.dataframe(summary[summary.Evaluation.eq(field)], hide_index=True)
        budget = st.selectbox("Accuracy at label budget", sorted(data.budget.unique(), reverse=True))
        table = data[data.budget.eq(budget)].pivot(index="condition", columns="method", values=field)
        st.dataframe(table.rename(columns=NAMES, index=ui.condition_name))
    with curves:
        conditions = ui.conditions_in(data)
        condition = st.selectbox("Noise condition", conditions, index=conditions.index("clean") if "clean" in conditions else 0,
                                 format_func=ui.condition_name)
        data = data[data.condition.eq(condition)].copy()
        data["method"] = data.method.map(NAMES)
        available = [name for name in selected if name in set(data.method)]
        if not available:
            st.info("No verified checkpoints for this selection.")
            return
        ref = None
        if view == "Accuracy vs. reference":
            default = "ProbCover" if group == "ProbCover" else "MaxHerding"
            ref = st.selectbox("Reference", available, index=available.index(default) if default in available else 0)
        for field, title in (("mlp", "MLP"), ("one_nn", "Cosine 1NN")):
            st.subheader(title)
            fig = ui.comparison_chart(data, {field: title}, available, sorted(data.budget.unique()), reference=ref,
                                      fit_budget_axis=True, solid_lines=True, styles=STYLES)
            st.plotly_chart(fig, width="stretch", key="cov_plot_" + field)
