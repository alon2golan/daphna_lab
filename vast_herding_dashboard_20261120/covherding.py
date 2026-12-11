from pathlib import Path

import pandas as pd
import streamlit as st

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
                    details["strongest"] = details.strongest.map(NAMES)
                    st.dataframe(details[["budget", "accuracy", "strongest", "reference_accuracy", "delta"]].rename(columns={
                        "budget":"Labeled images", "accuracy":"Consensus targets (%)", "strongest":"Strongest reference",
                        "reference_accuracy":"Reference (%)", "delta":"Gain (pp)"}).round(3),
                        hide_index=True, width="stretch")
        condition = st.selectbox("Inspect 1NN budget differences", list(cells.condition.unique()),
                                 format_func=ui.condition_name,key="cov_consensus_full_nn_condition")
        block = cells[cells.condition.eq(condition)].sort_values("budget").copy()
        block["Strongest reference"] = block.selected_reference.map(NAMES)
        st.dataframe(block[["budget","one_nn","Strongest reference","reference_one_nn","one_nn_delta"]].rename(
            columns={"budget":"Labeled images","one_nn":"Consensus targets (%)","reference_one_nn":"Reference (%)",
                     "one_nn_delta":"Gain (pp)"}).round(3),hide_index=True,width="stretch")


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


def page():
    st.title("CovHerding")
    view = st.segmented_control("View", ["Accuracy", "Accuracy vs. reference", "Pseudocode"],
                                default="Accuracy", key="cov_view") or "Accuracy"
    if view == "Pseudocode":
        group = st.radio("Comparison group", GROUPS, horizontal=True, key="cov_group")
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
    encoder = st.selectbox("Dataset and feature bank", list(ENCODERS))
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
        if group == "MaxHerding":
            maxherding_geometry_trials(ENCODERS[encoder], field)
        if ENCODERS[encoder] == "imagenet50" and group == "MaxHerding":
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
