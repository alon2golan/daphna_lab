"""Paired adaptive target-weight study on the original MaxHerding acquisition pool."""
import pandas as pd
import streamlit as st

SLOPE_ARMS = ("observed_agreement_slope", "rising_coverage_slope")
VIEW_ARMS = ("view_disagreement_support", "view_ambiguity_support")
RAW_SUPPORT_ABLATIONS = ("shared_uncovered_support","per_pick_uncovered_support","integrated_uncovered_support")
RADIUS_ARMS = ("budget_radius_support","fixed_mean_radius_support")
MASS_ARMS = ("equal_mass_support","global_equal_edges_support")
FIVE_BUDGET_ARMS = (*SLOPE_ARMS, *VIEW_ARMS, "projected_radius_gain", *RAW_SUPPORT_ABLATIONS, *RADIUS_ARMS, *MASS_ARMS)
SCREEN = (400, 800, 1200, 1600, 2000)
ADAPTIVE_FILES = {
    "equal_mass/accuracy.csv": MASS_ARMS,
    "budget_radius/accuracy.csv": RADIUS_ARMS,
    "integrated_support/accuracy.csv": ["integrated_uncovered_support"],
    "per_pick_support/accuracy.csv": ["per_pick_uncovered_support"],
    "shared_support/accuracy.csv": ["shared_uncovered_support"],
    "view_disagreement/accuracy.csv": VIEW_ARMS,
    "projected_coverage/accuracy.csv": ["projected_radius_gain"],
    "agreement_slope/accuracy.csv": SLOPE_ARMS,
    "density/accuracy.csv": ["radius_degree", "sqrt_radius_degree"],
    "partition/accuracy.csv": ["partition_population", "partition_uniform"],
    "partition/static_accuracy.csv": ["partition_static"],
    "information/accuracy.csv": ["linear_vopt", "neighbor_vopt"],
    "saturation/accuracy.csv": ["open_target", "sqrt_open_target"],
    "uncertain_uncovered/accuracy.csv": ["inner_bootstrap_support", "outer_bootstrap_support"],
    "root_support/accuracy.csv": ["sqrt_uncovered_support", "sqrt_vote_discount_support"],
    "support/accuracy.csv": ["uncovered_support", "vote_discount_support"],
    "partition/posterior/native_accuracy.csv": ["posterior_variance", "count_variance"],
}
ADAPTIVE_NAMES = {
    "equal_mass_support":"Uncovered support · 19 representatives per image",
    "global_equal_edges_support":"Uncovered support · matched total links",
    "budget_radius_support":"Uncovered support · budget-dependent radius",
    "fixed_mean_radius_support":"Uncovered support · matched constant radius",
    "integrated_uncovered_support":"Uncovered support across all Gaussian cutoffs",
    "per_pick_uncovered_support":"Refresh uncovered neighbors after each choice",
    "shared_uncovered_support":"One vote per uncovered image",
    "view_disagreement_support":"Uncovered neighbors · disagreement between two encoders",
    "view_ambiguity_support":"Uncovered neighbors · ambiguity within two encoders",
    "projected_radius_gain":"Gaussian projection of ProbCover gain",
    "observed_agreement_slope":"Learned label-agreement slope",
    "rising_coverage_slope":"Fixed rising agreement slope",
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
    "inner_bootstrap_support":"Uncovered neighbors · individual 1+u",
    "outer_bootstrap_support":"Uncovered neighbors · center 1+u",
    "sqrt_uncovered_support":"Square-root radius support · uncovered targets",
    "sqrt_vote_discount_support":"Square-root radius support · discounted by vote margin",
    "posterior_variance":"Cluster class-proportion variance",
    "count_variance":"Cluster variance · count-only control",
}
REQUIRED = ("maxherding", "uherding", "bootstrap")


def adaptive_pseudocode(document, focus):
    headings = {
        "density": ["Radius density"],
        "agreement_slope":["Predict the benefit of better coverage"],
        "projected_coverage":["Fit Gaussian gains to plain ProbCover"],
        "saturation":["Radius density", "Stop weighting a target after a nearby image has been labeled"],
        "partition":["Cluster balance"],
        "partition/posterior":["Cluster balance", "Cluster label uncertainty"],
        "information":["Reduce average predictive variance"],
        "support":["Count uncovered neighbors", "Discount support by label votes"],
        "root_support":["Count uncovered neighbors", "Discount support by label votes"],
        "uncertain_uncovered":["Count uncovered neighbors", "Give uncertainty to uncovered neighbors"],
        "view_disagreement":["Count uncovered neighbors", "Compare neighbors in two image representations"],
        "shared_support":["One vote per uncovered image"],
        "per_pick_support":["Refresh support after every choice"],
        "integrated_support":["Average support over all Gaussian cutoffs"],
        "budget_radius":["Choose a radius from the label budget"],
        "equal_mass":["Give every image the same number of representatives"],
    }
    selected = st.selectbox("Weight to explain", list(dict.fromkeys([focus, "outer_bootstrap_support", "uncovered_support", "vote_discount_support", *ADAPTIVE_NAMES, "all"])),
                           format_func=lambda m: ADAPTIVE_NAMES.get(m, "All weights"), key="adaptive_pseudocode_weight")
    if selected == "all":
        st.markdown(document)
        return
    folder = next(file.rsplit("/", 1)[0] for file, methods in ADAPTIVE_FILES.items() if selected in methods)
    method_sections = ["Count uncovered neighbors"] if selected=="uncovered_support" else headings[folder]
    if selected=="inner_bootstrap_support":
        method_sections = ["Count uncovered neighbors","Place uncertainty on each uncovered neighbor"]
    wanted = [*method_sections, "Published and matched references", "Run each arm"]
    intro, *sections = document.split("\n### ")
    text = intro + "".join("\n### " + section for section in sections if section.partition("\n")[0] in wanted)
    st.markdown(text)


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


def support_controls(candidate):
    if candidate == "budget_radius_support":
        return ["uncovered_support","fixed_mean_radius_support"]
    if candidate == "equal_mass_support":
        return ["uncovered_support","global_equal_edges_support"]
    return ["uncovered_support"] if candidate in (*RAW_SUPPORT_ABLATIONS,*RADIUS_ARMS,*MASS_ARMS) else []


def condition_results(frame, metric, candidates, conditions):
    scores = frame[frame.budget.between(400, 2000)].pivot(index=["condition", "budget"], columns="method", values=metric)
    output = []
    for candidate in candidates:
        for condition in conditions:
            direct = support_controls(candidate)
            refs = [*REQUIRED, "js", *direct]
            subset = scores.loc[condition].reindex(columns=[candidate, *refs]).dropna()
            screen = metric == "mlp" and candidate in FIVE_BUDGET_ARMS
            if screen:
                subset = subset[subset.index.isin(SCREEN)]
            target = 5 if screen else 17
            deltas = subset[refs].rsub(subset[candidate], axis="index").round(8)
            wins, gains = deltas.gt(0).sum(), deltas.mean()
            comparable = len(subset)
            gate = [*REQUIRED, *direct]
            passed = gains.loc[gate].ge(0.5-1e-10).all() and wins.loc[gate].ge(4 if screen else 14).all()
            label = ("Screen passed" if passed else "Below screen") if screen else ("Meets criterion" if passed else "Below criterion")
            record = dict(candidate=candidate, condition=condition, pairs=comparable, planned=target,
                          joint=int(deltas[list(REQUIRED)].gt(0).all(axis=1).sum()),
                          required_joint=int(deltas[gate].gt(0).all(axis=1).sum()),
                          result=label if comparable == target else "Pending")
            for ref in refs:
                record[f"{ref}_gain"] = gains[ref]
                record[f"{ref}_wins"] = int(wins[ref])
                record[f"{ref}_ties"] = int(deltas[ref].eq(0).sum())
            output.append(record)
    return pd.DataFrame(output)


def adaptive_scorecard(data, names, metrics, conditions, condition_name, probcover_path, directory, focus):
    st.subheader("Adaptive weights by annotation condition")
    metric = st.selectbox("Scorecard readout", list(metrics), format_func=metrics.get, key="adaptive_scorecard_metric")
    st.caption("The primary readout is the 300-epoch neural classifier. Cosine 1NN is a separate evaluation of the same labeled images. Full-grid studies use 17 paired budgets from 400 to 2,000 labels per condition. The table shows five planned budgets for the smaller neural screens. A full-grid condition meets the threshold at a mean gain of at least 0.50 percentage points and at least 14 strict wins against each required reference.")
    results = condition_results(data, metric, ADAPTIVE_NAMES, conditions)
    published_path = directory / "uncertain_uncovered/scorecard.csv"
    verified = pd.DataFrame()
    if published_path.is_file():
        archive = pd.read_csv(published_path)
        if "joint_with_released_u" in archive:
            verified = archive[archive.metric.eq(metric)].set_index(["method","condition"],verify_integrity=True)
    summary = []
    for method, rows in results.groupby("candidate", sort=False):
        met = rows.loc[rows.result.isin(["Meets criterion","Screen passed"]), "condition"].map(condition_name).tolist()
        entry = {"Weight": names[method], "Planned budgets":int(rows.planned.iloc[0]), "Complete conditions": f"{rows.pairs.eq(rows.planned).sum()} / {len(rows)}",
                        "Conditions meeting criterion": ", ".join(met) if met else "—",
                        "Joint wins · lab U": f"{rows.joint.sum()} / {rows.pairs.sum()}"}
        if not verified.empty:
            key = (method,"all_ten")
            paper = verified.loc[key] if key in verified.index else None
            entry["Joint wins · released U"] = f"{int(paper.joint_with_released_u)} / {int(paper.budgets)}" if paper is not None else "—"
        summary.append(entry)
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    candidate = st.selectbox("Weight for paired results", list(dict.fromkeys([focus, "outer_bootstrap_support", "uncovered_support", "vote_discount_support", *ADAPTIVE_NAMES])), format_func=names.get, key="adaptive_scorecard_candidate")
    if metric == "mlp" and candidate in FIVE_BUDGET_ARMS:
        st.caption("This arm has a five-budget neural screen at 400, 800, 1,200, 1,600 and 2,000. A condition passes at ≥0.50 pp mean gain and ≥4/5 wins against each required reference. The full seventeen-budget threshold applies only if the arm is promoted.")
        tested = results[results.candidate.eq(candidate)]
        if candidate in ("observed_agreement_slope", "projected_radius_gain", *RAW_SUPPORT_ABLATIONS, "budget_radius_support","equal_mass_support") and tested.pairs.eq(5).all():
            passed = set(tested.loc[tested.result.eq("Screen passed"), "condition"])
            synthetic = [f"{family}{rate}" for family in ("asym","sym") for rate in (20,30,40,50)]
            family_passed = any(all(f"{family}{rate}" in passed for rate in (20,30,40,50)) for family in ("asym","sym"))
            if candidate in ("budget_radius_support","equal_mass_support"):
                scopes = [name for name, ok in [("clean","clean" in passed),("symmetric",all(f"sym{k}" in passed for k in (20,30,40,50))),
                          ("asymmetric",all(f"asym{k}" in passed for k in (20,30,40,50))),
                          ("full grid","clean" in passed and len(passed & set(synthetic))>=6)] if ok]
                st.markdown("**Native scopes qualifying for confirmation:** "+(", ".join(scopes) if scopes else "none")+".")
            else:
                promote = ("clean" in passed and len(set(synthetic) & passed)>=6) or family_passed
                st.markdown("**The arm meets its promotion rule.**" if promote else "**The arm falls below its promotion rule.**")
    projected_deltas = None
    if candidate in ("projected_radius_gain", *RAW_SUPPORT_ABLATIONS, *RADIUS_ARMS, *MASS_ARMS) and probcover_path.is_file():
        ref = pd.read_csv(probcover_path).query("method == 'probcover'")
        cand = data[data.method.eq(candidate) & data.budget.between(400, 2000)]
        if metric == "mlp":
            cand = cand[cand.budget.isin(SCREEN)]
        pair = cand.dropna(subset=[metric]).merge(ref[["condition","budget","seed","annotation_sha256",metric]],
                         on=["condition","budget","seed","annotation_sha256"], suffixes=("", "_ref"), validate="one_to_one")
        projected_deltas = pair.assign(delta=(pair[metric]-pair[metric+"_ref"]).round(8)).groupby("condition").delta
    displayed = []
    for _, row in results[results.candidate.eq(candidate)].iterrows():
        out = {"Condition":condition_name(row.condition), "Pairs":f"{row.pairs} / {row.planned}"}
        for ref in [*REQUIRED, "js", *support_controls(candidate)]:
            out[names[ref]] = f"{row[ref+'_gain']:+.2f} · {int(row[ref+'_wins'])}W / {int(row[ref+'_ties'])}T" if row.pairs else "Pending"
        if projected_deltas is not None:
            d = projected_deltas.get_group(row.condition) if row.condition in projected_deltas.groups else None
            out["Published plain ProbCover"] = f"{d.mean():+.2f} · {d.gt(0).sum()}W / {len(d)}" if d is not None else "Pending"
        out["Joint wins · lab U"] = f"{row.joint} / {row.pairs}"
        if candidate in ("budget_radius_support","equal_mass_support"):
            out["Joint wins · all five controls"] = f"{int(row.required_joint)} / {row.pairs}"
        key = (candidate,row.condition)
        if key in verified.index:
            paper = verified.loc[key]
            if int(paper.joint_wins)!=int(row.joint) or int(paper.budgets)!=int(row.pairs):
                raise ValueError("Released-comparator audit disagrees with the matched lab-U scorecard")
            out["Joint wins · released U"] = f"{int(paper.joint_with_released_u)} / {int(paper.budgets)}"
            out["Released U-Herding"] = f"{paper.released_uherding_byol_gain_pp:+.2f} · {int(paper.released_uherding_byol_wins)}W"
            out["Published plain ProbCover"] = f"{paper.probcover_gain_pp:+.2f} · {int(paper.probcover_wins)}W"
        out["Result"] = row.result
        displayed.append(out)
    st.caption("Each reference cell gives mean gain in percentage points and strict wins. Both joint counts require beating MaxHerding and the original 1+u at the same budget. The third reference is either fixed-bandwidth lab U or the authors’ released U-Herding with its own cold start and adaptive bandwidth. The condition criterion uses lab U. The 17 budgets share nested labeled images and the same test images.")
    st.dataframe(pd.DataFrame(displayed), hide_index=True, width="stretch")
    if candidate in ("sqrt_uncovered_support","sqrt_vote_discount_support"):
        study = directory / "root_support/summary.csv"
        if study.is_file():
            with st.expander("Square-root weight vs original votes and published selectors",expanded=True):
                st.caption("These are original-pool results across the seventeen budgets. Independent, fresh-noise confirmation is reported separately when measured.")
                raw = pd.read_csv(study).query("method == @candidate and metric == @metric").copy()
                raw["Gain and strict wins"] = [f"{g:+.2f} pp · {w}W / {n}" for g,w,n in zip(raw.mean_pp,raw.wins,raw.n)]
                all_refs = raw.pivot(index="condition",columns="reference",values="Gain and strict wins").reindex(["all_ten","clean","cifar100n",*conditions[2:]])
                all_refs.index = ["All ten settings" if c=="all_ten" else condition_name(c) for c in all_refs.index]
                direct = "uncovered_support" if candidate=="sqrt_uncovered_support" else "vote_discount_support"
                main = all_refs.reindex(columns=[direct,*REQUIRED,"released_uherding_byol","probcover"])
                st.dataframe(main.rename(columns=names).rename_axis("Condition").reset_index(),width="stretch",hide_index=True)
                other = [ref for ref in ["uncovered_support","js","broadcast_js","typiclust","npc","weighted_npc"] if ref!=direct and ref in all_refs]
                if other:
                    st.caption("Additional selectors use the same budget, annotations, feature bank and readout. The NPC and Weighted NPC columns score their released labeled images with the same all-label classifier. Netta’s filtered final classifier has its own separately labeled comparison.")
                    labels = {**names,"typiclust":"Published TypiClust","npc":"NPC labeled images · shared readout","weighted_npc":"Weighted NPC labeled images · shared readout"}
                    st.dataframe(all_refs[other].rename(columns=labels).rename_axis("Condition").reset_index(),width="stretch",hide_index=True)
        fresh = directory/"root_support/confirmation"
        confirmation = fresh/"paired_cells.csv"
        filename = "accuracy.csv" if metric=="mlp" else "one_nn.csv"
        if candidate=="sqrt_vote_discount_support" and (confirmation.is_file() or (fresh/filename).is_file()):
            with st.expander("Square-root votes · independent high-noise confirmation",expanded=True):
                st.caption("Two independent head seeds (101 and 202), with separate synthetic draws at symmetric and asymmetric 50%. Clean and CIFAR-100N keep their original annotations. The native criterion requires ≥0.50 pp mean gain and ≥4/5 wins against each of raw votes, Max, fixed-bandwidth U and 1+u, on both folds separately.")
                if confirmation.is_file():
                    cells=pd.read_csv(confirmation)
                else:
                    arms=pd.read_csv(fresh/filename)
                    primary=pd.read_csv(directory/"density/confirmation"/filename)
                    h=pd.read_csv(directory/"support_confirmation"/filename).query("scope=='five'")
                    pc=pd.read_csv(directory/"fresh_probcover"/filename).query("scope=='five'")
                    refs=pd.concat([arms[arms.method.eq("vote_discount_support")],primary[primary.method.isin(REQUIRED)],h,pc])
                    keys=["replicate","condition","budget","seed","annotation_sha256"]
                    cells=arms[arms.method.eq(candidate)][keys+["method",metric]].merge(
                        refs[keys+["method",metric]].rename(columns={"method":"reference",metric:"reference_accuracy"}),on=keys,validate="one_to_many")
                    cells=cells.rename(columns={metric:"candidate_accuracy"})
                    cells["delta_pp"]=cells.candidate_accuracy-cells.reference_accuracy
                    cells["metric"]=metric
                cells=cells[cells.metric.eq(metric)]
                if "method" in cells:
                    cells=cells[cells.method.eq(candidate)]
                if cells.empty:
                    st.info("Waiting for measured pairs for this readout.")
                else:
                    required=["vote_discount_support",*REQUIRED]
                    refs=[*required,"uncovered_support","probcover"]
                    fresh_rows=[]
                    for (fold,c),g in cells.groupby(["replicate","condition"],sort=False):
                        entry={"Fold":fold,"Condition":condition_name(c)}
                        passed={}
                        for ref in refs:
                            q=g[g.reference.eq(ref)]
                            if q.budget.duplicated().any() or not q.budget.isin(SCREEN).all():
                                raise ValueError("Unexpected square-root confirmation budget")
                            d=q.delta_pp.round(7)
                            passed[ref]=None if len(d)!=5 else d.mean()>=.5-1e-8 and d.gt(0).sum()>=4
                            entry[names[ref]]=f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                        for criteria,label in [(required,"All four controls"),(["uncovered_support","probcover"],"H and plain ProbCover")]:
                            masks=[passed[r] for r in criteria]
                            entry[label]="Pending" if None in masks else "Meets criterion" if all(masks) else "Below criterion"
                        fresh_rows.append(entry)
                    result=pd.DataFrame(fresh_rows)
                    st.dataframe(result,hide_index=True,width="stretch")
                    if metric=="mlp":
                        for label,benefit,subset in [("All four controls","High-noise settings meeting the criterion on both folds",["sym50","asym50"]),("H and plain ProbCover","Fixed-human comparison on both heads",["cifar100n"])]:
                            cases=[]
                            for c in subset:
                                part=result.loc[result.Condition.eq(condition_name(c)),label]
                                verdict="pending" if len(part)<2 or part.eq("Pending").any() else "passed" if part.eq("Meets criterion").all() else "below criterion"
                                cases.append(f"{condition_name(c)} {verdict}")
                            st.caption(benefit+": "+", ".join(cases)+".")
                    st.download_button("Download fresh square-root matched accuracies",cells.to_csv(index=False),"square_root_vote_confirmation_pairs.csv","text/csv")
                    fixed=fresh/"fixed_label_intervals.csv"
                    if metric=="mlp" and fixed.is_file():
                        st.markdown("**Fixed human and clean labels · three classifier seeds**")
                        ci=pd.read_csv(fixed,dtype={"head":str}).query("head=='three_heads'").copy()
                        ci["Condition"]=ci.condition.map(lambda c: "Human gain minus clean gain" if c=="human_minus_clean" else condition_name(c))
                        ci["Reference"]=ci.reference.map(names)
                        st.caption("Average over five budgets and evaluation seeds 0, 101 and 202 for each fixed annotation vector. The class-stratified paired 95% intervals use the same 10,000 clean test images across heads and budgets.")
                        cols={"Condition":"Condition","Reference":"Reference","mean_pp":"Mean gain (pp)","lower_95_pp":"95% lower","upper_95_pp":"95% upper"}
                        st.dataframe(ci[list(cols)].rename(columns=cols).round(3),hide_index=True,width="stretch")
        new_pools=directory/"root_support/pool_confirmation"
        source=new_pools/filename
        if candidate=="sqrt_vote_discount_support" and source.is_file():
            with st.expander("Square-root votes · two 40,000-image pools",expanded=True):
                st.caption("The primary fixed-human question is whether the square root beats raw votes, H and published plain ProbCover on both pools. The 50% synthetic comparisons use each pool’s own annotations. The two pools share 35,576 images and the same test set.")
                new=pd.read_csv(source)
                control_path=directory/("native_pool_confirmation/accuracy.csv" if metric=="mlp" else "uncertain_pool_confirmation/one_nn.csv")
                herd=pd.read_csv(control_path)
                pc=pd.read_csv(directory/"native_pool_confirmation/probcover"/filename)
                parts=pd.concat([new,herd[herd.method.isin(["uncovered_support",*REQUIRED])],pc],ignore_index=True)
                parts=parts[parts.budget.isin(SCREEN)&parts.condition.isin(["clean","cifar100n","sym50","asym50"])]
                refs=["vote_discount_support","uncovered_support","probcover",*REQUIRED]
                wide=parts.pivot(index=["pool_seed","condition","budget","annotation_sha256"],columns="method",values=metric).reindex(columns=[candidate,*refs])
                panel=[]
                for (pool,c),g in wide.groupby(level=["pool_seed","condition"]):
                    row={"Pool":pool,"Condition":condition_name(c)}
                    status={}
                    for ref in refs:
                        d=(g[candidate]-g[ref]).dropna().round(7)
                        row[names[ref]]=f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                        status[ref]=None if len(d)!=5 else d.mean()>=.5-1e-8 and d.gt(0).sum()>=4
                    for check,title in [(refs[:3],"Raw votes, H and PC"),(["vote_discount_support",*REQUIRED],"Raw votes and three herding controls")]:
                        passed=[status[k] for k in check]
                        row[title]="Pending" if None in passed else "Meets criterion" if all(passed) else "Below criterion"
                    panel.append(row)
                out=pd.DataFrame(panel)
                st.dataframe(out,hide_index=True,width="stretch")
                if metric=="mlp":
                    target=out.loc[out["Condition"].eq(condition_name("cifar100n")),"Raw votes, H and PC"]
                    verdict="pending" if len(target)<2 or target.eq("Pending").any() else "confirmed" if target.eq("Meets criterion").all() else "below criterion"
                    st.caption("Fixed human versus all three primary references on both pools: "+verdict+". The criterion requires ≥0.50 pp and ≥4/5 wins against every reference on each pool.")
                st.download_button("Download square-root 40k pool checkpoints",source.read_bytes(),"square_root_40k_"+metric+".csv","text/csv")
    if candidate in RADIUS_ARMS:
        st.caption("The constant-radius arm uses the same intended average edge count across 19 batches. Qualifying the adaptive radius requires beating this control, original H, MaxHerding, fixed-bandwidth U and 1+u separately. The fixed-radius arm is the component control.")
        scales = directory / "budget_radius/scales.csv"
        if scales.is_file():
            with st.expander("Measured neighborhood sizes before each batch"):
                geometry = pd.read_csv(scales).sort_values(["purchased","method"])
                geometry["method"] = geometry.method.map(names)
                columns = {"method":"Rule","purchased":"Already labeled","mean_neighbors":"Mean neighbors","open_images":"Images still open","cutoff":"Similarity cutoff"}
                st.dataframe(geometry[list(columns)].rename(columns=columns).round(4),hide_index=True,width="stretch")
    if candidate in MASS_ARMS:
        st.caption("The local rule gives every image 19 possible representatives. The global control uses exactly the same total of 855,000 directed links. Each open target votes once for every representative on its list. The native criterion compares against matched total links, original H, Max, lab U and 1+u.")
    if candidate == "shared_uncovered_support":
        st.caption("For the one-vote weight, each condition also has to clear the same threshold against raw H. This direct comparison isolates the effect of sharing one vote across all neighbors. Plain ProbCover is a published contextual reference.")
    if candidate == "integrated_uncovered_support":
        st.caption("The direct control H counts uncovered neighbors at one radius. This weight integrates that count over every Gaussian similarity cutoff, with the same outer Gaussian selector. The gate includes raw H and all three herding references.")
    if candidate == "per_pick_uncovered_support":
        st.caption("Raw H holds the counts fixed for the whole batch. This arm refreshes the counts after each location is chosen. Its gate requires each condition to clear the same threshold against raw H as well as the three herding references. Both arms request labels only after 100 choices.")
        archive = directory / "per_pick_support/acquisition.csv"
        if archive.is_file():
            with st.expander("How much uncovered demand changes inside a batch"):
                audit = pd.read_csv(archive)
                audit["Votes already covered (%)"] = 100*(1-audit.frozen_before_last_votes/audit.frozen_start_votes)
                st.caption("On the frozen-H comparator’s trajectory, count its initial votes and how many still represent uncovered images before choosing the last image of the batch. The overlap column compares all labeled images so far on the frozen and refreshed trajectories.")
                st.dataframe(audit.rename(columns={"budget":"Budget", "frozen_start_votes":"Initial votes", "frozen_before_last_votes":"Still open before last choice","shared_purchases":"Labeled images in common"}).round(2),hide_index=True,width="stretch")
    if candidate in VIEW_ARMS:
        two_view_controls(data, candidate, names, metric, conditions, condition_name)
    with st.expander("Operating ranges and direct component comparisons"):
        scores = data[data.budget.between(400, 2000)].pivot(index=["condition", "budget"], columns="method", values=metric)
        matched_controls = {
            "equal_mass_support":["global_equal_edges_support","uncovered_support"],
            "global_equal_edges_support":["equal_mass_support","uncovered_support"],
            "budget_radius_support":["fixed_mean_radius_support","uncovered_support"],
            "fixed_mean_radius_support":["budget_radius_support","uncovered_support"],
            "integrated_uncovered_support":["uncovered_support"],
            "per_pick_uncovered_support":["uncovered_support"],
            "shared_uncovered_support":["uncovered_support"],
            "view_disagreement_support":["view_ambiguity_support","uncovered_support","outer_bootstrap_support"],
            "view_ambiguity_support":["view_disagreement_support","uncovered_support","outer_bootstrap_support"],
            "projected_radius_gain":["open_target", "uncovered_support"],
            "observed_agreement_slope":["rising_coverage_slope"], "rising_coverage_slope":["observed_agreement_slope"],
            "radius_degree": ["sqrt_radius_degree"], "sqrt_radius_degree":["radius_degree"],
            "open_target":["sqrt_open_target"], "sqrt_open_target":["sqrt_radius_degree","open_target"],
            "partition_uniform":["partition_static","partition_population"], "partition_population":["partition_uniform"],
            "partition_static":["partition_uniform"], "neighbor_vopt":["linear_vopt"], "linear_vopt":["neighbor_vopt"],
            "uncovered_support":["vote_discount_support","sqrt_uncovered_support","inner_bootstrap_support","outer_bootstrap_support"],
            "inner_bootstrap_support":["uncovered_support","outer_bootstrap_support"],
            "outer_bootstrap_support":["uncovered_support","inner_bootstrap_support"],
            "vote_discount_support":["uncovered_support","sqrt_vote_discount_support"],
            "sqrt_uncovered_support":["uncovered_support","sqrt_vote_discount_support"],
            "sqrt_vote_discount_support":["vote_discount_support","sqrt_uncovered_support"],
            "posterior_variance":["count_variance"], "count_variance":["posterior_variance"],
        }
        choices = [*REQUIRED, "js", *matched_controls.get(candidate, [])]
        control = st.selectbox("Reference for operating ranges", choices, format_func=names.get, key="adaptive_regime_reference")
        pair = scores.reindex(columns=[candidate, control]).dropna()
        difference = (pair[candidate]-pair[control]).round(8)
        cond, budget = difference.index.get_level_values("condition"), difference.index.get_level_values("budget")
        masks = {"All ten settings":cond.isin(conditions), "Clean":cond=="clean", "CIFAR-100N · human":cond=="cifar100n",
                 "Symmetric 20–50%":cond.str.startswith("sym"), "Asymmetric 20–50%":cond.str.startswith("asym"),
                 "400–800 labels · all settings":budget<=800, "900–1,200 labels · all settings":(budget>800) & (budget<=1200),
                 "1,300–2,000 labels · all settings":budget>1200}
        output = []
        for label, mask in masks.items():
            d = difference[mask]
            output.append({"Range":label, "Mean gain (pp)":d.mean(), "Wins":d.gt(0).sum(), "Ties":d.eq(0).sum(), "Pairs":len(d)})
        st.dataframe(pd.DataFrame(output).round(3), hide_index=True, width="stretch")
        st.caption("Each observed condition–budget pair contributes equally. Choose a related weight as the reference to isolate the effect of the selected component. Partial exports show the count of available pairs.")
        curves = directory / "support/component_curves.csv"
        estimates = directory / "support/component_effects.csv"
        if candidate in ("uncovered_support","open_target","radius_degree") and curves.is_file() and estimates.is_file():
            st.markdown("**Which parts of H produce the gain?**")
            st.caption("All four arms use the same original MaxHerding first batch, Gaussian score and classifier. Choose whether each target counts itself or its full radius neighborhood, and whether all images or only uncovered images count.")
            level = st.selectbox("Component comparison condition",["all_ten",*conditions],format_func=lambda c:"All ten settings" if c=="all_ten" else condition_name(c),key="hard_support_components")
            measured = pd.read_csv(curves).query("metric == @metric")
            if level!="all_ten":
                measured = measured[measured.condition.eq(level)]
            arms = measured[["maxherding","radius_degree","open_target","uncovered_support"]].mean()
            matrix = pd.DataFrame({"Images counted":["All images","Only uncovered images"],"Target itself (%)":[arms.maxherding,arms.open_target],
                                   "Its radius neighborhood (%)":[arms.radius_degree,arms.uncovered_support]})
            st.dataframe(matrix.round(3),hide_index=True,width="stretch")
            effects = pd.read_csv(estimates).query("metric == @metric and condition == @level").copy()
            contrasts = {"H_minus_Max":"H minus MaxHerding", "degree_minus_Max":"All-neighbor count minus MaxHerding",
                         "open_self_minus_Max":"Open target minus MaxHerding", "H_minus_degree":"H minus all-neighbor count",
                         "H_minus_open_self":"H minus open target", "interaction":"Interaction · difference of the two neighborhood effects"}
            effects["Comparison"] = effects.contrast.map(contrasts)
            labels = {"Comparison":"Comparison","mean_pp":"Mean contrast (pp)","lower_95_pp":"95% lower","upper_95_pp":"95% upper","wins":"Wins","ties":"Ties","budgets":"Pairs"}
            st.dataframe(effects[list(labels)].rename(columns=labels).round(3),hide_index=True,width="stretch")
            st.caption("The interaction subtracts the neighborhood effect with all images from the neighborhood effect with only uncovered images. The 95% intervals quantify test-image variation on the fixed original training histories.")
    decision_file, checkpoints = st.columns(2)
    decision_file.download_button("Download condition scorecard", results.to_csv(index=False), "adaptive_"+metric+"_summary.csv", "text/csv")
    checkpoints.download_button("Download measured checkpoints", data.to_csv(index=False), "adaptive_native_checkpoints.csv", "text/csv")

    external_specs = [
        ("Plain ProbCover", "probcover", probcover_path, "greedily covers targets inside a fixed radius"),
        ("Published TypiClust", "typiclust", directory / "partition/published_typiclust/accuracy.csv",
         "selects typical images from underrepresented clusters"),
        ("Published U-Herding", "released_uherding_byol", directory / "published_uherding/accuracy.csv",
         "uses the authors’ selector with adaptive Gaussian bandwidth, its native margin and a 35,000-candidate cap"),
    ]
    for name, method, native_file, acquisition in external_specs:
        file = native_file
        if method != "probcover" and metric == "one_nn" and native_file.with_name("one_nn.csv").is_file():
            file = native_file.with_name("one_nn.csv")
        if file.is_file():
            with st.expander(f"Contextual comparison with {name}"):
                st.caption(f"{name} {acquisition}, starting with its own first 100. It uses the same pool, annotation draw, trainer and test set. Delta is the selected target weight minus this external selector.")
                reference = pd.read_csv(file)
                reference = reference[reference.method.eq(method)]
                pair_keys = ["condition", "budget", "seed", "annotation_sha256"]
                observed = data[data.method.eq(candidate) & data.budget.between(400, 2000)].dropna(subset=[metric])
                paired = observed.merge(reference[pair_keys+[metric]], on=pair_keys, suffixes=("", "_external"), validate="one_to_one")
                expected = observed.merge(reference[["condition", "budget"]], on=["condition","budget"], validate="one_to_one")
                if len(paired) != len(expected):
                    raise ValueError(f"{name} uses different annotation draws or seeds")
                if paired.empty:
                    st.info("Waiting for matching checkpoints.")
                else:
                    paired["gain"] = (paired[metric] - paired[metric+"_external"]).round(8)
                    stats = paired.groupby("condition").gain.agg(**{"Mean gain (pp)":"mean", "Wins":lambda v:v.gt(0).sum(),
                                                                 "Ties":lambda v:v.eq(0).sum(), "Pairs":"count"}).reset_index()
                    stats["condition"] = stats.condition.map(condition_name)
                    st.dataframe(stats.rename(columns={"condition":"Noise condition"}).round(3), hide_index=True, width="stretch")
                    c = st.selectbox(f"Budgets vs {name}",conditions,format_func=condition_name,key="external_budget_"+method)
                    curve = paired[paired.condition.eq(c)].sort_values("budget")
                    columns = {"budget":"Labels",metric:names[candidate]+" (%)",metric+"_external":name+" (%)","gain":"Gain (pp)"}
                    st.dataframe(curve[list(columns)].rename(columns=columns).round(3),hide_index=True,width="stretch")

    interval_file = next(directory / name.replace("accuracy.csv", "paired_intervals.csv")
                         for name, methods in ADAPTIVE_FILES.items() if candidate in methods)
    if interval_file.is_file():
        with st.expander("Original screen · paired test-image intervals"):
            intervals = pd.read_csv(interval_file)
            use = intervals[intervals.method.eq(candidate) & intervals.metric.eq(metric)].copy()
            if len(use):
                use["Condition"] = use.condition.map(condition_name)
                use["Reference"] = use.reference.map(lambda m:names.get(m,m))
                interval_table(use, ["Condition","Reference"])
            else:
                st.info("Waiting for this readout’s paired test-image export.")

    return candidate


def two_view_controls(data, candidate, names, metric, conditions, condition_name):
    other = next(method for method in VIEW_ARMS if method != candidate)
    direct = [other, "uncovered_support", "outer_bootstrap_support"]
    window = SCREEN if metric == "mlp" else range(400, 2001, 100)
    scores = data[data.budget.isin(window)].pivot(index=["condition","budget"], columns="method", values=metric)
    scores = scores.reindex(columns=[candidate, *direct, *REQUIRED])
    differences = scores.drop(columns=candidate).rsub(scores[candidate], axis=0).round(8)
    st.markdown("**Two-encoder comparisons**")
    st.caption("Both new arms use the same labels and the same pair of image encoders during acquisition. Only the definition of uncertainty changes between them. The H and H(1+u) controls use BYOL alone. Every classifier and evaluation uses BYOL.")
    records, passed = [], set()
    for condition in conditions:
        part = differences.loc[condition]
        record = {"Condition":condition_name(condition)}
        for ref in direct:
            gain = part[ref].dropna()
            record[names[ref]] = f"{gain.mean():+.2f} pp · {gain.gt(0).sum()}W / {len(gain)}" if len(gain) else "Pending"
        records.append(record)
        original = part[list(REQUIRED)].dropna()
        if len(original)==5 and original.mean().ge(.5-1e-10).all() and original.gt(0).sum().ge(4).all():
            passed.add(condition)
    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
    if metric!="mlp" or candidate!=VIEW_ARMS[0]:
        return
    summary = []
    synthetic = [c for c in conditions if c.startswith(("sym","asym"))]
    domains = {"Clean and synthetic":["clean",*synthetic], "Symmetric":[c for c in synthetic if c.startswith("sym")],
               "Asymmetric":[c for c in synthetic if c.startswith("asym")]}
    for label, selected in domains.items():
        part = differences[differences.index.get_level_values("condition").isin(selected)].dropna()
        condition_gate = ("clean" in passed and len(passed.intersection(synthetic))>=6) if label=="Clean and synthetic" else set(selected)<=passed
        complete = len(part)==5*len(selected)
        verdict = "Meets criterion" if condition_gate and part[direct].mean().gt(0).all() else "Below criterion"
        summary.append({"Claim":label, "Paired budgets":f"{len(part)} / {5*len(selected)}",
                        "Result":verdict if complete else "Pending"})
    st.caption("The neural rule requires a per-condition gain of at least 0.50 pp and four wins out of five against each herding reference. A broad claim needs clean and six of eight synthetic settings. A family claim needs all four rates. Each claim also requires a positive mean gain over all three direct controls on its domain. Fixed human noise is shown separately above.")
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")


def partition_pilot(directory, names, condition_name):
    seeds = [20261221, 20261222]
    files = [directory / f"small_{seed}.csv" for seed in seeds]
    if not all(path.is_file() for path in files):
        return
    with st.expander("Cluster share ablation · two 5,000-image pools · cosine 1NN"):
        st.caption("Each pool has its own fixed partition and matching first 100 labeled images. Synthetic noise draws vary across pools. The human condition uses the fixed aligned CIFAR-100N labels. The two pools overlap by 531 training images and share the 10,000 clean test images.")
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
            st.caption("Each pool has its own 100-way spherical partition and fresh synthetic annotation draws. Four weights isolate the effects of class disagreement and labeled count in each cluster. The full-pool tables above use the neural classifier and 1NN on a separate set of histories.")
            summary = pd.read_csv(posterior)
            labels = {**names, "posterior_reduction":"One-label variance reduction", "count_reduction":"Count-only reduction"}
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
    neural = directory / "density/confirmation/accuracy.csv"
    nearest = neural.with_name("one_nn.csv")
    if not neural.is_file() and not nearest.is_file():
        return
    with st.expander("Square-root radius count · two classifier and noise replications"):
        st.caption("Each arm uses the same pool, annotations and neural head seed within a replication. Evaluate at 400, 800, 1,200, 1,600 and 2,000 labeled images. The clean and fixed human annotations are reused. For synthetic settings, both the annotation draw and head seed change between replications.")
        metric = st.selectbox("Density replication readout", list(metrics), format_func=metrics.get, key="adaptive_density_repl_metric")
        reference = st.selectbox("Density replication reference", list(REQUIRED), format_func=names.get, key="adaptive_density_repl_ref")
        path = nearest if metric=="one_nn" and nearest.is_file() else neural
        if not path.is_file():
            st.info("Waiting for this readout.")
            return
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
        st.download_button("Download density replication checkpoints", path.read_bytes(), "density_replication_"+metric+".csv", "text/csv")


def density_profile(directory, metrics):
    file = directory / "density/error_profile.csv"
    if not file.is_file():
        return
    with st.expander("Square-root radius count · gains by test-image density"):
        st.caption("After acquisition, test images were grouped by how many training images lay inside radius 0.65. Each table cell is the accuracy difference in percentage points between square-root density and MaxHerding, averaged across ten conditions and the budgets in that window.")
        confirmed = file.parent / "confirmation/error_profile.csv"
        if confirmed.is_file():
            cohorts = {"Original seed-zero grid":file, "Two independent draws and head seeds":confirmed}
            cohort = st.selectbox("Density profile cohort", list(cohorts), key="adaptive_profile_cohort")
            file = cohorts[cohort]
            if file == confirmed:
                st.caption("Both folds contribute five neural budgets. The early window contains 400 and 800 labels. The late window contains 1,200, 1,600 and 2,000. Clean and human annotations are fixed across folds.")
        metric = st.selectbox("Test density readout", list(metrics), format_func=metrics.get, key="adaptive_test_density")
        rows = pd.read_csv(file).query("metric == @metric").copy()
        rows["gain"] = 100 * (rows.sqrt_correct - rows.max_correct) / rows.n
        by_bin = rows.pivot_table(index="phase", columns="density_bin", values="gain")
        totals = rows.groupby("phase")[["sqrt_correct", "max_correct", "n"]].sum()
        by_bin["All images"] = 100 * (totals.sqrt_correct - totals.max_correct) / totals.n
        by_bin = by_bin.reindex(index=["400-800", "1200-2000"], columns=[*rows.density_bin.unique(), "All images"])
        st.dataframe(by_bin.rename_axis(index="Acquired labels", columns="Radius neighbors").round(2), width="stretch")

def direct_probcover_scorecard(data, candidates, names, metrics, conditions, condition_name, herding, directory):
    if len(candidates) > 1:
        st.subheader("Discounted repeat coverage vs. plain ProbCover")
        weight, readout = st.columns(2)
        candidate = weight.selectbox("Repeat coverage rule", candidates, format_func=names.get, key="repeat_weight")
        metric = readout.selectbox("Scorecard readout", list(metrics), format_func=metrics.get, key="repeat_metric")
    else:
        st.subheader("Gaussian tie-break vs. plain ProbCover")
        st.caption("Both arms maximize the exact count of newly covered targets at every pick. Only ties change. The proposed rule chooses the tied candidate with the greatest ordinary Gaussian coverage improvement.")
        candidate = candidates[0]
        selections = directory / "probcover_ties/ties.csv"
        if selections.is_file():
            details = pd.read_csv(selections)
            st.caption(f"{details.tied_candidates.gt(1).sum():,} of {len(details):,} picks after the shared first 100 had multiple equally good candidates by plain coverage. The Gaussian rule changed the release-order choice on {details.changed_tie.sum():,} of those picks on this trajectory.")
        candidate_rows = data[data.method.eq(candidate) & data.budget.between(400, 2000)]
        if not candidate_rows.empty:
            keys = ["condition", "budget", "seed", "annotation_sha256"]
            direct = data[data.method.eq("probcover")]
            for readout, label in metrics.items():
                comp = candidate_rows.dropna(subset=[readout]).merge(direct[keys+[readout]], on=keys, validate="one_to_one", suffixes=("", "_ref"))
                if comp.empty:
                    continue
                external = herding[herding.method.isin(REQUIRED)].pivot(index=keys, columns="method", values=readout)
                comp = comp.set_index(keys).join(external, how="inner", validate="one_to_one")
                gain = (comp[readout]-comp[readout+"_ref"]).round(8)
                joint = comp[list(REQUIRED)].rsub(comp[readout], axis=0).round(8).gt(0).all(axis=1)
                st.markdown(f"**{label}** · {gain.mean():+.2f} pp versus **plain ProbCover**, winning {gain.gt(0).sum()} of {len(gain)} paired budgets and settings. At those same checkpoints it beats all three herding controls together {joint.sum()}/{len(joint)} times.")
        metric = st.selectbox("Tie-break scorecard readout", list(metrics), format_func=metrics.get, key="ties_metric")
    st.caption("A condition meets the criterion at a mean gain of at least 0.50 percentage points and at least 14 strict wins in 17 paired budgets (400 to 2,000 labels) against the original all-labeled image ProbCover. All arms share ProbCover’s first 100.")
    selected = data[data.budget.between(400,2000)].pivot(index=["condition","budget"], columns="method", values=metric)
    references = ["probcover", "additive_probcover", *(m for m in candidates if m != candidate)]
    output = []
    for condition in conditions:
        scores = selected.loc[condition].reindex(columns=[candidate, *references])
        record = {"Condition":condition_name(condition)}
        for ref in references:
            gains = (scores[candidate] - scores[ref]).dropna().round(8)
            wins = int(gains.gt(0).sum())
            n = len(gains)
            record[names[ref]] = f"{gains.mean():+.2f} pp · {wins}W / {n}" if n else "Pending"
            if ref == "probcover":
                record["Result vs. ProbCover"] = ("Meets criterion" if gains.mean() >= 0.5-1e-10 and wins >= 14 else "Below criterion") if n == 17 else "Pending"
        output.append(record)
    st.dataframe(pd.DataFrame(output), hide_index=True, width="stretch")
    st.download_button("Download all ProbCover checkpoints for this study", data.to_csv(index=False), candidate+"_paired.csv", "text/csv")
    if candidate == "error_repeat_probcover":
        repeat_confirmation(directory / "repeat_probcover/confirmation", names, metrics, condition_name)
    return candidate


def repeat_confirmation(folder, names, metrics, condition_name):
    file, contexts = folder / "accuracy.csv", folder / "npc_paired.csv"
    with st.expander("Symmetric-error inversion · focused replication"):
        st.caption("The original 17-budget study identified CIFAR-100N and symmetric 50% as the two settings to check again. Clean and asymmetric 40% are additional checks. The follow-up uses two head seeds and five budgets. Human labels and clean labels stay fixed. Synthetic labels are redrawn independently for each head.")
        if file.is_file():
            rows = pd.read_csv(file)
            if not rows.budget.isin(SCREEN).all() or rows.groupby(["seed","condition"]).annotation_sha256.nunique().gt(1).any():
                raise ValueError("Unmatched budget or annotations in the focused ProbCover check")
            metric = st.selectbox("Repeat coverage replication readout",list(metrics),format_func=metrics.get,key="repeat_confirmation_metric")
            cases, refs = ["cifar100n","sym50","clean","asym40"], ["probcover","fixed_repeat_probcover"]
            scores = rows.pivot(index=["seed","condition","budget"],columns="method",values=metric).reindex(columns=["error_repeat_probcover",*refs])
            gains = scores[refs].rsub(scores.error_repeat_probcover,axis=0).round(8)
            passed, output = {ref:set() for ref in refs}, []
            for condition in cases:
                for seed in (101,202):
                    subset = gains[(gains.index.get_level_values("seed")==seed) & (gains.index.get_level_values("condition")==condition)]
                    row = {"Condition":condition_name(condition),"Head seed":seed}
                    for ref in refs:
                        d = subset[ref].dropna()
                        row[names[ref]] = f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                        if len(d)==5 and d.mean()>=.5-1e-10 and d.gt(0).sum()>=4:
                            passed[ref].add((condition,seed))
                    output.append(row)
            st.dataframe(pd.DataFrame(output),hide_index=True,width="stretch")
            if metric=="mlp":
                st.caption("Qualification requires a mean gain of at least 0.50 points and four of five paired budget wins on each head.")
                for ref in refs:
                    both = [condition_name(c) for c in cases if all((c,s) in passed[ref] for s in (101,202))]
                    st.caption(f"Against {names[ref]}, {', '.join(both) if both else 'no condition'} qualified on both heads.")
            st.download_button("Download matched repeat-coverage replication",file.read_bytes(),"repeat_coverage_replication.csv","text/csv")
        else:
            st.info("The two-head replication is waiting for verified matched results.")
        if contexts.is_file():
            paired = pd.read_csv(contexts)
            st.markdown("**Original 17-budget comparison with Netta’s selectors**")
            st.caption("Matched acquisition comparisons give every labeled image to the same 300-epoch MLP. Netta’s original Framework 2 filters the labels and uses its released linear classifier. Its absolute accuracy is shown alongside the all-label candidate.")
            matched = paired[paired.readout.eq("all_labels_native_300_epoch")]
            full = paired[paired.readout.eq("released_aum_filtered_framework2_linear")]
            keys = ["condition","reference"]
            table = matched.groupby(keys).agg(**{"Candidate MLP (%)":("candidate_accuracy","mean"), "NPC labeled images · same MLP (%)":("reference_accuracy","mean"),
                                                   "Matched gain (pp)":("difference_pp","mean"),"Matched wins":("difference_pp",lambda d:d.gt(0).sum()),
                                                   "Budgets":("budget","count")})
            table["Released filtered linear (%)"] = full.groupby(keys).reference_accuracy.mean()
            table = table.reset_index()
            table["condition"], table["reference"] = table.condition.map(condition_name), table.reference.map(names)
            st.dataframe(table.rename(columns={"condition":"Condition","reference":"Selector"}).round(3),hide_index=True,width="stretch")


def support_pool_confirmation(directory, names, condition_name, focus):
    original = directory / "pool_confirmation/one_nn.csv"
    if not original.is_file():
        return
    with st.expander("Radius support · prospective 40,000-image pool checks · cosine 1NN"):
        base = ["vote_discount_support", "uncovered_support", "sqrt_vote_discount_support"]
        placement = ["outer_bootstrap_support", "inner_bootstrap_support"]
        choices = [*base, *placement]
        candidate = st.selectbox("Subpool support weight", choices, index=choices.index(focus) if focus in choices else 0,
                                 format_func=names.get, key="adaptive_support_subpool")
        later = directory / "uncertain_pool_confirmation/one_nn.csv"
        file = later if candidate in placement else original
        required = list(REQUIRED) if candidate in placement else ["maxherding", "bootstrap"]
        controls = [*required, "uncovered_support", *(m for m in placement if m != candidate)] if candidate in placement else [*required, "uherding"]
        st.caption("Two subpools share 35,576 training images and the clean test set. Each uses its own initial labeled images, radius graph and synthetic draw. CIFAR-100N uses the fixed human vector. The initial support study prespecified MaxHerding and 1+u. The later uncertainty-placement study added lab U-Herding as a third required reference and supplies that same U-Herding comparison for the earlier arms.")
        rows = pd.read_csv(file if file.is_file() else original)
        if candidate not in placement and later.is_file():
            u_rows = pd.read_csv(later).query("method == 'uherding'")
            rows = pd.concat([rows, u_rows], ignore_index=True)
        if rows.groupby(["pool_seed", "condition"]).annotation_sha256.nunique().gt(1).any():
            raise ValueError("The support replication cohorts use different annotation vectors")
        pairs = rows[rows.budget.between(400, 2000)].pivot(index=["pool_seed","condition","budget","annotation_sha256"], columns="method", values="one_nn")
        pairs = pairs.reindex(columns=[candidate,*controls])
        diffs = pairs[controls].rsub(pairs[candidate], axis=0).round(8)
        summary = []
        for (seed, condition), sub in diffs.groupby(level=["pool_seed","condition"]):
            paired = sub[required].dropna()
            total = len(paired)
            passed = paired.mean().ge(.5-1e-10).all() and paired.gt(0).sum().ge(14).all()
            row = {"Pool":seed, "Condition":condition_name(condition), "Joint pairs":f"{total} / 17"}
            for ref in controls:
                delta = sub[ref].dropna()
                row[names[ref]] = f"{delta.mean():+.2f} pp · {delta.gt(0).sum()}W / {len(delta)}" if len(delta) else "Pending"
            row["Joint wins"] = int(paired.gt(0).all(axis=1).sum()) if total else None
            if candidate not in placement:
                all_three = sub[list(REQUIRED)].dropna()
                row["Joint wins including lab U"] = f"{all_three.gt(0).all(axis=1).sum()} / {len(all_three)}"
            row["Result"] = ("Meets criterion" if passed else "Below criterion") if total==17 else "Pending"
            summary.append(row)
        st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
        exported = rows[rows.method.isin([candidate, *controls])]
        st.download_button("Download 40,000-image support checks", exported.to_csv(index=False), candidate+"_subpool_confirmation.csv", "text/csv")


def npc_context(data, candidate, published, native_path, names, metrics, condition_name):
    with st.expander("Released NPC and Weighted NPC · same classifier on all labeled images"):
        st.caption("Netta’s released selectors buy their own batches using AUM. For this comparison, each classifier receives every annotation bought by its selector. Each pair shares the 45,000-image BYOL pool, seed zero, budget, observed label vector and clean 10,000-image test set. Netta’s own filtered Framework 2 classifier is a separate evaluation in Published controls.")
        npc_ids = ["npc", "weighted_npc"]
        available = ["mlp", "one_nn"] if native_path.is_file() else ["one_nn"]
        metric = st.selectbox("Matched NPC evaluation", available, format_func=metrics.get, key="adaptive_npc_readout")
        if metric == "one_nn":
            controls = published[published.method.isin(npc_ids)].rename(columns={"one_nn_all":"one_nn"})
        else:
            controls = pd.read_csv(native_path)
            if not controls.method.isin(npc_ids).all() or not controls.seed.eq(0).all():
                raise ValueError("Unexpected replayed NPC method or seed")
            st.caption(f"{len(controls):,} / 400 all-label neural checkpoints across NPC and Weighted NPC, 20 budgets, and ten conditions.")
        observed = data[data.method.eq(candidate) & data.budget.between(400, 2000)].dropna(subset=[metric])
        keys = ["condition", "budget", "annotation_sha256"]
        differences = []
        for ref in npc_ids:
            reference = controls[controls.method.eq(ref)]
            pair = observed.merge(reference[keys + [metric]], on=keys, suffixes=("", "_ref"), validate="one_to_one")
            if len(pair) != len(observed.merge(reference[["condition", "budget"]], on=["condition","budget"], validate="one_to_one")):
                raise ValueError("Unmatched NPC annotation vectors within comparable budgets")
            pair["Reference"] = names[ref]
            pair["gain"] = (pair[metric] - pair[metric+"_ref"]).round(8)
            differences.append(pair)
        diffs = pd.concat(differences, ignore_index=True)
        if diffs.empty:
            st.info("Waiting for matching candidate and NPC checkpoints.")
            return
        stats = {"Mean gain (pp)":"mean", "Wins":lambda v:v.gt(0).sum(), "Ties":lambda v:v.eq(0).sum(), "Pairs":"count"}
        summary = diffs.groupby("Reference").gain.agg(**stats).reindex([names[r] for r in npc_ids])
        summary[["Wins","Ties","Pairs"]] = summary[["Wins","Ties","Pairs"]].fillna(0).astype(int)
        summary = summary.rename_axis("Reference").reset_index()
        st.caption(f"{names[candidate]} minus each released selector, pooled over paired 400–2,000-label checkpoints.")
        st.dataframe(summary.round(3), hide_index=True, width="stretch")
        details = diffs.groupby(["condition","Reference"]).gain.agg(**stats).reset_index()
        details["condition"] = details.condition.map(condition_name)
        st.dataframe(details.rename(columns={"condition":"Condition"}).round(3), hide_index=True, width="stretch")
        st.download_button("Download paired NPC acquisition comparisons", diffs[keys+["Reference",metric,metric+"_ref","gain"]].to_csv(index=False),
                           f"{candidate}_vs_released_npc_{metric}.csv", "text/csv")


def rival_pilot(data, directory, names, condition_name):
    file = directory / "rival_mix/one_nn.csv"
    if not file.is_file():
        return
    with st.expander("Recurring rival labels · full-pool 1NN pilot"):
        st.markdown(r"""In overlapping neighborhoods, count disagreements between labels. For each observed class $a$, $H_{ab}$ counts distinct disagreeing labeled images paired with $b$ (one count per distinct pair of images), and $T_a=\sum_b H_{ab}$. Over classes with $T_a\ge 2$, estimate $g=\big[\sum_{a,b} H_{ab}(H_{ab}-1)/(T_a-1)\big]/\sum_a T_a$. Use zero when no class qualifies. The target weight is $g$ times the uncovered-support weight plus $(1-g)$ times the vote-discounted support weight, both on the current labeled images. The control fixes $g=1/2$.""")
        st.caption("Advance to neural confirmation if the adaptive mixture gains at least 0.50 pp on average and wins a majority against vote-discounted support at both asymmetric 40% and 50%, and has positive mean gains over each of MaxHerding, U-Herding and 1+u on clean, human and pooled symmetric noise.")
        options = {"rival_mix_support":"Measured rival recurrence", "half_mix_support":"Fixed half mixture"}
        method = st.selectbox("Rival mixture", list(options), format_func=options.get, key="adaptive_rival_choice")
        raw = pd.read_csv(file)
        if not raw.method.isin(options).all() or not raw.seed.eq(0).all():
            raise ValueError("Invalid rival pilot methods or seeds")
        relevant = data[data.method.isin([*REQUIRED,"vote_discount_support","uncovered_support"])]
        first = pd.concat([raw, relevant])
        if first[first.budget.eq(100)].groupby("condition").membership_key.nunique().gt(1).any():
            raise ValueError("Unequal first labeled images in the rival pilot")
        pair = ["condition", "budget", "seed", "annotation_sha256"]
        if len(raw.merge(relevant[relevant.method.eq("maxherding")][pair], on=pair, validate="many_to_one")) != len(raw):
            raise ValueError("Unmatched rival pilot annotations, budgets or seed")
        scores = first[first.budget.between(400, 2000)].pivot(index=["condition","budget"],columns="method",values="one_nn")
        refs = ["vote_discount_support", "uncovered_support", *REQUIRED]
        differences = scores[refs].rsub(scores[method], axis=0).dropna().round(8)
        summary = []
        for condition, subset in differences.groupby(level="condition"):
            row = {"Condition":condition_name(condition), "Pairs":len(subset)}
            for ref in refs:
                row[names[ref]] = f"{subset[ref].mean():+.2f} pp · {subset[ref].gt(0).sum()}W"
            summary.append(row)
        st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
        if method == "rival_mix_support" and len(differences) == 170:
            asym = [differences.loc[c,"vote_discount_support"] for c in ["asym40","asym50"]]
            required = [differences.loc[c, list(REQUIRED)] for c in ["clean","cifar100n"]]
            required.append(differences[differences.index.get_level_values("condition").str.startswith("sym")][list(REQUIRED)])
            passes = all(d.mean() >= 0.5-1e-10 and d.gt(0).sum()>=9 for d in asym) and all(r.mean().gt(0).all() for r in required)
            st.markdown("**1NN promotion criterion met.**" if passes else "**Below the 1NN promotion criterion.**")
        st.download_button("Download rival mixture 1NN checkpoints", file.read_bytes(), "rival_mix_one_nn.csv", "text/csv")


def direct_herding_context(data, candidate, controls, names, metrics, condition_name):
    with st.expander("Contextual comparison with herding selectors"):
        st.caption("These selectors use different selection rules and first batches. Each pair matches on budget, annotation vector, seed, classifier and the 10,000 clean test images.")
        a, b = st.columns(2)
        metric = a.selectbox("Herding context evaluation", list(metrics), format_func=metrics.get, key="direct_herding_metric")
        reference = b.selectbox("Herding context reference", [*REQUIRED,"js"], format_func=names.get, key="direct_herding_ref")
        keys = ["condition", "budget", "seed", "annotation_sha256"]
        c = data[data.method.eq(candidate) & data.budget.between(400, 2000)].dropna(subset=[metric])
        r = controls[controls.method.eq(reference)]
        paired = c.merge(r[keys+[metric]], on=keys, suffixes=("", "_reference"), validate="one_to_one")
        if len(paired) != len(c):
            raise ValueError("Mismatched herding reference annotations, seed or budgets")
        if paired.empty:
            st.info("Waiting for matching candidate and reference checkpoints.")
            return
        paired["gain"] = (paired[metric]-paired[metric+"_reference"]).round(8)
        by_condition = paired.groupby("condition").gain.agg(**{"Mean gain (pp)":"mean","Wins":lambda v:v.gt(0).sum(),
                                                              "Ties":lambda v:v.eq(0).sum(),"Pairs":"count"}).reset_index()
        by_condition["condition"] = by_condition.condition.map(condition_name)
        st.dataframe(by_condition.rename(columns={"condition":"Condition"}).round(3), hide_index=True, width="stretch")



def interval_table(rows, identifying):
    if rows.budgets.nunique()!=1:
        raise ValueError("Paired intervals in one table must use the same budget window")
    st.caption(f"For each of the 10,000 clean test images, average the difference in correctness across the {int(rows.budgets.iloc[0])} budgets. The 95% interval uses a class-stratified normal approximation. It describes test-image variation for these training histories and annotation draws.")
    labels = {"mean_pp": "Mean gain (pp)", "lower_95_pp": "95% lower (pp)", "upper_95_pp": "95% upper (pp)"}
    columns = [*identifying, *labels]
    st.dataframe(rows[columns].rename(columns=labels).round(3), hide_index=True, width="stretch")


def independent_confirmations(directory, original, names, metrics, condition_name, conditions, focus):
    with st.expander("Independent draws and head seeds · support and cluster population share"):
        c, m = st.columns(2)
        folders = {"uncovered_support":"support_confirmation", "outer_bootstrap_support":"uncertain_draw_confirmation",
                   "inner_bootstrap_support":"uncertain_draw_confirmation/inner", "partition_population":"partition/confirmation"}
        choices = list(folders)
        candidate = c.selectbox("Independently checked weight", choices, index=choices.index(focus) if focus in choices else 0, format_func=names.get, key="independent_weight")
        metric = m.selectbox("Independent-fold readout", list(metrics), format_func=metrics.get, key="independent_metric")
        placement = candidate in ("inner_bootstrap_support","outer_bootstrap_support")
        selection = ("This uncertainty arm recomputes labeled images for each fresh synthetic draw using only that draw’s annotations."
                     if placement else "This label-independent arm uses its frozen geometric labeled images for each draw.")
        st.caption(f"The same 45,000-image pool and clean test images are used in every fold. {selection} Each comparison matches its annotations and classifier seed. CIFAR-100N always uses the fixed official annotations.")
        study = directory / folders[candidate]
        primary = directory.parent / "backup_consensus/asym40_validation/accuracy.csv"
        five = directory / "density/confirmation/accuracy.csv"
        probcover = directory / "fresh_probcover/accuracy.csv"
        direct = ["uncovered_support"] if placement else []
        if candidate=="inner_bootstrap_support":
            direct.append("outer_bootstrap_support")
        released_id = "released_uherding_byol"
        release = directory / "published_uherding/confirmation"
        fresh_u = (release / "accuracy.csv").is_file() or (metric=="one_nn" and (release / "one_nn.csv").is_file())
        if fresh_u:
            direct.append(released_id)
        compared = [candidate, *REQUIRED, "probcover", *direct]
        available = [study, *(directory / folders[method] for method in direct if method in folders)]
        if fresh_u:
            available.append(release)
        inputs = [primary, five, *(s / "accuracy.csv" for s in available), study / "extras.csv", probcover]
        if metric=="one_nn":
            inputs.extend([five.with_name("one_nn.csv"), *(s / "one_nn.csv" for s in available), probcover.with_name("one_nn.csv")])
        base = original[original.condition.eq("cifar100n") & original.method.isin(compared)]
        combined = [base.assign(noise_draw="fixed-human")]
        published_human = directory.parent / "all_label/probcover_native.csv"
        if published_human.is_file():
            ref = pd.read_csv(published_human).query("condition == 'cifar100n' and method == 'probcover'")
            combined.append(ref.assign(noise_draw="fixed-human"))
        if fresh_u:
            original_u = pd.read_csv(release.parent/"accuracy.csv").query("condition == 'cifar100n'")
            combined.append(original_u.assign(noise_draw="fixed-human"))
        for file in inputs:
            if file.is_file():
                rows = pd.read_csv(file, keep_default_na=False)
                if metric in rows:
                    combined.append(rows)
        rows = pd.concat(combined, ignore_index=True, sort=False)
        rows = rows[rows.method.isin(compared) & rows.budget.between(400,2000)].dropna(subset=[metric])
        keys = ["condition", "seed", "annotation_sha256", "budget", "method"]
        unique = rows.groupby(keys, sort=False)[metric].agg(["max","min"])
        if (unique["max"]-unique["min"]).gt(.021).any() or rows.groupby(keys).membership_key.nunique().gt(1).any():
            raise ValueError("Independent fold sources give different scores or labeled images for the same checkpoint")
        rows = rows.drop_duplicates(keys)
        primary_cases = [("asym40",0,str(draw)) for draw in [20261231,20270101]] + [("cifar100n",0,"fixed-human")]
        secondary_conditions = conditions if candidate!="partition_population" else ["asym20","asym30","asym50","cifar100n"]
        secondary_cases = [(condition,seed,None) for seed in (101,202) for condition in secondary_conditions]
        st.caption("The plain ProbCover column uses the published selector’s own labeled images with the same head seed, observed labels and budget. Its pair count is shown separately. The promotion criterion uses the three herding references.")
        if fresh_u:
            st.caption("The published U-Herding follow-up covers the two asymmetric 40% draws and the five-budget clean, human and asymmetric 40% folds. Both joint counts keep MaxHerding and 1+u and change only which U-Herding comparator is used. Other settings have a dash in the released-U column.")
        proofs = []
        for cases, planned, heading in [(primary_cases,17,"Seventeen-budget confirmation"),(secondary_cases,5,"Five-budget follow-up")]:
            st.markdown(f"**{heading}**")
            st.caption("Two asymmetric 40% draws with head seed zero. Each draw must achieve +0.50 pp and 14/17 wins versus all three references. The fixed human result is shown once as original evidence." if planned==17 else
                       "Each fold measures five budgets under a common head seed, 101 or 202, for all arms. The four-of-five screen also requires +0.50 mean points versus each reference. These checkpoints are separate from the seventeen-budget confirmation.")
            output = []
            for condition, seed, draw in cases:
                subset = rows[rows.condition.eq(condition) & rows.seed.eq(seed)]
                if draw not in (None, "fixed-human"):
                    subset = subset[subset.noise_draw.astype(str).str.replace(r"\.0$", "", regex=True).eq(draw)]
                if planned==5:
                    subset = subset[subset.budget.isin(SCREEN)]
                hashes = subset.annotation_sha256.unique()
                if len(hashes)>1:
                    raise ValueError("Fold with different annotation vectors across methods")
                measured = subset.pivot(index="budget", columns="method", values=metric)
                scores = measured.reindex(columns=[candidate,*REQUIRED]).dropna()
                diffs = scores[list(REQUIRED)].rsub(scores[candidate], axis=0).round(8)
                wins, means = diffs.gt(0).sum(), diffs.mean()
                actual = len(diffs)
                draw_name = draw or ("Fixed human" if condition=="cifar100n" else "Clean" if condition=="clean" else
                                     str(subset.noise_draw.iloc[0]) if len(subset) else "Pending")
                row = {"Condition":condition_name(condition), "Head seed":seed, "Annotation draw":draw_name, "Pairs":f"{actual} / {planned}"}
                for ref in REQUIRED:
                    row[names[ref]] = f"{means[ref]:+.2f} pp · {wins[ref]}W" if actual else "Pending"
                external = measured.reindex(columns=["probcover", *direct])
                for ref in external:
                    delta = measured.reindex(columns=[candidate])[candidate].sub(external[ref]).dropna().round(8)
                    label = {"probcover":"Published plain ProbCover", released_id:"Released U-Herding"}.get(ref,names.get(ref,ref))
                    if ref==released_id and condition not in ("clean","cifar100n","asym40"):
                        row[label] = "—"
                        continue
                    row[label] = f"{delta.mean():+.2f} pp · {delta.gt(0).sum()}W / {len(delta)}" if len(delta) else "Pending"
                row["Joint wins · lab U"] = int(diffs.gt(0).all(axis=1).sum())
                if fresh_u:
                    controls = ["maxherding","bootstrap",released_id]
                    compared_u = measured.reindex(columns=[candidate,*controls]).dropna()
                    joint = compared_u[controls].lt(compared_u[candidate] - 1e-8, axis=0).all(axis=1)
                    row["Joint wins · released U"] = f"{joint.sum()} / {len(joint)}" if len(joint) else "—"
                passed = wins.ge(14 if planned==17 else 4).all() and means.ge(.5-1e-10).all()
                row["Result"] = ("Reused human control" if draw=="fixed-human" else "Meets criterion" if passed else "Below criterion") if actual==planned else "Pending"
                output.append(row)
                if actual:
                    proofs.append(scores.join(external, how="left").reset_index().assign(condition=condition, seed=seed, annotation_sha256=hashes[0], assessment=heading))
            st.dataframe(pd.DataFrame(output), hide_index=True, width="stretch")
        decisions = study / "decisions.csv"
        if candidate=="inner_bootstrap_support" and decisions.is_file():
            claims = pd.read_csv(decisions).query("metric == @metric").copy()
            if not claims.empty:
                st.markdown("**Does moving uncertainty to each neighbor replicate?**")
                st.caption("The herding decision checks Max, lab U and 1+u on both folds. To credit the placement itself, inner must have a positive mean and win a strict majority of matched budgets against both raw H and the center placement on each fold. A substantive effect also requires a two-fold mean of at least 0.50 pp over both.")
                domains = {"asym40_full":"Asymmetric 40% · both 17-budget draws", "broad":"Clean and eight synthetic settings",
                           "symmetric":"All four symmetric rates", "asymmetric":"All four asymmetric rates"}
                claims["domain"] = claims.domain.map(lambda value:domains.get(value,value))
                columns = {"domain":"Domain", "budgets":"Budgets", "passing_conditions":"Passing conditions", "herding_replication":"Herding criterion",
                           "placement_direction":"Placement direction replicated", "substantive_placement":"Placement ≥0.50 pp",
                           "mean_vs_H":"Mean vs raw H (pp)", "mean_vs_outer":"Mean vs center placement (pp)"}
                st.dataframe(claims[list(columns)].rename(columns=columns).round(3),hide_index=True,width="stretch")
        intervals_file = study / "paired_intervals.csv" if candidate=="inner_bootstrap_support" else directory / "uncertain_draw_confirmation/paired_intervals.csv"
        if intervals_file.is_file() and candidate in ("inner_bootstrap_support","outer_bootstrap_support","uncovered_support"):
            intervals = pd.read_csv(intervals_file,dtype={"noise_draw":str})
            panel = intervals[intervals.method.eq(candidate) & intervals.metric.eq(metric)].copy()
            if not panel.empty:
                st.markdown("**Asymmetric 40% · paired 95% test-image intervals**")
                panel["Annotation draw"] = panel.noise_draw.replace({"two_fixed_draws":"Mean over these two fixed draws"})
                panel["Reference"] = panel.reference.map(lambda m:names.get(m,m))
                interval_table(panel, ["Annotation draw","Reference"])
                st.caption("The pooled interval averages the same two fixed draws per test image. Check the outcome of each draw in the 17-budget table above before interpreting the pooled mean.")
                st.download_button("Download paired fresh-draw intervals",intervals_file.read_bytes(),"fresh_asymmetric_40_intervals.csv","text/csv")
        fixed = directory / "fresh_probcover/fixed_label_intervals.csv"
        if fixed.is_file() and metric=="mlp" and candidate in ("outer_bootstrap_support","uncovered_support"):
            head_intervals = pd.read_csv(fixed,dtype={"head":str})
            panel = head_intervals[head_intervals.method.eq(candidate)].copy()
            st.markdown("**Fixed human and clean labels · matched classifier-seed intervals**")
            st.caption("Use the same five budgets at head seeds 0, 101 and 202. Each selector keeps its own labeling order fixed across seeds for each condition. The three-head mean pairs the same test images across heads. Human minus clean measures the change in the candidate’s lead between label vectors.")
            if not st.checkbox("Show individual classifier seeds",key="fixed_probcover_head_intervals"):
                panel = panel[panel["head"].eq("three_heads")].copy()
            panel["Head"] = panel["head"].replace({"three_heads":"Mean of three heads"})
            panel["Evidence"] = panel.condition.map({"clean":"Clean","cifar100n":"CIFAR-100N · human","human_minus_clean":"Human minus clean"})
            panel["Reference"] = panel.reference.map({"probcover":"Published plain ProbCover","uncovered_support":"Raw H"})
            interval_table(panel,["Evidence","Reference","Head"])
            st.download_button("Download fixed-label neural intervals",fixed.read_bytes(),"fixed_label_neural_intervals.csv","text/csv")
        if proofs:
            st.download_button("Download matched independent-fold checkpoints", pd.concat(proofs).to_csv(index=False), f"{candidate}_{metric}_independent.csv", "text/csv")


def expected_noise_curves(directory, names, condition_name):
    curves, checkpoints = (directory / "noise_expectation" / name for name in ("curves.csv", "budgets.csv"))
    if not curves.is_file() or not checkpoints.is_file():
        return
    with st.expander("Noise sensitivity · fixed geometric labeled images"):
        interaction = directory / "noise_expectation/native_interaction.csv"
        if interaction.is_file():
            st.markdown("**How much extra gain appears when labels become noisy?**")
            st.caption("These three selectors buy the same images on clean and noisy labels. Measure the candidate’s lead over its reference on clean labels, then measure the same lead with the noisy annotations. Subtract the clean lead to isolate the additional effect of changing annotations. This retrospective comparison uses the original 45,000-image pool and all 17 budgets.")
            values = pd.read_csv(interaction, dtype={"panel":str})
            left, middle, right = st.columns(3)
            displays = {"mlp":"Original neural classifier", "one_nn":"Cosine 1NN"}
            readout = left.selectbox("Noise interaction readout", list(displays), format_func=displays.get, key="noise_interaction_readout")
            comparisons = {"H minus MaxHerding":("uncovered_support","maxherding"), "Plain ProbCover minus MaxHerding":("probcover","maxherding"),
                           "H minus plain ProbCover":("uncovered_support","probcover")}
            contrast = middle.selectbox("Noise interaction comparison", list(comparisons), key="noise_interaction_contrast")
            source = right.selectbox("Annotation evidence", ["Two fresh asymmetric 40% draws", "Original screen"], key="noise_interaction_source")
            method, baseline = comparisons[contrast]
            selected = values[values.method.eq(method) & values.reference.eq(baseline) & values.metric.eq(readout)].copy()
            fresh = source == "Two fresh asymmetric 40% draws"
            selected = selected[selected.panel.ne("original") if fresh else selected.panel.eq("original")].copy()
            if not fresh:
                ordering = [f"{kind}{rate}" for kind in ("sym","asym") for rate in (20,30,40,50)] + ["cifar100n"]
                selected["order"] = pd.Categorical(selected.condition, categories=ordering, ordered=True)
                selected = selected.sort_values("order")
            selected["Evaluation"] = (selected.panel.replace({"two_fixed_draws":"Mean of these two draws"}) if fresh else selected.condition.map(condition_name))
            labels = {"clean_gap_pp":"Clean lead (pp)", "noisy_gap_pp":"Noisy lead (pp)", "extra_gain_pp":"Extra gain (pp)",
                      "lower_95_pp":"95% lower (pp)", "upper_95_pp":"95% upper (pp)"}
            st.dataframe(selected[["Evaluation",*labels]].rename(columns=labels).round(3), hide_index=True, width="stretch")
            st.caption("The 95% interval measures variation across the 10,000 clean test images. It stratifies by true class, after averaging each image’s paired change over budgets. The two-draw mean first averages both observed draws on each image. Neither this interval nor the clean baseline averages over newly sampled training pools.")
            st.download_button("Download paired clean-to-noisy comparisons",interaction.read_bytes(),"fixed_geometry_noise_interactions.csv","text/csv")
        st.markdown("**Expected 1NN gain over annotation draws**")
        st.caption("For fixed labeling histories, each test image always uses the same nearest labeled image. Sum the probability that each such annotation matches its test label to get expected accuracy. The SD measures variation across training annotation draws on the fixed image bank. Human and clean columns use their actual labels. These calculations apply to label-independent selections and the 1NN classifier.")
        rows = pd.read_csv(curves)
        a, b = st.columns(2)
        candidate = a.selectbox("Fixed selection", rows.method.unique(), format_func=lambda m:names.get(m,m), key="exact_noise_method")
        reference = b.selectbox("Fixed reference", rows.loc[rows.method.eq(candidate),"reference"].unique(), format_func=lambda m:names.get(m,m), key="exact_noise_ref")
        detail = rows[rows.method.eq(candidate) & rows.reference.eq(reference)].copy()
        detail["Condition"]=detail.condition.map(condition_name)
        table = detail[["Condition","original_pp","expected_pp","draw_sd_pp"]].rename(columns={"original_pp":"Observed gain (pp)","expected_pp":"Expected gain (pp)","draw_sd_pp":"Annotation-draw SD (pp)"})
        st.dataframe(table.round(3), hide_index=True, width="stretch")
        st.caption("The curve averages 17 deltas before calculating the SD to account for shared annotations across budgets.")
        st.download_button("Download exact draw results by budget", checkpoints.read_bytes(), "fixed_acquisition_1nn_by_budget.csv", "text/csv")
        simulations = directory / "noise_expectation/draw_probabilities.csv"
        if simulations.is_file():
            st.markdown("**Chance of meeting the 17-budget threshold**")
            st.caption("Conditional on these fixed labeled images and test images, 4,096 matched annotation draws per synthetic setting estimate how often the candidate gains ≥0.50 pp on average and wins ≥14/17 budgets versus the chosen reference. Each draw is shared across budgets and methods. Clean and human label vectors are scored once.")
            sim = pd.read_csv(simulations)
            c, r = st.columns(2)
            choices = list(sim.method.unique())
            cand = c.selectbox("Selection for draw simulation", choices, index=choices.index("uncovered_support"), format_func=lambda m:names.get(m,m), key="sim_noise_cand")
            refs = list(sim.loc[sim.method.eq(cand),"reference"].unique())
            ref = r.selectbox("Draw-simulation reference", refs, index=refs.index("maxherding") if "maxherding" in refs else 0, format_func=lambda m:names.get(m,m), key="sim_noise_ref")
            selected = sim[sim.method.eq(cand) & sim.reference.eq(ref)]
            out = []
            for row in selected.itertuples():
                fixed = row.condition in ("clean","cifar100n")
                result = ("Met on fixed labels" if row.prob_pass else "Missed on fixed labels") if fixed else f"{100*row.prob_pass:.1f}%"
                out.append({"Condition":condition_name(row.condition), "Draws":row.draws, "Original gain (pp)":row.original_pp,
                            "Exact mean gain (pp)":row.exact_mean_pp, "Mean wins (of 17)":row.average_wins,
                            "Probability of meeting threshold":result})
            st.dataframe(pd.DataFrame(out).round(3), hide_index=True, width="stretch")
            st.download_button("Download conditional noise-draw probabilities", simulations.read_bytes(), "fixed_1nn_pass_probabilities.csv", "text/csv")



def transfer_and_forks(directory, names, metrics, condition_name, conditions):
    p = directory / "barlow_transfer"
    if (p/"accuracy.csv").is_file() or (p/"one_nn.csv").is_file():
        with st.expander("Barlow Twins transfer · same images, different frozen features"):
            st.caption("The H(1+u) rule, radius 0.65, bandwidth, noise vectors and split were frozen before transfer. Labeling orders, neighborhood graph, lab U classifier and evaluation heads were rebuilt on Barlow Twins. Every difference in this panel uses two Barlow Twins arms.")
            metric = st.selectbox("Barlow Twins readout", list(metrics), format_func=metrics.get, key="barlow_metric")
            file = p / ("accuracy.csv" if metric=="mlp" else "one_nn.csv")
            if not file.is_file():
                st.info("Waiting for the selected Barlow Twins readout.")
            else:
                rows = pd.read_csv(file)
                comparison = [*REQUIRED,"uncovered_support","probcover"]
                candidate = "outer_bootstrap_support"
                scores = rows.pivot(index=["condition","annotation_sha256","budget"],columns="method",values=metric).reindex(columns=[candidate,*comparison])
                planned = 5 if metric=="mlp" else 17
                window = SCREEN if metric=="mlp" else list(range(400,2001,100))
                summary = []
                for c in conditions:
                    mask = (scores.index.get_level_values("condition")==c) & scores.index.get_level_values("budget").isin(window)
                    part = scores[mask]
                    diffs = part[comparison].rsub(part[candidate],axis=0).round(8)
                    joint = diffs[list(REQUIRED)].dropna()
                    row = {"Condition":condition_name(c),"Joint pairs":f"{len(joint)} / {planned}"}
                    for ref in comparison:
                        gain = diffs[ref].dropna()
                        row[names[ref]] = f"{gain.mean():+.2f} pp · {gain.gt(0).sum()}W / {len(gain)}" if len(gain) else "Pending"
                    passes = joint.mean().ge(.5-1e-10).all() and joint.gt(0).sum().ge(4 if metric=="mlp" else 14).all()
                    row["Joint wins"] = int(joint.gt(0).all(axis=1).sum()) if len(joint) else None
                    row["Result"] = ("Meets criterion" if passes else "Below criterion") if len(joint)==planned else "Pending"
                    summary.append(row)
                table = pd.DataFrame(summary)
                st.dataframe(table, hide_index=True, width="stretch")
                if metric=="mlp":
                    st.caption("Neural transfer initially tests five budgets (400, 800, 1,200, 1,600 and 2,000): mean ≥0.50 pp and ≥4/5 wins over each required herding reference. Broad promotion requires clean plus six of eight synthetic conditions, or all four rates in one noise family. CIFAR-100N is reported separately.")
                c = st.selectbox("Barlow Twins checkpoint table", conditions, format_func=condition_name, key="barlow_condition")
                observed = scores[scores.index.get_level_values("condition")==c]
                st.dataframe(observed.droplevel(["condition","annotation_sha256"]).rename(columns=names).round(3), width="stretch")
                st.download_button("Download Barlow Twins checkpoints", file.read_bytes(), "barlow_twins_"+metric+".csv", "text/csv")

    file = directory / "agreement_mix/pairs.csv"
    if file.is_file():
        with st.expander("U-Herding intervention · change only the last 100 labeled images"):
            st.caption("Each comparison starts with the same earlier U-Herding labeled images and classifier state. Every fork changes only its final 100-image selection. Separate budget rows represent interventions on different prefixes of the original acquisition trajectory.")
            st.markdown(r"""Let $a$ be the fraction of nearest labeled pairs with matching observed labels and $a_0$ the chance match rate of two distinct random labeled images. Set $r=\max(0,(a-a_0)/(1-a_0))$, or zero when $a_0=1$. Mix normalized uncovered support $H$ and U-Herding uncertainty $v$ using $\omega=(1-r)H/\bar H+r v/\bar v$. Fixed $r=0$ and $r=1/2$ isolate the effect of estimating $r$. DCoM is related prior work on mixing coverage and prediction margin. The sole benchmark in this numerical intervention is the original U-Herding continuation. [Mishal & Weinshall, DCoM](https://arxiv.org/abs/2407.01804)""")
            frame = pd.read_csv(file)
            arms = {"agreement_mix":"Agreement-weighted mix","equal_mix":"Fixed half mixture","hard_endpoint":"Hard support only"}
            method = st.selectbox("Last-batch intervention", list(arms), format_func=arms.get, key="agreement_fork_method")
            metric = st.selectbox("Last-batch readout", list(metrics), format_func=metrics.get, key="agreement_fork_metric")
            observed = frame[frame.method.eq(method)].copy()
            observed["Gain vs U (pp)"] = (observed[metric]-observed["u_"+metric]).round(8)
            if len(observed):
                gains = observed["Gain vs U (pp)"]
                st.markdown(f"**{gains.mean():+.2f} pp vs the original U-Herding continuation**, {gains.gt(0).sum()} wins, {gains.eq(0).sum()} ties across {len(gains)} interventions.")
                observed["condition"] = observed.condition.map(condition_name)
                st.dataframe(observed[["condition","budget","overlap","u_"+metric,metric,"Gain vs U (pp)"]].rename(columns={"condition":"Condition","budget":"Final budget","overlap":"Shared final-batch picks","u_"+metric:"U continuation",metric:arms[method]}), hide_index=True, width="stretch")
            else:
                st.info("Waiting for the selected intervention.")
            st.download_button("Download all paired U-Herding interventions", file.read_bytes(), "agreement_mix_last_batch.csv","text/csv")
            previous = directory / "previous_batch/pairs.csv"
            if previous.is_file():
                st.markdown("**Using the last labeled batch to choose H or U**")
                st.caption("Predict the previous 100 images using the classifier and nearest neighbors that were available before those labels arrived. If the classifier predicted more observed labels correctly, use U for the next batch. Otherwise use H. This experiment reuses two measured final-batch choices from each common U-Herding prefix.")
                rows = pd.read_csv(previous)
                comparisons = {"u":"Always U","h":"Always H","fixed":"Fixed early H, late U"}
                stats = []
                for suffix, label in comparisons.items():
                    gain = rows[f"{metric}_minus_{suffix}"].round(8)
                    stats.append({"Reference":label,"Mean gain (pp)":gain.mean(),"Wins":gain.gt(0).sum(),"Ties":gain.eq(0).sum(),"Pairs":len(gain)})
                st.dataframe(pd.DataFrame(stats).round(3),hide_index=True,width="stretch")
                selected_h = rows.chosen.eq("hard_endpoint").sum()
                st.caption(f"The rule chose H in {selected_h}/{len(rows)} branches. The native neural experiment fell below its advancement criterion.")
                st.download_button("Download previous-batch decisions and paired outcomes",previous.read_bytes(),"previous_batch_interventions.csv","text/csv")
            overlap = directory / "class_overlap/summary.csv"
            if overlap.is_file():
                st.markdown("**Do uncovered neighbors vote for the same class?**")
                st.markdown(r"For each open neighbor $t$ of target $j$, compare their calibrated class probabilities from the labeled-only classifier. Give the neighbor a fractional vote $s_{jt}=\sum_c\min(p_j(c),p_t(c))$, then use $\omega_j=\sum_{t\in B(j)\ {\rm open}}s_{jt}$ in the unchanged Gaussian gain. Two identical predictions yield one vote. The sorted control applies the same rule after sorting each probability vector, so it retains confidence and discards class identity.")
                st.caption("For a target predicting (0.9, 0.1), neighbors predicting (0.8, 0.2) and (0.2, 0.8) contribute 0.9 and 0.3. H gives 2 votes, class overlap gives 1.2 and sorted confidence gives 1.8. Both new arms use the same 30 U-Herding prefixes at 400, 1,200 and 2,000 labels.")
                grouped = pd.read_csv(overlap).query("metric == @metric").copy()
                grouped["group"] = grouped.group.map(lambda x:{"all":"All ten settings","symmetric":"All symmetric","asymmetric":"All asymmetric"}.get(x,condition_name(x)))
                labels = {"group":"Setting","pairs":"Paired forks","candidate_accuracy":"Accuracy (%)","u_gain_pp":"vs lab U (pp)","u_wins":"Wins vs U","hard_gain_pp":"vs H (pp)","hard_wins":"Wins vs H","confidence_gain_pp":"vs sorted confidence (pp)","confidence_wins":"Wins vs sorted"}
                st.dataframe(grouped[list(labels)].rename(columns=labels).round(3),hide_index=True,width="stretch")
                st.caption("The native classifier missed the overall and both noise-family criteria. Each fork tests only its final 100 labeled images.")
                pairs = overlap.with_name("pairs.csv")
                if pairs.is_file():
                    st.download_button("Download all paired class-overlap forks",pairs.read_bytes(),"paired_class_overlap.csv","text/csv")


def cold_start_factorial(directory, original, names, metrics, conditions, condition_name, probcover_file):
    paths = {metric:directory / "first_batch" / filename for metric,filename in (("mlp","accuracy.csv"),("one_nn","one_nn.csv"))}
    if not any(file.is_file() for file in paths.values()):
        return
    with st.expander("Start empty · four-way first-batch ablation"):
        st.caption("The original target-weight study shares MaxHerding’s first 100 labeled images. This experiment starts all four arms with zero labels and deliberately varies the first 100. With no labeled images, every target is uncovered and H equals its radius-ball size. Each arm uses the same Gaussian greedy rule and freezes the weights during each 100-image batch.")
        readout, noise = st.columns(2)
        metric = readout.selectbox("Cold-start readout", list(metrics), format_func=metrics.get, key="cold_start_metric")
        condition = noise.selectbox("Cold-start condition", conditions, format_func=condition_name, key="cold_start_condition")
        file = paths[metric]
        if not file.is_file():
            st.info("Waiting for this cold-start readout.")
            return
        new = pd.read_csv(file)
        arms = {"maxherding":("Unit","Unit"), "uncovered_support":("Unit","Uncovered count H"),
                "initial_density_then_unit":("Radius-ball size","Unit"), "uncovered_support_from_empty":("Radius-ball size","Uncovered count H")}
        stock = original[original.method.isin([*REQUIRED,"uncovered_support"])]
        sources = [stock,new]
        if probcover_file.is_file():
            sources.append(pd.read_csv(probcover_file).query("method == 'probcover'"))
        rows = pd.concat(sources, ignore_index=True)
        check = rows[rows.condition.eq(condition)]
        if check.annotation_sha256.nunique()!=1 or not check.seed.eq(0).all():
            raise ValueError("Cold-start arms differ in annotation vector or trainer seed")
        scores = check.pivot(index="budget", columns="method", values=metric)
        b = st.selectbox("Cold-start checkpoint", list(range(100,2001,100)), index=3, key="cold_start_budget")
        score = scores.reindex(columns=arms, index=[b]).iloc[0]
        same_later = {"initial_density_then_unit":"maxherding","uncovered_support_from_empty":"uncovered_support"}
        comparison = []
        for method,(first,later) in arms.items():
            row = {"First 100":first, "After 100":later, "Method":names.get(method,method.replace("_"," ")),
                   "Accuracy (%)":score[method], "Δ vs unit first, same later (pp)":score[method]-score[same_later[method]] if method in same_later else None}
            comparison.append(row)
        st.dataframe(pd.DataFrame(comparison).round(3), hide_index=True, width="stretch")
        st.caption("Direct paired contrasts below use the five study budgets for neural MLP and all seventeen 400–2,000 budgets for 1NN. A row with an altered first batch is compared to its matching subsequent policy, the three usual herding controls and original plain ProbCover.")
        window = SCREEN if metric=="mlp" else range(400,2001,100)
        rows_out=[]
        for method,matched in same_later.items():
            record = {"Changed first batch, then use":arms[method][1]}
            refs = list(dict.fromkeys([matched,*REQUIRED,"probcover"]))
            for ref in refs:
                sub = scores.reindex(index=window, columns=[method,ref]).dropna()
                diff = (sub[method]-sub[ref]).round(8)
                cell = f"{diff.mean():+.2f} pp · {diff.gt(0).sum()}W / {len(diff)}" if len(diff) else "Pending"
                if ref==matched:
                    record["Matched usual first 100"] = cell
                if ref in (*REQUIRED,"probcover"):
                    record[names[ref]]=cell
            rows_out.append(record)
        st.dataframe(pd.DataFrame(rows_out), hide_index=True, width="stretch")
        st.download_button("Download all cold-start arms and controls", rows.to_csv(index=False), f"cold_start_{metric}.csv","text/csv")

def metric_neighborhoods(directory, original, names, metrics, conditions, condition_name, probcover_file):
    paths = {m:directory / "metric_neighbors" / f for m,f in (("mlp","accuracy.csv"),("one_nn","one_nn.csv"))}
    if not any(file.is_file() for file in paths.values()):
        return
    with st.expander("Change neighbor identities · raw-feature classifiers"):
        st.markdown(r"""Keep each image's neighborhood size $k_i$ equal to its original radius-ball size. Rebuild the neighbors using unit-normalized transformed features $(z_i-\bar z)C^{-1/4}$. The global control uses the covariance of all eligible unit features. The local version uses the covariance of each feature minus the mean of its 13 nearest other features. Both selectors keep their original first 100, and both evaluators use the original raw BYOL feature inputs.""")
        a,b = st.columns(2)
        metric = a.selectbox("Neighbor ablation readout",list(metrics),format_func=metrics.get,key="neighbors_metric")
        methods = {"local_metric_support":"Local covariance · H", "global_metric_support":"Global covariance · H",
                   "local_metric_probcover":"Local covariance · ProbCover","global_metric_probcover":"Global covariance · ProbCover"}
        candidate = b.selectbox("Modified neighborhood selector",list(methods),format_func=methods.get,key="neighbors_method")
        file = paths[metric]
        if not file.is_file():
            st.info("Waiting for the selected readout.")
            return
        measured = pd.read_csv(file)
        same_selector = "uncovered_support" if candidate.endswith("support") else "probcover"
        raw = original[original.method.isin([*REQUIRED,"uncovered_support"])]
        pc = pd.read_csv(probcover_file).query("method=='probcover'")
        scores = pd.concat([raw,pc,measured]).pivot(index=["condition","budget","seed","annotation_sha256"],columns="method",values=metric)
        local = candidate.startswith("local")
        global_control = candidate.replace("local","global",1)
        required = [same_selector,*REQUIRED] if same_selector=="uncovered_support" else [same_selector]
        comparison = [*required, *([global_control] if local else [])]
        refs = [*comparison, *(["probcover"] if same_selector=="uncovered_support" else [])]
        labels = {**names,**methods}
        n = 5 if metric=="mlp" else 17
        window = SCREEN if n==5 else range(400,2001,100)
        output=[]
        for c in conditions:
            mask = (scores.index.get_level_values("condition")==c)&scores.index.get_level_values("budget").isin(window)
            sub = scores[mask].reindex(columns=[candidate,*refs])
            difference = sub[refs].rsub(sub[candidate],axis=0).round(8)
            record={"Condition":condition_name(c)}
            for ref in refs:
                d=difference[ref].dropna()
                record[labels[ref]]=f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
            joint=difference[comparison].dropna()
            record["Matched budgets"]=f"{len(joint)} / {n}"
            if local and metric=="mlp":
                passed = joint[required].mean().ge(.5-1e-10).all() and joint[required].gt(0).sum().ge(4).all() and joint[global_control].mean()>0
                record["Five-budget screen"]=("Met" if passed else "Below criterion") if len(joint)==5 else "Pending"
            output.append(record)
        st.dataframe(pd.DataFrame(output),hide_index=True,width="stretch")
        st.caption("H weights change only the neighborhood used to count uncovered targets. ProbCover changes only which targets each candidate covers. The neural screen requires ≥0.50 pp and ≥4/5 wins against the direct rule (and the three herding controls for H), together with a positive mean change over global covariance.")
        st.download_button("Download changed-neighborhood checkpoints",file.read_bytes(),"neighborhood_"+metric+".csv","text/csv")


def native_pool_confirmation(directory, names, conditions, condition_name, focus):
    file = directory / "native_pool_confirmation/accuracy.csv"
    if not file.is_file():
        return
    with st.expander("Independent 40,000-image pools · original neural classifier"):
        st.caption("Evaluate the original 300-epoch classifier at 400, 800, 1,200, 1,600 and 2,000 labeled images on each pool. Both use head seed zero. The pools share 35,576 training images (88.94%), the validation split and clean test set. Each pool has its own acquired histories and synthetic draw, with the same official human annotations.")
        inner = file.parent / "inner/accuracy.csv"
        choices = ["outer_bootstrap_support","uncovered_support","inner_bootstrap_support"]
        candidate = st.selectbox("40k neural acquisition weight",choices,index=choices.index(focus) if focus in choices else 0,
                                 format_func=names.get,key="native_pool_weight")
        rows = pd.read_csv(file)
        inner_rows = pd.read_csv(inner) if inner.is_file() else pd.DataFrame()
        st.caption(f"The original study has {len(rows)} / 500 neural checkpoints. The neighbor-wise uncertainty follow-up has {len(inner_rows)} / 100 additional checkpoints. The follow-up was specified after seeing the original 45k results and three 40k center-weighted comparisons.")
        if not inner_rows.empty:
            if not inner_rows.method.eq("inner_bootstrap_support").all():
                raise ValueError("Unexpected method in the 40k inner-placement export")
            rows = pd.concat([rows, inner_rows], ignore_index=True)
        if not rows.seed.eq(0).all() or not rows.budget.isin(SCREEN).all() or rows.groupby(["pool_seed","condition"]).annotation_sha256.nunique().gt(1).any():
            raise ValueError("Unexpected 40k native classifier budget, annotation or head seed")
        refs = list(REQUIRED)
        if candidate != "uncovered_support":
            refs.append("uncovered_support")
        if candidate == "inner_bootstrap_support":
            refs.append("outer_bootstrap_support")
        scores = rows.pivot(index=["pool_seed","condition","budget"],columns="method",values="mlp").reindex(columns=[candidate,*refs])
        diffs = scores[refs].rsub(scores[candidate],axis=0).round(8)
        results, domains = [], []
        for pool in (20261207, 20261208):
            for c in conditions:
                mask = (diffs.index.get_level_values("pool_seed")==pool) & (diffs.index.get_level_values("condition")==c)
                part = diffs[mask]
                row = {"Pool":pool, "Condition":condition_name(c)}
                for ref in refs:
                    d = part[ref].dropna()
                    row[names[ref]] = f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                joint = part[list(REQUIRED)].dropna()
                wins = joint.gt(0).all(axis=1).sum()
                row["Joint wins"] = f"{wins} / {len(joint)}" if len(joint) else "Pending"
                if len(joint)==5:
                    means_pass = joint.mean().ge(.5-1e-10).all()
                    row["Result"] = ("Meets criterion" if means_pass and wins>=4 else
                                     "Individual wins only" if means_pass and joint.gt(0).sum().ge(4).all() else "Below criterion")
                else:
                    row["Result"] = "Pending"
                results.append(row)
            for label, cs in [("All settings",conditions), ("Symmetric",[c for c in conditions if c.startswith("sym")]),("Asymmetric",[c for c in conditions if c.startswith("asym")])]:
                group = diffs[(diffs.index.get_level_values("pool_seed")==pool)&diffs.index.get_level_values("condition").isin(cs)]
                out={"Pool":pool,"Group":label}
                for ref in refs:
                    d=group[ref].dropna()
                    out[names[ref]]=f"{d.mean():+.2f} pp · {d.gt(0).sum()}W / {len(d)}" if len(d) else "Pending"
                domains.append(out)
        st.caption("The threshold requires a ≥0.50-point mean gain versus each of the three herding controls and a strict simultaneous win in at least four of five budgets within a condition. Compare H(1+u) to H to isolate the effect of the uncertainty multiplier.")
        pooled = pd.DataFrame(results)
        resolved = pooled[pooled.Result.ne("Pending")]
        complete = resolved.groupby("Condition").size().eq(2)
        both = resolved.Result.eq("Meets criterion").groupby(resolved.Condition).sum().eq(2)
        passed = both[both].index.tolist()
        if passed:
            replicated = ", ".join(passed) + " met the threshold on both pools."
        elif complete.sum()==len(conditions):
            replicated = "No condition met the threshold on both pools."
        else:
            replicated = "No condition has met the threshold on both pools so far."
        st.caption(f"{int(complete.sum())} / {len(conditions)} conditions have all five matched budgets on both pools. {replicated}")
        st.dataframe(pooled,hide_index=True,width="stretch")
        st.dataframe(pd.DataFrame(domains),hide_index=True,width="stretch")
        a,b = st.columns(2)
        pool = a.selectbox("40k pool for budget details",[20261207,20261208],key="native_pool_details")
        condition = b.selectbox("40k condition for budget details",conditions,index=conditions.index("cifar100n"),format_func=condition_name,key="native_pool_detail_condition")
        try:
            checkpoints = scores.xs((pool,condition),level=("pool_seed","condition")).reindex(SCREEN)
        except KeyError:
            checkpoints = pd.DataFrame(index=pd.Index(SCREEN,name="budget"),columns=[candidate,*refs],dtype=float)
        st.caption("Each row gives test accuracy in percent for the selected pool, annotation condition and budget.")
        st.dataframe(checkpoints.rename(columns=names).rename_axis("Labels").reset_index().round(3),hide_index=True,width="stretch")
        st.download_button("Download native 40k pool measurements",file.read_bytes(),"native_40k_confirmation.csv","text/csv")
        if inner.is_file():
            st.download_button("Download 40k neighbor-wise uncertainty follow-up",inner.read_bytes(),"native_40k_inner.csv","text/csv")
    early = file.parent / "early/accuracy.csv"
    if early.is_file():
        with st.expander("Independent 40,000-image pools · 500, 600 and 700 labels"):
            st.caption("These three intermediate budgets were chosen after examining 400 and 800 labels on the same pools. The primary endpoint is H versus unit MaxHerding. A condition qualifies when the mean gain reaches 0.50 points with at least two strict wins out of three in each pool.")
            raw = pd.read_csv(early)
            st.caption(f"{len(raw)} / 240 native checkpoints. Both pools use the shared clean test set and share 35,576 training images.")
            if len(raw)==240:
                full = raw.pivot(index=["pool_seed","condition","budget"],columns="method",values="mlp")
                if set(full.index.get_level_values("budget")) != {500,600,700} or full[["uncovered_support",*REQUIRED]].isna().any().any():
                    raise ValueError("The 240-checkpoint early-budget cohort has incomplete matches")
                headlines = []
                for reference in REQUIRED:
                    gains = (full.uncovered_support-full[reference]).round(7)
                    groups = gains.groupby(level=["pool_seed","condition"])
                    success = (groups.mean().ge(.5-1e-8) & gains.gt(0).groupby(level=["pool_seed","condition"]).sum().ge(2))
                    passed = success.groupby(level="condition").all()
                    label = {"maxherding":"MaxHerding","uherding":"lab U","bootstrap":"1+u"}[reference]
                    human = "passed" if passed.loc["cifar100n"] else "below criterion"
                    headlines.append(f"**{label} {int(passed.sum())}/10** ({int(passed.drop('cifar100n').sum())}/9 clean or synthetic, CIFAR-100N {human})")
                st.markdown("H passed on both pools at 500, 600 and 700 labels against "+ " · ".join(headlines)+".")
            a,b = st.columns(2)
            ref = a.selectbox("Early-budget reference",list(REQUIRED),format_func=names.get,key="early_pool_ref")
            metric = b.selectbox("Early-budget readout",["mlp","one_nn"],format_func={"mlp":"Original neural classifier","one_nn":"Cosine 1NN"}.get,key="early_pool_metric")
            wide = raw.pivot(index=["pool_seed","condition","budget"],columns="method",values=metric).reindex(columns=["uncovered_support",*REQUIRED])
            cells = wide[["uncovered_support",ref]].copy()
            cells["gain"] = (cells["uncovered_support"]-cells[ref]).round(7)
            matched = cells.dropna().reset_index()
            if matched.empty:
                st.info("Waiting for matching checkpoints.")
            else:
                stats = matched.groupby(["pool_seed","condition"]).gain.agg(mean="mean",wins=lambda s:s.gt(0).sum(),n="size").reset_index()
                joint = wide.dropna()
                wins = joint[list(REQUIRED)].rsub(joint["uncovered_support"],axis=0).round(7).gt(0).all(axis=1)
                counts = wins.groupby(level=["pool_seed","condition"]).agg(["sum","count"])
                stats = stats.merge(counts,left_on=["pool_seed","condition"],right_index=True,how="left",validate="one_to_one")
                stats["Joint wins vs all three"] = [f"{int(s)} / {int(n)}" if pd.notna(n) else "Pending" for s,n in zip(stats.pop("sum"),stats.pop("count"))]
                stats["result"] = ["Pending" if r.n<3 else "Meets criterion" if r.mean>=.5-1e-8 and r.wins>=2 else "Below criterion" for r in stats.itertuples()]
                passed = stats[stats.result.eq("Meets criterion")].groupby("condition").size()
                both = [condition_name(c) for c in passed[passed.eq(2)].index]
                st.caption("Conditions meeting the criterion on both pools so far: "+(", ".join(both) if both else "none")+".")
                stats["condition"] = stats.condition.map(condition_name)
                st.dataframe(stats.rename(columns={"pool_seed":"Pool","condition":"Condition","mean":"Mean gain (pp)","wins":"Wins","n":"Paired budgets","result":"Pool result"}).round(3),hide_index=True,width="stretch")
                pool,cond = st.columns(2)
                selected_pool = pool.selectbox("Early-budget pool",[20261207,20261208],key="early_budget_pool")
                selected_condition = cond.selectbox("Early-budget annotation condition",conditions,format_func=condition_name,key="early_budget_condition")
                try:
                    points = wide.xs((selected_pool,selected_condition),level=("pool_seed","condition")).reindex([500,600,700])
                except KeyError:
                    points = pd.DataFrame(index=pd.Index([500,600,700],name="budget"),columns=wide.columns)
                st.dataframe(points.rename(columns=names).rename_axis("Labels").reset_index().round(3),hide_index=True,width="stretch")
                st.download_button("Download early-budget native measurements",early.read_bytes(),"40k_early_budget.csv","text/csv")
    pc_study = file.parent / "probcover"
    summary = pc_study / "summary.csv"
    if summary.is_file():
        with st.expander("Published plain ProbCover on two 40,000-image pools"):
            st.caption("This follow-up checks whether center H(1+u) beats published plain ProbCover on fixed CIFAR-100N. Clean, symmetric 50% and asymmetric 40% provide comparisons. ProbCover starts empty and buys its own first 100 on each pool. All labeled images use the same features, annotations, classifier and test images within a pool.")
            native = pc_study / "accuracy.csv"
            native_count = len(pd.read_csv(native)) if native.is_file() else 0
            st.caption(f"Plain ProbCover has {native_count} / 40 dedicated neural checkpoints. The two pools share 35,576 training images.")
            left, right = st.columns(2)
            methods = ["outer_bootstrap_support","uncovered_support","inner_bootstrap_support"]
            method = left.selectbox("40k selector vs published ProbCover",methods,format_func=names.get,key="external_pc_pool_method")
            readouts = {"mlp":"Original neural classifier · five budgets","one_nn":"Cosine 1NN · 17 budgets"}
            metric = right.selectbox("40k ProbCover comparison readout",list(readouts),format_func=readouts.get,key="external_pc_pool_metric")
            rows = pd.read_csv(summary).query("method == @method and metric == @metric and reference == 'probcover'").copy()
            if rows.empty:
                st.info("Waiting for complete matched curves for this readout.")
            else:
                rows["order"] = pd.Categorical(rows.condition,categories=["cifar100n","clean","sym50","asym40"],ordered=True)
                rows = rows.sort_values(["order","pool_seed"])
                passed = (rows.mean_pp.ge(.5-1e-10) & rows.wins.ge(4))
                if metric=="mlp":
                    both = passed.groupby(rows.condition).sum().eq(2)
                    validated = [condition_name(c) for c in both[both].index]
                    result = ", ".join(validated) + " qualified." if validated else (
                        "No condition qualified on both pools." if len(rows)==8 else "No condition has yet qualified on both pools.")
                    st.caption("A condition qualifies if both pools achieve a mean gain of 0.50 pp and at least four of five wins each. " + result)
                rows["condition"] = rows.condition.map(condition_name)
                labels = {"condition":"Condition","pool_seed":"Pool","mean_pp":"Mean gain vs ProbCover (pp)","wins":"Wins","ties":"Ties","n":"Budgets"}
                st.dataframe(rows[list(labels)].rename(columns=labels).round(3),hide_index=True,width="stretch")
            paired = pc_study / "paired.csv"
            if paired.is_file():
                a,b = st.columns(2)
                pool = a.selectbox("40k ProbCover pool",[20261207,20261208],key="external_pc_pool")
                condition = b.selectbox("40k ProbCover condition",["cifar100n","clean","sym50","asym40"],format_func=condition_name,key="external_pc_condition")
                points = pd.read_csv(paired).query("metric == @metric and method == @method and pool_seed == @pool and condition == @condition and budget >= 400")
                values = {"budget":"Labels","candidate_accuracy":names[method]+" (%)","reference_accuracy":"Published plain ProbCover (%)","difference_pp":"Gain (pp)"}
                st.dataframe(points.sort_values("budget")[list(values)].rename(columns=values).round(3),hide_index=True,width="stretch")
                st.download_button("Download paired 40k ProbCover accuracies",paired.read_bytes(),"40k_probcover_pairs.csv","text/csv")
