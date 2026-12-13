"""Generate a coverage audit of complete curves, frozen transfer and four-point checks."""
import json
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
import numpy as np

from report import HERE, LIB, KEY, GRID, SCREEN, write

BANKS={"byol":"CIFAR-100 BYOL","simclr":"CIFAR-100 SimCLR","imagenet50":"ImageNet50 BYOL",
       "barlow":"CIFAR-100 Barlow Twins","moco":"CIFAR-100 MoCo v2+"}
PARENTS={"probcover":"ProbCover","maxherding":"MaxHerding","released_uherding":"Released U-Herding","uherding":"Full-pool U-Herding"}
NAMES={"cross":"Shared Prototype Regret","rawjoint":"Shared margin","joint":"Shared adjusted margin","regret":"Prototype Regret"}


def summary(x):
    v=x.dropna().round(6)
    if v.empty:return "—"
    mean=Decimal(f"{v.mean():.9f}").quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
    if not mean:mean=abs(mean)
    return f"{v.gt(0).sum()}/{len(v)} ({mean:+.2f})"


def radius_results():
    grid=pd.read_csv(HERE/"radius_grid.csv")
    pairs=pd.read_csv(HERE/"radius_comparisons.csv")
    raw=pd.read_csv(HERE/"radius_scores.csv")
    labels={"conditional_pc":"Conditional regret","pairvote_pc":"Pair disagreement","total_pc":"Total disagreement",
            "brier_pc":"Brier regret","distinct_pc":"Distinct-neighbor Brier regret",
            "crossfit_pc":"Separate classifier draws","meanrest_pc":"Pooled leader probability","meanmargin_pc":"Pooled margin",
            "rawrest_pc":"Unadjusted leader versus rest","duel_pc":"Leader versus runner-up",
            "adjusted_pc":"Adjusted margin","hit_pc":"Adjusted margin × hit probability",
            "miss_pc":"Adjusted margin × miss probability",
            "allgini_pc":"Multiclass excess Gini","standard_pc":"Ordinary Gini","rest_pc":"Leader versus rest",
            "cross_pc":"Shared prototype regret","regret_pc":"Prototype regret","joint_pc":"Shared adjusted margin",
            "direct_pc":"Direct uncertainty + shared regret","sharedgini_pc":"Shared adjusted Gini",
            "either_pc":"Adjusted Gini","rawjoint_pc":"Shared margin","shared_pc":"Shared coverage",
            "delegate_pc":"Delegated coverage","margin_pc":"Classifier margin","chance_pc":"Adjusted margin",
            "affinity_pc":"Affinity","evidence_pc":"Evidence","own_pc":"Own regret","blend_pc":"Unshared fallback"}
    main=["cross_pc","regret_pc","joint_pc","direct_pc","sharedgini_pc"]
    lines=["# Can a new weight beat tuned ProbCover?","",
           "Choose one radius per bank using only plain ProbCover. Use all 14 clean budgets, equally weighted from 100 through 1,400. Keep that radius at every budget and every noise level. Results chosen using test accuracy are exploratory. No variant chooses its own radius.",
           "", "The grid contains 12 radii from 0.45 to 1.00 per bank. Five orders ran out of uncovered images too early. All 31 remaining orders have complete cosine 1NN measurements. The training-purity alternative uses the largest radius tested with at least 95% pure balls under pseudo-labels, following [ProbCover section 3.3](https://arxiv.org/pdf/2205.11320). The paper's ImageNet experiment used DINO. This study uses BYOL on ImageNet50.",
           "", "## Plain clean accuracy by radius","",
           "Only complete curves enter the ranks. Until a bank is complete its MLP leader is provisional. The gap is the leading plain mean minus the next highest mean."]
    rows=[]
    for bank,g in grid.groupby("bank"):
        best=g[g.mlp_rank.eq(1)].iloc[0]
        next_best=g[g.mlp_rank.eq(2)].iloc[0]
        nn=g[g.nn_rank.eq(1)].iloc[0]
        rows.append([BANKS[bank],f"{g.complete.sum()}/{len(g)}",f"{g[g.paper].radius.item():.2f}",f"{nn.radius:.2f}",
                     f"{best.radius:.2f}",f"{best.mlp_mean:.3f}%",f"{next_best.radius:.2f}",f"{best.mlp_mean-next_best.mlp_mean:.3f}"])
    table(lines,["Bank","MLP curves","Purity","1NN choice","MLP leader","Mean MLP","Runner-up","Gap (pp)"],rows)
    top=len(lines)
    sensitivity=pd.read_csv(HERE/"radius_sensitivity.csv")
    head=sensitivity[sensitivity.method.isin(main)].merge(grid[["bank","radius","mlp_rank","mlp_mean"]],
                                                        on=["bank","radius"],validate="many_to_one")
    lines+=["## What happens at nearby radii?","",
            "Each row compares each weight to plain ProbCover on that row's graph. The radius marked in bold has the highest plain mean in its bank. Each result gives strict wins / 14 budgets and mean MLP gain in percentage points. A dash means there is no complete matched curve. [All matched budgets](radius_sensitivity.csv)."]
    rows=[]
    for (bank,r),g in head.groupby(["bank","radius"]):
        assert np.isclose(g.control.mean(),g.mlp_mean.iloc[0])
        label=f"**{r:.2f}**" if g.mlp_rank.iloc[0]==1 else f"{r:.2f}"
        rows.append([BANKS[bank],label,f"{g.control.mean():.3f}%",*[summary(g.loc[g.method.eq(m),"pp"]) for m in main]])
    table(lines,["Bank","Radius","Plain MLP",*[labels[m] for m in main]],rows)
    clean=pairs[pairs.condition.eq("clean")&pairs.kind.eq("matched")]
    scores=raw[raw.condition.eq("clean")&raw.method.eq("plain")].dropna(subset=["mlp"])
    scores=scores[scores.groupby(["bank","radius"]).mlp.transform("size").eq(14)]
    by_budget=scores.groupby(KEY).mlp.max().rename("strongest").reset_index()
    controls=pd.read_csv(LIB/"radius_winners_20261212/plain_mlp.csv")[KEY+["best_three","best_eight"]]
    matched=clean[clean.scheme.eq("MLP")&clean.metric.eq("mlp")].merge(by_budget,on=KEY,validate="many_to_one").merge(controls,on=KEY,validate="many_to_one")
    assert matched.strongest.ge(matched.control).all()
    for k in ["best_three","best_eight"]:
        matched[k+"_tuned"]=matched[[k,"control"]].max(axis=1,skipna=False)
    write(matched,HERE/"radius_diagnostics.csv")
    banks=["byol","simclr","imagenet50"]
    rows=[]
    for method in main:
        d=matched[matched.method.eq(method)]
        if not all(tuple(sorted(d.loc[d.bank.eq(b),"budget"]))==GRID for b in banks):continue
        wins=[summary(d.loc[d.bank.eq(b),"pp"]) for b in banks]
        rows.append([labels[method],*wins,summary(d.pp),int(d.pp.eq(0).sum()),int(d.pp.lt(0).sum()),
                     summary(d.accuracy-d.strongest)])
    if rows:
        overview=["## One weight across all three setups","",
                  "The only change is which uncovered targets count more from the second batch on. Each cell shows strict wins / budgets (mean clean MLP gain in percentage points). The shared first 100 labels always tie. The last column allows plain ProbCover to use its best tested radius separately at every budget, while each candidate keeps its single radius. Results use seed 0. [Check the repeats](#new-acquisition-and-classifier-seeds)."]
        table(overview,["Weight",*[BANKS[b] for b in banks],"All 42","Ties","Losses","vs best per budget"],rows)
        lines[top:top]=overview
    lines+=["## Same-radius weight changes","",
            "Each entry gives strict wins / budgets and mean gain in percentage points. The initial 100 images are identical. Ties count in the denominator. Only full curves are shown. The last two columns add tuned ProbCover to the corresponding fixed reference panels. The strongest radius at each budget is a separate, deliberately demanding diagnostic that chooses after seeing every score."]
    rows=[]
    for (bank,m),g in matched.groupby(["bank","method"]):
        if len(g)!=14:continue
        rows.append([BANKS[bank],f"{g.radius.iloc[0]:.2f}",labels[m],summary(g.pp),summary(g.accuracy-g.strongest),
                     summary(g.accuracy-g.best_three_tuned),summary(g.accuracy-g.best_eight_tuned)])
    table(lines,["Bank","Radius","Weight","vs matched plain","vs best radius per budget","vs 3 + tuned","vs 8 + tuned"],rows)
    lines+=["## Does the answer depend on how the radius is selected?","",
            "Compare with the identical-radius control on both the original MLP and cosine 1NN. Each row changes only the acquisition weight. An incomplete row shows its actual denominator. The group using the MLP choice may change until all radii finish."]
    rows=[]
    for (bank,m,scheme),g in clean[clean.method.isin(main)].groupby(["bank","method","scheme"]):
        rows.append([BANKS[bank],labels[m],scheme,f"{g.radius.iloc[0]:.2f}",summary(g.loc[g.metric.eq("mlp"),"pp"]),
                     summary(g.loc[g.metric.eq("one_nn"),"pp"])])
    table(lines,["Bank","Weight","Choice","Radius","MLP vs plain","1NN vs plain"],rows)
    rep=HERE/"radius_repeats.csv"
    if rep.exists():
        repeats=pd.read_csv(rep)
        rows=[]
        for (bank,m),g in repeats.groupby(["bank","method"]):
            result={seed:summary(t.pp) for seed,t in g.groupby("seed") if len(t)==14}
            if not result:continue
            means=summary(g.groupby("budget").pp.mean()) if len(result)==2 else "—"
            name=labels.get(m,"Plain 0.90 vs plain 0.85")
            rows.append([BANKS[bank],name,"0.85" if bank=="imagenet50" else "0.65",result.get(1,"—"),result.get(2,"—"),means])
        if rows:
            lines+=["## New acquisition and classifier seeds","",
                    "Fixed radii throughout. Keep each original plain order, recompute all later selections for every weighted method, and retrain both MLPs with the same seed. Only full curves appear. Count each budget once after averaging its two paired gains. Exclude the seed that informed the radius search. Plain 0.90 vs 0.85 measures radius sensitivity separately. [Measured repeat pairs](radius_repeats.csv)."]
            table(lines,["Bank","Weight or check","Control radius","Seed 1","Seed 2","Mean across new seeds"],rows)
        if "vs_best_full" in repeats:
            rows=[]
            for (bank,m),g in repeats[repeats.method.ne("pc_r090")].groupby(["bank","method"]):
                if len(g)!=2*len(GRID) or g.vs_best_full.isna().any():continue
                assert g.groupby("budget").seed.nunique().eq(2).all()
                mean=g.groupby("budget")[["pp","vs_090","vs_both","vs_best_full"]].mean()
                rows.append([BANKS[bank],labels[m],*[summary(mean[col]) for col in mean]])
            if rows:
                lines+=["## Do the new seeds beat stronger controls?","",
                        "The first column compares each method to its matched plain graph. On ImageNet50 we also check plain 0.90 and whichever of 0.85 or 0.90 did better at each seed and budget. The last column uses the best of the matched plain graph, MaxHerding and full-pool U-Herding. Take the maximum before averaging gains over the two new seeds. Released U-Herding has only the original seed in this comparison."]
                table(lines,["Bank","Weight","vs matched","vs 0.90","vs stronger radius","vs strongest of 3"],rows)
    lines+=["## Transfer to other label conditions","",
            "Use the clean MLP control radius throughout. Report only complete matched 14-budget MLP comparisons. A missing pair is absent evidence. Human labels are the same verified official CIFAR-100N vector for each arm. The original clean test set remains fixed."]
    rows=[]
    other=pairs[pairs.condition.ne("clean") & pairs.kind.eq("matched") & pairs.scheme.eq("MLP") &
                pairs.metric.eq("mlp") & pairs.method.isin(main)]
    for (bank,c,m),g in other.groupby(["bank","condition","method"]):
        if len(g)!=14:continue
        rows.append([BANKS[bank],labels[m],f"{g.radius.iloc[0]:.2f}",c,summary(g.pp)])
    table(lines,["Bank","Weight","Radius","Labels","MLP vs plain"],rows)
    lines+=["## Checks and limitations","",
            "The MLP is the original 300-epoch evaluator trained on every selected label. The radius search and main comparisons use seed 0. The repeat section uses seeds 1 and 2 on the same test images. We verify the split and annotation hashes. These nested budgets are correlated. The human split is separate from simulated corruption. Two older repeated fits on the same initial SimCLR labels at training-purity radius 0.50 and asymmetric 20% differed by one prediction. Both weights use the parent fit for that identical start. [Original measurements](radius_initial_refits.csv).",
            "", "See [the complete grid](radius_grid.csv), [all radius scores](radius_scores.csv), [paired gains](radius_comparisons.csv), [summary by regime](radius_summary.csv) and [per-budget diagnostic](radius_diagnostics.csv). The comparison files distinguish the same radius, a different radius and other selectors. Only the same-radius rows support a claim about the effect of a weight."]
    (HERE/"RADIUS_RESULTS.md").write_text("\n".join(lines)+"\n")


def table(lines,columns,body):
    lines.extend(["","| "+" | ".join(columns)+" |","|"+"---|"*len(columns)])
    lines.extend("| "+" | ".join(map(str,r))+" |" for r in body)
    lines.append("")


def rule_results(lines):
    pilot=pd.read_csv(HERE/"rule_pilot.csv")
    lines+=["## Full-pool family chosen by training coverage","",
            "If at least half the images have a neighbor in the training ball, use shared regret with ProbCover. Otherwise use the background-adjusted margin inside full-pool U-Herding. This changes the sparse branch of the preceding rule. The same decision holds throughout all 14 budgets. The parent column keeps the same choice and restores each original weight. The fourth control adds released U-Herding to the three full-pool references.",
            "", "These are exploratory comparisons. Earlier results informed the rule. Check the separate matched seed runs and the additional feature banks before drawing a conclusion. A pass in the three-reference column alone cannot establish a lead over released U-Herding."]
    rows=[]
    for (case,bank),g in pilot.groupby(["condition","bank"],sort=False):
        if len(g)!=14:continue
        rows.append([BANKS[bank],"Clean" if case=="clean" else "CIFAR-100N",PARENTS[g.parent.iloc[0]],
                     *[summary(g[k+"_pp"]) for k in ("parent","best_three","best_four","best_eight")]])
    rows.sort(key=lambda r:(r[1]!="Clean",r[0]))
    table(lines,["Dataset / features","Labels","Parent","vs parent","vs 3","vs 4","vs 8"],rows)
    if not (HERE/"rule_pairs.csv").exists():return
    runs=pd.read_csv(HERE/"rule_pairs.csv")
    new=pd.read_csv(HERE/"rule_new.csv")
    all_seeds=pd.read_csv(HERE/"rule_means.csv")
    rows=[]
    for (case,bank),g in runs.groupby(["condition","bank"]):
        per={s:summary(h.best_three_pp) for s,h in g.groupby("seed") if len(h)==14}
        if not per:continue
        def fmt(df):
            t=df.loc[df.condition.eq(case)&df.bank.eq(bank)]
            return summary(t.best_three_pp) if len(t)==14 else "—"
        rows.append([BANKS[bank],"Clean" if case=="clean" else "CIFAR-100N",*[per.get(i,"—") for i in range(3)],
                     fmt(new),fmt(all_seeds)])
    lines+=["### Matched repeats of the full-pool family","",
            "Each budget compares the candidate with the strongest of the same three controls under the same seed. Average these paired differences at each budget and count strict wins. The new-seed column excludes the pilot seed. A cell requires all 14 budgets. Partial curves appear in [the measured pairs](rule_pairs.csv)."]
    if rows:table(lines,["Dataset / features","Labels","Seed 0","Seed 1","Seed 2","New seeds","All seeds"],rows)
    else:lines+=["","Waiting for the first complete matched repeat.",""]


def profile(main):
    """Keep the screen decision fixed after evaluating additional budgets."""
    mask=main.family.isin(["evidence","affinity","direct","sharedgini","blend","either"])
    data=main[mask].copy()
    keys=KEY+["parent","test_count"]
    for family,name in (("either","gini"),("cross","regret_shared")):
        ref=main.loc[main.family.eq(family),keys+["accuracy"]].rename(columns={"accuracy":name})
        data=data.merge(ref,on=keys,how="left",validate="many_to_one")
    data["best_four"]=data[["best_three","released_uherding"]].max(axis=1,skipna=False)
    for k in ("gini","best_four","regret_shared"):
        data[k+"_pp"]=(data.accuracy-data[k]).round(6)
    data=data[data.condition.isin(["clean","cifar100n"])]
    assert data.loc[(data.budget==100)&data.gini.notna(),"gini_pp"].eq(0).all()
    return data


def decision(g):
    screen=g[g.budget.isin(SCREEN)]
    if len(screen)!=4:return "Pending"
    assert tuple(sorted(screen.budget))==SCREEN
    own=screen.parent_pp
    best=screen.best_three_pp
    a=own.gt(0).sum()==3 and own.mean().round(6)>=.5
    b=best.gt(0).sum()>=3 and best.mean().round(6)>=.5 and own.mean()>0
    if g.family.iloc[0]=="blend":a=False
    if a and b:return "Both"
    if a:return "Parent"
    return "Best of 3" if b else "No"


def comparisons(main,lines):
    data=profile(main)
    write(data,HERE/"ablations.csv")
    probes=data[data.family.isin(["evidence","affinity"])]
    names={"evidence":"Evidence","affinity":"Affinity","direct":"Direct uncertainty","sharedgini":"Shared Gini","either":"Adjusted Gini"}
    for condition in ("clean","cifar100n"):
        rows=[]
        extra=[]
        for (bank,p,f),g in probes[probes.condition.eq(condition)].groupby(["bank","parent","family"]):
            s=g[g.budget.isin(SCREEN)]
            if len(s)!=4:continue
            entries=[BANKS[bank],PARENTS[p],names[f]]
            rows.append([*entries,summary(s.parent_pp),summary(s.gini_pp),summary(s.uherding_pp),
                         summary(s.best_three_pp),summary(s.best_four_pp),summary(s.best_eight_pp),decision(g)])
            if len(g)==len(GRID):
                ten=g[~g.budget.isin(SCREEN)]
                extra.append([*entries,summary(g.parent_pp),summary(ten.parent_pp),summary(g.gini_pp),
                              summary(g.best_three_pp),summary(g.best_four_pp),summary(g.best_eight_pp)])
        if rows:
            lines+=["## Top-two weights on "+("clean labels" if condition=="clean" else "CIFAR-100N"),"",
                    "Four initial MLP budgets, 100, 400, 800 and 1,400. Evidence multiplies adjusted Gini by the mass above background. Affinity takes its square root. The Gini comparison holds the parent fixed. A dash indicates a missing paired control. The full-pool U column uses the classifier margin. The fourth control is the authors’ released adaptive U-Herding. A lead at 100 against the three standard controls can come entirely from that selector's first batch.",
                    "", "The last column records which four-point advancement criterion was met. Only the parent column measures the improvement to the starting selector. Additional comparison curves for the same parent or human condition can be included even when they miss the criterion."]
            table(lines,["Dataset / features","Parent","Weight","vs parent","vs Gini","vs full-pool U","vs 3","vs 4","vs 8","Advance"],rows)
        if extra:
            table(lines,["Dataset / features","Parent","Weight","All vs parent","Ten added vs parent","vs Gini","vs 3","vs 4","vs 8"],extra)
        rows=[]
        for (bank,p,f),g in data[data.condition.eq(condition)&data.family.isin(["direct","sharedgini"])].groupby(["bank","parent","family"]):
            if len(g)!=len(GRID):continue
            ref="gini_pp" if f=="sharedgini" else "regret_shared_pp"
            if not g[ref].notna().all():continue
            rows.append([BANKS[bank],PARENTS[p],names[f],summary(g.parent_pp),summary(g[ref]),
                         summary(g.loc[~g.budget.isin(SCREEN),ref]),summary(g.best_three_pp),summary(g.best_eight_pp)])
        if rows:
            lines+=["## Effects of one extra term on "+("clean labels" if condition=="clean" else "CIFAR-100N"),"",
                    "Direct uncertainty adds a classifier vote to shared regret. Shared Gini adds the shared coverage factor to adjusted Gini. Compare to the preceding weight with the same parent. Only pairs with all 14 budgets enter this table."]
            table(lines,["Dataset / features","Parent","Weight","vs parent","vs previous weight","Ten added vs previous","vs 3","vs 8"],rows)


def transfer(main):
    counts=pd.read_csv(LIB/"radius_screen_20261212/class_counts.csv")
    support=counts[(counts.budget==100)&counts.radius.eq(.65)].set_index("bank")
    support=1-support.isolated_count/support.eligible
    fractions=support.to_dict()
    parts=[main[main.method.isin(["cross_pc","cross_max"])].copy()]
    extra=HERE/"encoder_pairs.csv"
    if extra.is_file():
        inc=pd.read_csv(extra).dropna(subset=["mlp"])
        for bank,v in inc.groupby("bank"):
            fractions[bank]=json.loads((HERE/"other"/bank/"evaluation_manifest.json").read_text())["supported"]
            np.testing.assert_allclose(fractions[bank],v.fraction_supported,atol=1e-6)
        parts.append(inc.assign(accuracy=inc.mlp))
    x=pd.concat(parts,ignore_index=True)
    assert not x.duplicated(KEY+["parent"]).any()
    x["fraction_supported"]=x.bank.map(fractions)
    assert x.fraction_supported.between(0,1).all()
    x["rule_parent"]=np.where(x.fraction_supported.ge(.5),"probcover","maxherding")
    x["chosen"]=x.parent.eq(x.rule_parent)
    if "chosen_parent" in x:
        ext=x.chosen_parent.notna()
        assert x.loc[ext,"chosen_parent"].eq(x.loc[ext,"rule_parent"]).all()
    out=x[KEY+["method","parent","membership_key","fraction_supported","rule_parent","chosen","accuracy","parent_accuracy",
              "parent_pp","best_three","best_three_pp","best_eight","best_eight_pp"]]
    for c in ("parent_pp","best_three_pp","best_eight_pp"):
        np.testing.assert_allclose(out.accuracy-out[c.replace("_pp","_accuracy" if c=="parent_pp" else "")],out[c],atol=1e-6,equal_nan=True)
    write(out,HERE/"transfer_check.csv")
    return out


def vote_results():
    from vote_report import FAMILY,TASKS
    x=pd.read_csv(HERE/"vote_pairs.csv")
    trial=pd.read_csv(HERE/"vote_screen.csv")
    data=pd.read_csv(HERE/"vote_repeats.csv")
    means=pd.read_csv(HERE/"vote_repeats_mean.csv")
    lines=["# Does the gain survive the published U-Herding control?","",
           "Every comparison uses the original 300-epoch evaluation MLP, ordinary labeled images and the same annotation vector within each pair. The first 100 labeled images are identical within a parent. Each cell gives strict wins / budgets and mean change in percentage points. Nested budgets share selected images. These counts are descriptive.","",
           "The primary three references are MaxHerding, classifier U-Herding on the full pool, and ProbCover with radius 0.65 on both CIFAR-100 encoders or 0.85 on ImageNet50. Those radii were selected using clean test accuracy. The fourth is the authors' sampled adaptive U-Herding. The comparison remains exploratory.","",
           "## Fresh seeds 1 and 2","",
           "Each seed retrains the acquisition and evaluation classifiers. For published U-Herding each also draws its own candidate stream, including the cold start. The strongest reference is determined at every seed and budget before averaging the gains across the two seeds. A row needs all 14 budgets on both seeds. CIFAR-100N uses the fixed official human vector and the original clean test targets."]
    header=["Bank","Parent","Weight","vs parent","vs published U","vs best of 3","vs best of 4"]
    def row(bank,parent,family,g):
        return [BANKS[bank],PARENTS[parent],FAMILY[family],*[summary(g[k+"_pp"]) for k in ("parent","released_uherding","best_three","best_four")]]
    for cond,title in [("clean","Clean labels"),("cifar100n","CIFAR-100N")]:
        rows=[row(b,p,f,g) for (b,p,f),g in means[means.condition.eq(cond)].groupby(["bank","parent","family"]) if len(g)==14]
        if rows:
            lines+=["","### "+title]
            table(lines,header,rows)
    rows=[]
    for (bank,parent,family),g in data[data.condition.eq("clean")].groupby(["bank","parent","family"]):
        if len(g)!=28:continue
        rows.append([BANKS[bank],PARENTS[parent],FAMILY[family],
                     *[summary(g[g.seed.eq(seed)][m]) for m in ("parent_pp","best_four_pp") for seed in (1,2)]])
    table(lines,["Bank","Parent","Weight","vs parent 1","vs parent 2","vs best of 4 on 1","vs best of 4 on 2"],rows)
    which=data[data.parent.eq("released_uherding")&data.condition.eq("clean")&data.bank.eq("imagenet50")]
    matched=which.pivot(index=["budget","seed","annotation_sha256"],columns="family",values="accuracy")
    if {"rest","adjusted","either"}<=set(matched):
        margin=(matched.rest-matched.adjusted).unstack("seed")
        gini=(matched.rest-matched.either).unstack("seed")
        if len(margin)==14 and not margin.isna().any().any() and not gini.isna().any().any():
            lines+=["### What does the multiclass correction add on ImageNet50?",
                    "Keep the released sampling rule, candidate streams, batch sizes, classifier and evaluation fixed. Compare leader versus rest to the same parent's two-class alternatives."]
            table(lines,["Comparison","Seed 1","Seed 2","Mean by budget"],
                  [[title,summary(t[1]),summary(t[2]),summary(t.mean(axis=1))]
                   for title,t in (("vs adjusted margin",margin),("vs adjusted Gini",gini))])
    lines+=["## Pilot results with seed 0","",
            f"{trial.trial.sum()} of {len(TASKS)} planned four-budget pilot curves have all four MLP measurements. The main table includes existing controls. The wider panel adds the archived radius, the purity radius, TypiClust and both NPC controls. Both NPC controls keep their own original training code. All 14 measured budgets are required for this table."]
    rows=[]
    for (bank,parent,family),g in x[x.condition.eq("clean")].groupby(["bank","parent","family"]):
        if len(g)!=14:continue
        g=g.assign(released_uherding_pp=g.accuracy-g.released_uherding)
        rows.append(row(bank,parent,family,g)+[summary(g.best_eight_pp)])
    table(lines,header+["vs wider panel"],rows)
    rows=[]
    for (bank,parent,family),g in x[x.family.isin(["hit","miss"])].groupby(["bank","parent","family"]):
        q=g.dropna(subset=["adjusted"])
        if not len(q):continue
        assert q.loc[q.budget.eq(100),"adjusted_pp"].eq(0).all()
        rows.append([BANKS[bank],PARENTS[parent],FAMILY[family],
                     *[summary(q[k+"_pp"]) for k in ("adjusted","parent","best_three","best_four")]])
    if rows:
        lines+=["## Can a random batch improve this target?","",
                "Each row uses only the budgets measured with and without the probability factor. The adjusted margin column isolates its effect. The other comparisons use the same budgets."]
        table(lines,["Bank","Parent","Weight","vs adjusted margin","vs parent","vs best of 3","vs best of 4"],rows)
    rows=[]
    for (bank,parent,family),g in x[x.family.isin(["rawrest","duel"])].groupby(["bank","parent","family"]):
        q=g.dropna(subset=["leader"])
        if not len(q):continue
        assert q.loc[q.budget.eq(100),"leader_pp"].eq(0).all()
        rows.append([BANKS[bank],PARENTS[parent],FAMILY[family],
                     *[summary(q[k+"_pp"]) for k in ("leader","parent","best_three","best_four")]])
    if rows:
        lines+=["## Are the background and the other classes useful?","",
                "The first comparison isolates one change to leader versus rest. A positive number favors removing that component. Only common budgets count."]
        table(lines,["Bank","Parent","Weight","vs leader versus rest","vs parent","vs best of 3","vs best of 4"],rows)
    for arm,comp,title,headers in [
        ("crossfit",["meanmargin","meanrest"],"Do separate classifier draws help?",["vs pooled margin","vs pooled leader"]),
        ("distinct",["regret","brier"],"Does excluding self-pairs help?",["vs prototype regret","vs Brier regret"])]:
        rows=[]
        for (bank,parent,c),g in x[x.family.eq(arm)].groupby(["bank","parent","condition"]):
            q=g.dropna(subset=comp)
            if not len(q):continue
            rows.append([BANKS[bank],PARENTS[parent],c,
                         *[summary(q[k+"_pp"]) for k in (*comp,"parent","best_four")]])
        if rows:
            lines+=["## "+title,"","Only budgets with measurements for all listed methods appear in a row."]
            table(lines,["Bank","Parent","Condition",*headers,"vs parent","vs best of 4"],rows)
    for cond,title in [("clean","Clean labels"),("cifar100n","CIFAR-100N")]:
        rows=[]
        for rec in trial[trial.trial & trial.condition.eq(cond)].itertuples():
            g=x[x.condition.eq(cond)&x.method.eq(rec.method)&x.bank.eq(rec.bank)&x.budget.isin(SCREEN)]
            assert len(g)==len(SCREEN)
            rows.append([BANKS[rec.bank],PARENTS[rec.parent],FAMILY[g.family.iat[0]],
                         *[summary(g[k+"_pp"]) for k in ("parent","best_three","best_four","regret","gini")],rec.measured])
        if rows:
            lines+=["## "+title+" at 100, 400, 800 and 1,400","",
                    "All differences below use only the four original budgets. The last column counts measured budgets including any later extensions. Each component comparison uses the same selector. A dash means no comparable measurements."]
            table(lines,["Bank","Parent","Weight","vs parent","vs best of 3","vs best of 4","vs regret","vs adjusted Gini","Measured"],rows)
    lines+=["[Protocol and formulas](VOTE_PROTOCOL.md) · [Original pairs](vote_pairs.csv) · [Screening rule](vote_screen.csv) · [Fresh released measurements](released_seeds.csv) · [Repeated pairs](vote_repeats.csv) · [Averages on common budgets](vote_repeats_mean.csv)",""]
    (HERE/"VOTE_RESULTS.md").write_text("\n".join(lines))


def report():
    radius_results()
    if (HERE/"vote_repeats_mean.csv").exists():vote_results()
    main=pd.read_csv(HERE/"paired.csv").query("metric=='mlp'")
    x=transfer(main)
    clean=x[x.condition.eq("clean")]
    lines=["# Does the same weight help each selector?", "",
           "See the [new selection seeds and the published U-Herding comparison](VOTE_RESULTS.md).","",
           "For optimized plain ProbCover, see the [radius search and matched comparisons](RADIUS_RESULTS.md).", "",
           "Strict wins / measured budgets, then mean change in percentage points. Ties count in the denominator. Each main curve uses one acquisition seed and the same original 300-epoch MLP within a pair. Only full curves enter the first two tables. See the Transfer view in Streamlit for partial curves.",
           "", "## Shared Prototype Regret on clean labels","",
           "Both selectors use the same target weight. The best of three is the highest accuracy at each budget among MaxHerding, full-pool classifier U-Herding and ProbCover at 0.65. The wider panel adds released U-Herding, training-calibrated ProbCover, TypiClust, NPC and weighted NPC. The two NPC references retain their own training procedure."]
    rows=[]
    for bank,label in BANKS.items():
        for p in ("probcover","maxherding"):
            g=clean[clean.bank.eq(bank)&clean.parent.eq(p)]
            if len(g)!=len(GRID):continue
            assert tuple(sorted(g.budget))==GRID
            assert (g[g.budget.eq(100)].parent_pp==0).all()
            v=g.parent_pp
            rows.append([label,PARENTS[p],summary(v),int(v.eq(0).sum()),int(v.lt(0).sum()),
                         summary(g.best_three_pp),summary(g.best_eight_pp)])
    table(lines,["Dataset / features","Parent","vs parent","Ties","Losses","vs best of 3","vs best of 8"],rows)
    if len(clean)==140:
        assert not clean.duplicated(["bank","parent","budget"]).any()
        assert clean.groupby(["bank","parent"]).size().eq(14).all()
        main_effect=clean.groupby(["bank","parent"]).parent_pp
        passed=((main_effect.mean()>0)&(main_effect.apply(lambda g:g.gt(0).sum())>7)).sum()
        strong=((main_effect.mean()>=.50)&(main_effect.apply(lambda g:g.gt(0).sum())>=12)).sum()
        v=clean.parent_pp
        lines+=[f"Across all five setups, {passed}/10 combinations improved on a majority of budgets with positive mean gain. {strong}/10 reached 12 wins and +0.50 pp. In total there were {v.gt(0).sum()} strict wins, {v.eq(0).sum()} first-batch ties and {v.lt(0).sum()} losses against the respective parent. The wide reference panel is unavailable on the two extra encoders.", ""]
    origin=clean[clean.bank.isin(list(BANKS)[:3])]
    assert len(origin)==84
    extra=origin[~origin.budget.isin(SCREEN)].parent_pp
    lines.extend([f"On the original three banks the two parent comparisons combined give {origin.parent_pp.gt(0).sum()} wins, {origin.parent_pp.eq(0).sum()} ties and {origin.parent_pp.lt(0).sum()} losses. The ten budgets outside the initial four-point screen give {extra.gt(0).sum()} wins out of {len(extra)}. The orders are nested, so these counts describe the curves. They are not independent trials.",
                  "", "## Can training geometry choose the parent?","",
                  "Use ProbCover when at least half the training targets have another point inside radius 0.65. Otherwise use MaxHerding. Apply Shared Prototype Regret throughout. This heuristic was chosen after seeing the first three banks and fixed before the two additional encoders. A pass requires 12/14 wins and +0.50 pp against the best of three on each bank."])
    rows=[]
    for bank,label in BANKS.items():
        g=clean[clean.bank.eq(bank)&clean.chosen]
        if len(g)!=14:continue
        y=g.best_three_pp
        rows.append([label,f"{g.fraction_supported.iloc[0]:.1%}",PARENTS[g.parent.iloc[0]],summary(y),
                     summary(g.best_eight_pp),"Yes" if y.gt(0).sum()>=12 and y.mean()>=.5 else "No"])
    table(lines,["Dataset / features","Has a neighbor","Parent","vs best of 3","vs best of 8","Pass vs 3"],rows)
    if (HERE/"selection_overlap.csv").exists():
        overlap=pd.read_csv(HERE/"selection_overlap.csv")
        assert overlap.shared_images.add(overlap.different_images).eq(overlap.budget).all()
        assert overlap.different_images.gt(0).eq(overlap.budget.gt(100)).all()
        matches=overlap.merge(clean,on=KEY+["parent","method","membership_key"],validate="one_to_one")
        assert len(matches)==len(clean)
        endpoints=overlap[overlap.budget.eq(1400)]
        lines+=["## Did the labeled sets actually change?","",
                "Compare the two sets of image IDs directly after verifying their ordered membership hashes. Each pair starts with the same 100 images. The counts below show how many of the 1,400 images selected with the new weight were absent from that parent's 1,400."]
        rows=[]
        for bank,label in BANKS.items():
            g=endpoints[endpoints.bank.eq(bank)].set_index("parent")
            if len(g):rows.append([label,*[int(g.loc[p,"different_images"]) if p in g.index else "—" for p in ("maxherding","probcover")]])
        table(lines,["Dataset / features","MaxHerding","ProbCover"],rows)
    lines+=["## Does the shared term help beyond prototype regret alone?","",
            "Hold the parent and the prototype vote calculation fixed. The only step changed here is multiplying the regret by the shared coverage factor. Compare this with adding the whole weight to a unit parent."]
    m=main[main.condition.eq("clean")&main.family.isin(NAMES)&main.parent.isin(["maxherding","probcover"])]
    wide=m.pivot(index=KEY+["parent"],columns="family",values="accuracy")
    assert len(wide)==84 and not wide.isna().any().any()
    rows=[]
    for (bank,parent),g in wide.groupby(["bank","parent"]):
        rows.append([BANKS[bank],PARENTS[parent],summary(g.cross-g.regret),summary(g.cross-g.joint),summary(g.cross-g.rawjoint)])
    table(lines,["Dataset / features","Parent","vs regret alone","vs shared adjusted margin","vs shared margin"],rows)
    lines+=["## Limits of transfer","",
            "The ImageNet50 reference at 0.65 leaves 66% of images isolated. Choosing a radius by clean test 1NN introduces test selection bias, so those results are exploratory. Purity uses training geometry. Rows with a common radius reuse the same measurement. Released U-Herding starts with a different first batch than the two full-pool parents and retains its own adaptive bandwidth."]
    rows=[]
    rad=pd.read_csv(HERE/"radius_pairs.csv")
    for (origin,bank,r),g in rad[rad.condition.eq("clean")].groupby(["origin","bank","radius"]):
        if len(g) in [4,14] and (len(g)==14 or set(g.budget)==set(SCREEN)):
            rows.append([BANKS[bank],origin,f"{r:.2f}",summary(g.parent_pp),summary(g.best_three_pp)])
    table(lines,["Dataset / features","ProbCover radius rule","Radius","vs same radius","vs 3 with same radius"],rows)
    release=main[main.condition.eq("clean") & main.family.eq("cross") & main.parent.eq("released_uherding")]
    rows=[[BANKS[bank],summary(g.parent_pp),summary(g.best_three_pp)] for bank,g in release.groupby("bank") if len(g) in [4,14]]
    if rows:table(lines,["Shared regret in released U-Herding","vs released U-Herding","vs best of 3"],rows)
    comp=main[(main.condition=="clean") & main.family.isin(["blend","own","direct"])]
    rows=[]
    for (bank,f,p),g in comp.groupby(["bank","family","parent"]):
        if not set(SCREEN)<=set(g.budget):continue
        if len(g)!=14:g=g[g.budget.isin(SCREEN)]
        name={"own":"Own regret","direct":"Direct uncertainty","blend":"Uncertainty when coverage is unshared"}[f]
        rows.append([BANKS[bank],PARENTS[p],name,summary(g.parent_pp),summary(g.best_three_pp),summary(g.best_eight_pp)])
    if rows:
        lines+=["## Giving a vote to isolated targets","",
                "When a full curve is pending, use the four prespecified budgets. Released U-Herding can beat the other three at the initial 100 labels before the weight has any effect. Use the matched parent column to isolate the contribution of the weight."]
        table(lines,["Dataset / features","Parent","Weight","vs parent","vs best of 3","vs best of 8"],rows)
    rule_results(lines)
    comparisons(main,lines)
    lines+=["## Classifier sensitivity on the same clean orders","",
            "Refit all arms together at 100, 300, 700 and 1,100 labels. A row requires all three evaluation seeds. Count a win at each budget after averaging paired changes across the seeds. These repeats hold the selected images fixed."]
    fresh=pd.read_csv(HERE/"fresh_pairs.csv")
    rows=[]
    for (bank,parent),g in fresh[(fresh.condition=="clean") & fresh.method.str.startswith("cross")].groupby(["bank","parent"]):
        if len(g)!=12:continue
        byseed=g.groupby("eval_seed").parent_pp.mean()
        rows.append([BANKS[bank],PARENTS[parent],summary(g.groupby("budget").parent_pp.mean()),*[f"{y:+.2f}" for y in byseed]])
    if rows:table(lines,["Dataset / features","Parent","vs parent","Seed 0","Seed 1","Seed 2"],rows)
    raw=pd.read_csv(HERE/"fresh_scores.csv")
    pilot=raw[(raw.eval_seed==0)&raw.condition.eq("clean")]
    diff=(pilot.mlp-pilot.archive_seed0).abs()
    lines+=[f"Over {len(pilot)} fresh seed-zero clean fits, the absolute difference from the archived accuracy averaged {diff.mean():.3f} pp and reached {diff.max():.2f} pp. Its cause is unresolved. Each fresh comparison uses contemporaneous controls.", ""]
    if (HERE/"replica_pairs.csv").exists():
        paired=pd.read_csv(HERE/"replica_pairs.csv")
        rows=[]
        for (bank,p),g in paired[paired.condition.eq("clean")].groupby(["bank","parent"]):
            per={s:summary(k.parent_pp) for s,k in g.groupby("seed")}
            rows.append([BANKS[bank],PARENTS[p],*[per.get(i,"—") for i in range(3)]])
        if rows:
            lines+=["## New acquisition runs","",
                    "Each cell compares the weighted selector with its own parent on four budgets. Seed zero uses the original labeled sets and a fresh matched evaluation. Subsequent seeds retrain both the acquisition head and the evaluation MLP, including a fresh full-pool U-Herding trajectory. The split and label vector stay fixed."]
            table(lines,["Dataset / features","Parent","Seed 0","Seed 1","Seed 2"],rows)
    if (HERE/"replica_means.csv").exists():
        z=pd.read_csv(HERE/"replica_means.csv")
        rows=[[BANKS[bank],PARENTS[parent],summary(g.parent_pp),summary(g.best_three_pp)]
              for (bank,parent),g in z[z.condition.eq("clean")].groupby(["bank","parent"]) if len(g)==4]
        if rows:
            lines+=["## Acquisition and evaluation both repeated","",
                    "Three paired seeds at four budgets. At each budget take the mean of the three paired differences, determining the strongest reference per seed first."]
            table(lines,["Dataset / features","Parent","vs parent","vs best of 3"],rows)
    lines+=["## Human annotations","",
            "CIFAR-100N uses the same official human fine labels for every seed and arm, with the full clean vector checked before indexing. Test labels stay clean. Only completed 14-budget curves are shown."]
    rows=[[BANKS[bank],PARENTS[p],summary(g.parent_pp),summary(g.best_three_pp)] for (bank,p),g in x[x.condition.eq("cifar100n")].groupby(["bank","parent"]) if len(g)==14]
    table(lines,["Dataset / features","Parent","vs parent","vs best of 3"],rows)
    lines+=["## Synthetic noise","",
            "A cell needs 100, 400, 800 and 1,400 labels. Each rate uses the same fixed noise vector across methods. Entries compare with the matched parent. A dash means the four-point check is incomplete."]
    rows=[]
    for (bank,p),g in x[x.condition.str.contains("sym")].groupby(["bank","parent"]):
        for f in ["sym","asym"]:
            vals=[]
            for rate in [20,30,40,50]:
                a=g[g.condition.eq(f+str(rate))&g.budget.isin(SCREEN)]
                vals.append(summary(a.parent_pp) if len(a)==4 else "—")
            if any(t!="—" for t in vals):rows.append([BANKS[bank],PARENTS[p],"Symmetric" if f=="sym" else "Asymmetric",*vals])
    table(lines,["Dataset / features","Parent","Noise","20%","30%","40%","50%"],rows)
    rows=[]
    for (bank,p,case),g in x[x.condition.str.startswith("sym")].groupby(["bank","parent","condition"]):
        if len(g)!=len(GRID):continue
        assert tuple(sorted(g.budget))==GRID
        rows.append([BANKS[bank],PARENTS[p],case[3:]+"%",summary(g.parent_pp),
                     summary(g[~g.budget.isin(SCREEN)].parent_pp),summary(g.best_three_pp),summary(g.best_eight_pp)])
    if rows:
        lines+=["## Completed symmetric curves","",
                "Compare the 14-budget result to the ten added budgets alone. All four rates were queued regardless of the initial differences. Omitted rows are incomplete."]
        table(lines,["Dataset / features","Parent","Rate","vs parent","Ten added vs parent","vs best of 3","vs best of 8"],rows)
    lines+=["[Protocol and hypotheses](PROTOCOL.md) · [All matched comparisons](paired.csv) · [Matched radius checks](radius_pairs.csv) · [Frozen rule and both parents](transfer_check.csv) · [Classifier refits](fresh_pairs.csv) · [Independent acquisition seeds](replica_pairs.csv)",""]
    (HERE/"RESULTS.md").write_text("\n".join(lines))


if __name__=="__main__":report()
