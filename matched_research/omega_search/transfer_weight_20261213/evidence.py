"""Generate a coverage audit of complete curves, frozen transfer and four-point checks."""
import json
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
import numpy as np

from report import HERE, LIB, KEY, GRID, SCREEN, write

BANKS={"byol":"CIFAR-100 BYOL","simclr":"CIFAR-100 SimCLR","imagenet50":"ImageNet50 BYOL",
       "barlow":"CIFAR-100 Barlow Twins","moco":"CIFAR-100 MoCo v2+"}
PARENTS={"probcover":"ProbCover","maxherding":"MaxHerding","released_uherding":"Released U-Herding"}
NAMES={"cross":"Shared Prototype Regret","rawjoint":"Shared margin","joint":"Shared adjusted margin","regret":"Prototype Regret"}


def summary(x):
    v=x.dropna().round(6)
    if v.empty:return "—"
    mean=Decimal(f"{v.mean():.9f}").quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
    return f"{v.gt(0).sum()}/{len(v)} ({mean:+.2f})"


def table(lines,columns,body):
    lines.extend(["","| "+" | ".join(columns)+" |","|"+"---|"*len(columns)])
    lines.extend("| "+" | ".join(map(str,r))+" |" for r in body)
    lines.append("")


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


def report():
    main=pd.read_csv(HERE/"paired.csv").query("metric=='mlp'")
    x=transfer(main)
    clean=x[x.condition.eq("clean")]
    lines=["# Does the same weight help each selector?", "",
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
    release=main[main.condition.eq("clean") & main.method.eq("cross_release")]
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
