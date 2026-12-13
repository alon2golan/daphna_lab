"""Generate the final analysis from the very same records used by Streamlit."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
APP=HERE.parents[2]/"vast_herding_dashboard_20261120"
BANKS={"byol":"CIFAR-100 BYOL","simclr":"CIFAR-100 SimCLR","imagenet50":"ImageNet50 BYOL"}
RADIUS={"byol":.65,"simclr":.65,"imagenet50":.85}
PARENTS={"pc":"probcover","max":"maxherding"}
BASE={"probcover":"ProbCover","maxherding":"MaxHerding","uherding":"U-Herding full pool",
      "released_uherding":"U-Herding released"}
GRID=tuple(range(100,1401,100))
KEY=["bank","condition","seed","annotation_sha256","budget"]
GROUP=["bank","condition","method","parent","budget"]


def fmt(x):
    v=Decimal(f"{x:.9f}").quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
    return f"{v if v else abs(v):+.2f}"


def stat(x):
    assert x.notna().all() and len(x)>0
    return f"{x.round(6).gt(0).sum()}/{len(x)} ({fmt(x.mean())})"


def table(lines,headers,rows):
    def row(v):return "| "+" | ".join(map(str,v))+" |"
    lines+=["",row(headers),row(["---"]*len(headers))]
    for r in rows:
        assert len(r)==len(headers)
        lines.append(row(r))
    lines+=[""]


def paired(data):
    refs=data[data.method.isin(BASE)].pivot(index=KEY,columns="method",values="mlp")
    nn=data[data.method.isin(BASE)].pivot(index=KEY,columns="method",values="one_nn")
    assert refs.notna().all().all() and not refs.index.has_duplicates
    v=data[data.method.isin([f+"_"+p for p in PARENTS for f in ["cross","regret"]])].copy()
    d=v.merge(refs.reset_index(),on=KEY,validate="many_to_one")
    assert len(d)==len(v)
    for m in BASE:d["vs_"+m]=(d.mlp-d[m]).round(6)
    d["nn_gain"]=np.nan
    for p in PARENTS.values():
        mask=d.parent.eq(p)
        assert d.loc[mask,"vs_"+p].eq(d.loc[mask,"parent_pp"]).all()
        a=d[mask].set_index(KEY)
        d.loc[mask,"nn_gain"]=(a.one_nn.to_numpy()-nn.loc[a.index,p].to_numpy()).round(6)
    np.testing.assert_allclose(d.mlp-d[list(BASE)].max(axis=1),d.best_four_pp,atol=1.e-6)
    assert d[d.budget.eq(100)].parent_pp.eq(0).all()
    assert d.groupby(GROUP[:-1]+["seed"]).budget.apply(lambda t:tuple(sorted(t))==GRID).all()
    return d


def combine(d,family,seeds,condition,only_max=False):
    z=d[d.method.str.startswith(family+"_")&d.seed.isin(seeds)&d.condition.eq(condition)]
    if only_max:z=z[z.parent.eq("maxherding")]
    assert z.annotation_sha256.groupby(z.bank).nunique().eq(1).all()
    g=z.groupby(GROUP)
    assert g.seed.nunique().eq(len(seeds)).all()
    v=g[["mlp","parent_pp","best_four_pp","nn_gain","changed",*["vs_"+m for m in BASE]]].mean().reset_index()
    assert len(v)==(56 if condition=="cifar100n" else 84)//(2 if only_max else 1)
    return v


def cells(d):
    for b,title in BANKS.items():
        for p in PARENTS.values():
            g=d[d.bank.eq(b)&d.parent.eq(p)].sort_values("budget")
            if g.empty:continue
            assert tuple(g.budget)==GRID
            yield b,title,BASE[p],g


def passes(x,count):
    return int(x.round(6).gt(0).sum()>=count and x.mean()>=.5-1.e-8)


def render():
    raw=pd.read_csv(APP/"acquisition_review.csv")
    d=paired(raw)
    avg=combine(d,"cross",[1,2,3],"clean")
    check=combine(d,"cross",[3],"clean")
    human=combine(d,"cross",[1,2,3],"cifar100n")
    bounds=pd.read_csv(HERE/"validation_intervals.csv")
    assert len(bounds)==10 and bounds.seed.eq(3).all()
    clean_check=bounds[bounds.condition.eq("clean")]
    hits=[sum(passes(g.parent_pp,8) for _,_,_,g in cells(v)) for v in (check,avg)]
    claim=[sum(passes(g.best_four_pp,12) for _,_,_,g in cells(v)) for v in (check,avg)]
    qualified=[name for name in ("ProbCover","MaxHerding")
               if all(passes(g.best_four_pp,12) for v in (avg,check) for _,_,p,g in cells(v) if p==name)]
    verdict=(", ".join(qualified)+" met the four-reference threshold with replication." if qualified
             else "Neither fixed selector clears the requirement on all three banks with replication.")
    lines=["# Can one target weight improve two acquisition methods?",
      "",f"**Shared Prototype Regret wins {sum(avg.parent_pp.round(6)>0)}/84 clean comparisons with its own parent for {fmt(avg.parent_pp.mean())} percentage points on average.** There are {sum(avg.parent_pp.round(6)==0)} ties and {sum(avg.parent_pp.round(6)<0)} losses. Each comparison averages the paired differences for one dataset, encoder, selector and budget across training seeds 1–3. The pilot is excluded.",
      "",f"The [frozen check](VALIDATION.md) requires at least 8 wins in 14 budgets and a gain of at least 0.50 percentage points on every clean setup. Seed 3 clears {hits[0]}/6 comparisons. The mean of seeds 1–3 clears {hits[1]}/6.",
      "",f"**SOTA remains unproven.** Against the strongest of four methods at each budget and seed, {claim[0]}/6 comparisons clear 12 wins and 0.50 points on seed 3 and {claim[1]}/6 on the three-seed mean. {verdict} Radius tuning used pilot test accuracy and all runs reuse the same test images.",
      "", "## Clean labels with the original evaluation MLP",
      "", "Cells give strict wins / budgets (mean accuracy change in percentage points). The original classifier trains for 300 epochs on every labeled image in the current set. All curves start at 100 and end at 1,400 in steps of 100. The common first batch counts as a tie. The budgets share images and are correlated.",
      "", "Each row applies the same new weight to the named selector. The last column takes the best of the four individual references **before** averaging over seeds. This is a demanding comparison since a different reference can win each time."]
    table(lines,["Data and encoder","Selector with shared regret","Mean accuracy",*["vs "+s for s in BASE.values()],"vs best of four"],
      [[title,p,f"{g.mlp.mean():.2f}%",*[stat(g["vs_"+m]) for m in BASE],stat(g.best_four_pp)] for _,title,p,g in cells(avg)])
    lines+=["**Best clean result.** The ProbCover version clears the four-reference threshold on both CIFAR-100 encoders, winning 13 of 14 budgets on each. On ImageNet50 it improves the same-radius parent but loses to both forms of U-Herding on average. The most defensible finding is that a common target weight improves two established selectors across banks when using the original MLP."]
    lines+=["## What changes in the algorithm?", "",
      "1. Start with an empty labeled set and coverage $C_j=0$. ProbCover uses $K_{ij}=1$ inside its ball and zero outside. MaxHerding uses $K_{ij}=\\exp(-\\|z_i-z_j\\|^2)$ on normalized features. Keep the parent's first 100 selections with unit weights.",
      "2. At each later batch, fit the calibrated acquisition MLP on the labeled images to obtain class probabilities $p_j$. Form one center per observed class in the fixed, partially whitened feature space. Assign each of the 13 closest other training images to its nearest center. Their class fractions are $q_j$. No extra labels are requested.",
      "3. **Change only the target weight.** Set $R_j=\\max_c q_j(c)-p_j^\\top q_j$. This is how much more often a draw from the classifier would disagree with the local votes than always predicting their most common class. Let $S_j$ be the fraction of possible coverage improvements to $j$ that also improve a random neighbor at the same similarity level. Use $\\omega_j=S_j R_j$ instead of 1. The ablation below drops $S_j$.",
      "4. Freeze weights for the batch. Pick the available image $i$ maximizing $\\sum_j\\omega_j[K_{ij}-C_j]_+$, with $[x]_+=\\max(0,x)$. Update $C_j\\gets\\max(C_j,K_{ij})$ immediately after each pick. After 100 picks label the batch once, train the same evaluation MLP and repeat.",
      "", "Suppose 10 of 13 votes say cat and three say dog, while the classifier gives cat probability 0.3. Then $R=(10-10(0.3)-3(0.7))/13=0.377$. At $S=0.75$ the weight is 0.283. A ProbCover candidate helping two such targets scores 0.566, beating another helping three easy targets of weight 0.10. Unit weights choose the second candidate.",
      "", "**Cost.** The neighbor list and the feature-by-feature covariance can be cached per training bank. The new selector adds an acquisition MLP fit and prototype assignments before each of the 13 later batches. Sharing also requires intersecting the remaining coverage improvements with those of 13 neighbors. Dropping that calculation leaves the same regret score. No change to the annotation budget or evaluation classifier.",
      "", "With nonnegative weights fixed during a batch, coverage can only rise. Every marginal gain therefore stays fixed or decreases. This is the diminishing-returns property of the coverage objective. It gives no test accuracy guarantee. [Full formula and implementation](README.md) · [Scoring alternatives](VOTE_PROTOCOL.md).",
      "", "## Is the sharing calculation worth it?",
      "", "Seeds 1 and 2 only. The unshared version replaces $S_jR_j$ with $R_j$. A positive last cell favors keeping the factor. The thresholds were fixed separately in [the ablation plan](ABLATION.md)."]
    rows=[]
    for case in ("clean","cifar100n"):
        left=combine(d,"cross",[1,2],case)
        right=combine(d,"regret",[1,2],case)
        for (b,title,p,g),(b2,_,p2,h) in zip(cells(left),cells(right),strict=True):
            assert (b,p)==(b2,p2) and tuple(g.budget)==tuple(h.budget)
            diff=g.mlp.to_numpy()-h.mlp.to_numpy()
            rows.append([title,"Clean" if case=="clean" else "Human",p,stat(h.parent_pp),stat(g.parent_pp),
                         stat(h.best_four_pp),stat(pd.Series(diff))])
    table(lines,["Data and encoder","Labels","Parent","Regret vs parent","Shared vs parent","Regret vs best four","Shared vs regret"],rows)
    lines+=["The simpler regret score won 73/84 clean comparisons with its own parent for +0.95 points. Adding sharing to that score gave only +0.08 points overall. Its benefit depended on the encoder. It helped both selectors on SimCLR and hurt both on ImageNet50. This explains why the comparison with a unit weight alone is insufficient to justify the sharing calculation."]
    if (HERE/"followmax_observed.csv").exists():
        lines+=["## Exploratory repeat of plain prototype regret on MaxHerding", "",
              "The two earlier seeds favored the simpler method on ImageNet50. The third seed below was added **after seeing the reference scores**. It is separate from the frozen test above. All entries use the MLP unless marked 1NN. Both selectors still use their original first batch. A different method per dataset would need a selection rule tested on fresh data."]
        rows=[]
        for case in ("clean","cifar100n"):
            for seeds in ([3],[1,2,3]):
                v=combine(d,"regret",seeds,case,True)
                for _,title,p,g in cells(v):
                    assert p=="MaxHerding"
                    rows.append([title,"Clean" if case=="clean" else "Human","3" if seeds==[3] else "1–3",
                                  *[stat(g["vs_"+k]) for k in BASE],stat(g.best_four_pp),stat(g.nn_gain)])
        table(lines,["Data and encoder","Labels","Seeds",*["vs "+s for s in BASE.values()],"vs best four","1NN vs MaxHerding"],rows)
        simple=combine(d,"regret",[1,2,3],"clean",True)
        simple_human=combine(d,"regret",[1,2,3],"cifar100n",True)
        lines+=[f"Plain regret on MaxHerding gives **{stat(simple.parent_pp)}** over MaxHerding on clean data and {stat(simple_human.parent_pp)} on CIFAR-100N. On ImageNet50 its gain over released U-Herding went from +0.40 on seeds 1–2 to −0.11 on seed 3. The three-seed mean beats each fixed reference individually, yet loses 0.13 points to the strongest reference selected separately at each budget and seed. The unshared version is a useful simpler alternative. Its lead over U-Herding is too small and variable for a SOTA claim."]
    lines+=["## Do the same labels help a nearest-neighbor classifier?", "",
      "The first column counts images in the new set that are absent from the parent's equally sized set. A pure reordering counts as zero. The 1NN classifier uses the same exact labeled sets as the MLP, with cosine similarity and no fitted classifier. The split at 400 labels is exploratory. Seeds 1–3 are averaged."]
    table(lines,["Data and encoder","Parent","Different at 1,400","MLP 100–400","MLP 500–1,400","1NN all 14"],
          [[title,p,f"{g.changed.iloc[-1]:.1f}",stat(g.parent_pp.iloc[:4]),stat(g.parent_pp.iloc[4:]),stat(g.nn_gain)] for _,title,p,g in cells(avg)])
    later=avg.loc[avg.budget.ge(500),"parent_pp"]
    each=d[d.seed.isin([1,2,3])&d.budget.ge(500)&d.condition.eq("clean")&d.method.isin(["cross_max","cross_pc"])]
    assert len(later)==60 and len(each)==180
    lines+=[f"At 500–1,400 labels the clean MLP results against the respective parents are **{stat(later)}** on the three-seed mean. Counting individual seeds gives {stat(each.parent_pp)}. All four losses on the averaged full curves occur on ImageNet50 at 200–400 labels. The 1NN results differ sharply, particularly for MaxHerding on ImageNet50."]
    lines+=["## Confirmation on the third training seed", "",
      "Each paired bootstrap resamples whole test images 10,000 times, keeping each image's 14 budgets together. Intervals condition on the fitted models. They exclude variation from training, method selection and radius tuning. Seed 3 is a fresh training and acquisition seed on the original test set."]
    rows=[]
    for b,title,p,g in cells(check):
        h=clean_check[clean_check.bank.eq(b)&clean_check.method.eq(g.method.iloc[0])].iloc[0]
        assert abs(g.parent_pp.mean()-h.mean_pp)<1.e-6
        rows.append([title,p,stat(g.parent_pp),f"{fmt(h.low_pp)} to {fmt(h.high_pp)}",stat(g.best_four_pp)])
    table(lines,["Data and encoder","Parent","vs parent","95% interval vs parent (pp)","vs best of four"],rows)
    lines+=["## Synthetic noise", "",
      "Pilot seed 0 only. Each rate has one fixed annotation draw shared across methods. Each cell uses the original MLP. The last column compares against the best of four at every rate and budget. The four rates contribute equally. A single draw cannot establish robustness to noise."]
    rows=[]
    for family,name in [("sym","Symmetric"),("asym","Asymmetric")]:
        by_rate=[list(cells(combine(d,"cross",[0],family+str(r)))) for r in [20,30,40,50]]
        for items in zip(*by_rate,strict=True):
            b,title,p,_=items[0]
            assert all(a==b and u==p for a,_,u,_ in items)
            all_rates=pd.concat([v for _,_,_,v in items])
            rows.append([name,title,p,*[stat(v.parent_pp) for _,_,_,v in items],stat(all_rates.parent_pp),stat(all_rates.best_four_pp)])
    table(lines,["Noise","Data and encoder","Parent","20%","30%","40%","50%","vs parent","vs best of four"],rows)
    z=d[d.condition.str.startswith("sym")]
    lines+=["Across all three banks with 20–50% symmetric noise, the shared weight gives "+
            " and ".join(f"{stat(z[z.method.eq('cross_'+tag)].parent_pp)} against {BASE[m]}" for tag,m in PARENTS.items())+
            ". The MaxHerding result is the more promising noisy-label lead. Neither clears the strongest-reference criterion."]
    lines+=["### How do the noisy results compare with Netta's NPC?", "",
      "These are end-to-end pilot comparisons. The two [NPC controls](https://arxiv.org/abs/2504.04506) keep their own original classifiers and selection rules. Both run on the same annotation vector as the candidate. Only the comparisons with the direct parent isolate the target weight. The wide panel additionally includes TypiClust and alternative ProbCover radii."]
    npc=raw[raw.seed.eq(0)&raw.method.isin(["npc_original","weighted_npc_original"])].pivot(index=KEY,columns="method",values="mlp")
    noise=d[d.method.isin(["cross_max","cross_pc"])&d.seed.eq(0)&d.condition.str.startswith(("sym","asym"))]
    noise=noise.merge(npc.reset_index(),on=KEY,validate="many_to_one")
    assert len(noise)==672
    rows=[]
    for tag,name in [("sym","Symmetric"),("asym","Asymmetric")]:
        piece=noise[noise.condition.str.startswith(tag)]
        for bank,title in BANKS.items():
            for parent in PARENTS.values():
                g=piece[(piece.bank==bank)&(piece.parent==parent)]
                assert len(g)==56
                rows.append([name,title,BASE[parent],stat(g.mlp-g.npc_original),stat(g.mlp-g.weighted_npc_original),stat(g.wider_pp)])
    table(lines,["Noise","Data and encoder","Weighted selector","vs NPC","vs weighted NPC","vs wider panel"],rows)
    lines+=["## CIFAR-100N", "",
      "The fixed official human fine labels were checked against all 50,000 clean training labels before taking the eligible subset. All evaluations use the original clean test labels. Seeds 1–3 are averaged."]
    table(lines,["Data and encoder","Parent","MLP vs parent","MLP vs best of four","1NN vs parent"],
          [[title,p,stat(g.parent_pp),stat(g.best_four_pp),stat(g.nn_gain)] for _,title,p,g in cells(human)])
    test=pd.read_csv(HERE/"radius_repeats.csv")
    test=test[test.bank.eq("imagenet50")&test.method.eq("cross_pc")]
    assert len(test)==28 and test.groupby("budget").seed.nunique().eq(2).all()
    both=test.groupby("budget").vs_both.mean()
    trials=pd.read_csv(HERE/"vote_screen.csv")
    trials=trials[trials.trial]
    assert len(trials)==107 and trials.measured.isin([4,14]).all()
    lines+=["## Which other ideas survived on ImageNet50?","",
      f"The later screen covered {len(trials)} method, bank and label combinations at four budgets. Of those, {trials.measured.eq(14).sum()} were completed through all 14 budgets. The table shows selected clean ImageNet50 comparisons with complete pilot curves. A dash means that this variant did not have two complete repeats. The [full list](VOTE_RESULTS.md) includes the negative screens."]
    rows=[]
    for m,name in [("rest_release","Leader versus rest"),("either_release","Adjusted Gini"),
                   ("adjusted_release","Adjusted margin"),("adjusted_max","Adjusted margin"),
                   ("joint_pc","Shared adjusted margin"),("regret_pc","Prototype regret"),
                   ("regret_max","Prototype regret"),("crossfit_max","Separate classifier draws"),
                   ("meanrest_max","Pooled leader probability"),("conditional_max","Conditional regret"),
                   ("pairvote_max","Pair disagreement"),("miss_max","Margin and miss probability"),
                   ("brier_max","Brier regret"),("distinct_pc","Corrected Brier regret")]:
        g=raw[raw.bank.eq("imagenet50")&raw.condition.eq("clean")&raw.method.eq(m)]
        p=g[g.seed.eq(0)]
        r=g[g.seed.isin([1,2])]
        assert len(p)==14 and len(r) in (0,28)
        row=[name,BASE[p.parent.unique().item()],stat(p.parent_pp),stat(p.best_four_pp)]
        rows.append(row+([stat(r.groupby("budget")[k].mean()) for k in ("parent_pp","best_four_pp")] if len(r) else ["—","—"]))
    table(lines,["Weight","Parent","Pilot vs parent","Pilot vs best four","Seeds 1–2 vs parent","Seeds 1–2 vs best four"],rows)
    lines+=["## Reference checks","",
      "* [Radius audit](RADIUS_RESULTS.md) tested 12 radii per bank from 0.45 to 1.00. Of 36 orders, 31 reached 1,400 labels. Plain ProbCover selected 0.65 on CIFAR-100 BYOL and SimCLR and 0.85 on ImageNet50 BYOL using mean clean pilot test MLP accuracy. The same radius applies to both arms at every budget and noise level. ImageNet50 at 0.90 was only 0.04 points behind. This tuning makes the comparison exploratory.",
      f"* On ImageNet50, giving plain ProbCover the better result of 0.85 and 0.90 at each budget and seed reduces the advantage of the fixed shared version at 0.85 to {stat(both)} over seeds 1–2. This is a sensitivity check. It lets the reference use test results to switch radius. On pilot CIFAR-100 BYOL, changing both arms from 0.65 to 0.60 changed the shared advantage from +0.68 to −0.10 points.",
      "* [All complete curves and failed screens](VOTE_RESULTS.md) cover adjusted margin, Gini variants, leader versus rest, conditional and pair disagreement, ensemble scores and Brier regret. [Earlier transfer study](RESULTS.md) includes single-seed Barlow Twins and MoCo results with a fixed radius, outside this tuned-radius panel. [Earlier DAEM comparisons](../published_2026_controls_20261212/RESULTS.md) start with a random set of 500 labels and lack matched MLP scores on these three feature banks.",
      "* [ProbCover](https://arxiv.org/abs/2205.11320), [MaxHerding](https://arxiv.org/abs/2407.12212) and [U-Herding](https://arxiv.org/abs/2412.20644) supply the acquisition references. Comparing a model to its neighbors has precedents such as [Contrastive Active Learning](https://aclanthology.org/2021.emnlp-main.51/). The hypothesis tested here is the specific local vote regret as a coverage weight, with or without the shared fraction. Novelty has not been established.",
      "", "## Inspect the evidence","",
      "In [Acquisition results · 13.12](http://127.0.0.1:18510/acquisition-results), start with Summary. Choose Mean of seeds 1–2 to see the ablation and Pilot to see synthetic noise. Accuracy vs. MaxHerding sets MaxHerding at zero. Pseudocode gives all selection steps.",
      "", "[Seed and budget differences](research_pairs.csv) · [Selection and 1NN audit](selection_audit.csv) · [Confidence intervals](validation_intervals.csv) · [All plotted observations](../../../vast_herding_dashboard_20261120/acquisition_review.csv) · [Reproduction steps](README.md#reproduce-the-analysis)",""]
    d.sort_values(KEY+["method"]).to_csv(HERE/"research_pairs.csv",index=False,float_format="%.6f")
    (HERE/"RESEARCH_REVIEW.md").write_text("\n".join(lines))
    print(lines[2],lines[4],lines[6],sep="\n")


if __name__=="__main__":render()
