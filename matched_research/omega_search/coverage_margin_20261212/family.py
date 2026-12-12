"""Report fixed curves and their ablations, separating screened and additional budgets."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
LIB = HERE.parent
sys.path.insert(0,str(LIB))
from paired_acquisition_scores import CORE, PAPERS, KEY, write

STUDIES = ["prototype_regret","chance_margin","coverage_margin","spectral_start","co_coverage"]
SCREEN = [100,400,800,1400]
BANKS = {"byol":"CIFAR-100 BYOL","simclr":"CIFAR-100 SimCLR","imagenet50":"ImageNet50 BYOL"}
FEATURED = [("byol","regret_pc"),("simclr","joint_pc"),("imagenet50","chance_margin"),
            ("imagenet50","released_chance")]
DIRECT = {"regret_pc":"total_pc","joint_pc":"shared_pc","chance_margin":"pair_margin",
          "released_chance":"paired_margin"}
NAMES = {"regret_pc":"ProbCover × prototype regret", "joint_pc":"ProbCover × shared adjusted margin",
         "chance_margin":"Full-pool U-Herding × adjusted margin",
         "released_chance":"Released U-Herding × adjusted margin"}


def combined():
    tables = []
    for study in STUDIES:
        f = LIB/(study+"_20261212")/"paired.csv"
        if not f.is_file():
            continue
        rows = pd.read_csv(f)
        # The follow-up imports the exact joint_pc curve for a new ablation.
        if study=="co_coverage":
            rows = rows[(rows.candidate!="joint_pc")|(rows.reference=="rawjoint_pc")]
        tables.append(rows.assign(study=study))
    rows = pd.concat(tables,ignore_index=True)
    key = KEY+["metric","candidate"]
    assert not rows.duplicated(key+["reference"]).any()
    assert rows.groupby(key).candidate_accuracy.nunique().max()==1
    np.testing.assert_allclose(rows.delta_pp,rows.candidate_accuracy-rows.reference_accuracy,atol=1e-5,rtol=0)
    assert rows.seed.eq(0).all()
    for label,panel in [("best_three",CORE),("best_eight",PAPERS)]:
        s = rows.loc[rows.reference.isin(panel)].pivot(index=key,columns="reference",values="reference_accuracy").dropna()
        check = rows.loc[rows.reference.eq(label)].set_index(key)
        assert len(check) == len(s)
        np.testing.assert_allclose(check.reference_accuracy,s.max(axis=1).reindex(check.index),atol=1e-5)
    return rows


def analyze():
    rows = combined()
    tested=rows.budget.isin(SCREEN)
    tracks=[]
    for step,subset,n in [("all",rows,14),("screen",rows[tested],4),("additional",rows[~tested],10),
                          ("after_first",rows[rows.budget>100],13)]:
        agg=subset.groupby(["bank","condition","candidate","metric","reference"]).delta_pp.agg(
            measured="size",wins=lambda x:(x>0).sum(),ties=lambda x:(x==0).sum(),mean_pp="mean",minimum_pp="min").reset_index()
        assert agg.measured.le(n).all()
        tracks.append(agg.assign(scope=step,required=n,complete=agg.measured.eq(n)))
    stat=pd.concat(tracks,ignore_index=True)
    write(stat,HERE/"family.csv")
    current=stat[stat.scope.eq("all") & stat.metric.eq("mlp") & stat.reference.eq("best_three")].copy()
    current["pass_full"]=current.complete & current.wins.ge(12) & current.mean_pp.ge(.50)
    write(current,HERE/"current.csv")
    lines=["# Clean acquisition results with the original classifier","",
           "Exploratory results on one seed. These arms were picked after looking at the four screening budgets. Each row uses the same weight along the entire curve. Different rows are different methods. No switch between weights is counted as a single win.","",
           "Entries give strict wins / measured budgets and the mean gain in percentage points. Ties count in the denominator. The main three are MaxHerding, full-pool classifier U-Herding and ProbCover. The wider eight add released U-Herding, purity-calibrated ProbCover, TypiClust, NPC and Weighted NPC. The strongest reference is recomputed at each budget. The ten additional budgets omit the original screening points of 100, 400, 800 and 1,400. They use the same nested selections and test images, so they cannot establish replication.","",
           "| Bank | Weight | MLP vs three | MLP vs eight | Ten additional vs three | MLP vs ablation | 1NN vs three |",
           "|---|---|---:|---:|---:|---:|---:|"]
    keep=[]
    for bank,arm in FEATURED:
        g=stat[(stat.bank==bank)&(stat.candidate==arm)&(stat.condition=="clean")]
        def result(ref,metric="mlp",scope="all"):
            s=g[(g.reference==ref)&(g.metric==metric)&(g.scope==scope)]
            if not len(s): return "pending"
            x=s.iloc[0]
            return f"{x.wins}/{x.measured}, {x.mean_pp:+.2f}"
        lines.append(f"| {BANKS[bank]} | {NAMES[arm]} | {result('best_three')} | {result('best_eight')} | "
                     f"{result('best_three',scope='additional')} | {DIRECT[arm]} {result(DIRECT[arm])} | {result('best_three','one_nn')} |")
        keep.append(rows[(rows.bank==bank)&(rows.candidate==arm)&
                         rows.reference.isin(["best_three","best_eight",DIRECT[arm]])])
    write(pd.concat(keep,ignore_index=True),HERE/"leads.csv")
    lines+=["","The ablations are total disagreement without subtracting irreducible error, shared coverage without uncertainty, top-two uncertainty without background removal, and the released unmodified margin replay. The first 100 are identical to each original parent. All arms retain every labeled image. Local prototypes in the first row affect selection only.",
            "","[All arms, heads and ablations](family.csv) · [Synthetic rates and human CIFAR-100N kept separate](current.csv) · [Per-budget paired scores](leads.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[8:12]))


if __name__=="__main__":
    analyze()
