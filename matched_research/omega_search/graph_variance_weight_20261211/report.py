"""Offline pairing and coverage reports. Unavailable scores stay unavailable."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parent
BANKS = ("byol","simclr","imagenet50")
CASES = ("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")
ARMS = ("spectral_max","spectral_pc","spectral_direct")
CORE = ("maxherding","uherding","probcover")
PAPER = (*CORE,"released_uherding","pc_calibrated","typiclust")
ALSO = ("npc_all_labels","weighted_npc_all_labels","npc_original","weighted_npc_original")
PAST = ("additive_maxherding","additive_probcover","base_js","risk_only")
BUDGETS = tuple(range(100,1401,100))
FOUR = (100,400,800,1400)
KEY = ["bank","condition","budget","seed","annotation_sha256"]
CONTRAST = ["bank","candidate","reference","comparison","metric","condition","sample","seed"]
PAIR_COLS = [*CONTRAST,"budget","annotation_sha256","candidate_accuracy","reference_accuracy","winning_reference","delta_pp"]
SUMMARY_COLS = [*CONTRAST,"scope","budgets","wins","ties","mean_pp","passed"]
METRICS = ("mlp","one_nn")


def load_scores(root=ROOT,lab=LAB):
    archive = pd.read_csv(root/"archive_native.csv")
    assert archive[KEY+["method"]].drop_duplicates().shape[0]==len(archive)
    tables=[archive]
    old=pd.read_csv(lab/"results/accuracy.csv")
    pc=pd.read_csv(lab/"all_label/probcover_native.csv")
    controls={ "bootstrap":"additive_maxherding","js":"base_js","risk_only":"risk_only"}
    for source,mapping,anchor in [(old,controls,"maxherding"),(pc,{"additive_probcover":"additive_probcover"},"probcover")]:
        source=source[source.seed.eq(0) & source.budget.isin(BUDGETS)].assign(bank="byol")
        earlier=source[source.method.eq(anchor)].set_index(KEY)
        exact=archive[archive.bank.eq("byol")&archive.method.eq(anchor)].set_index(KEY).loc[earlier.index]
        assert len(earlier)==140 and earlier.membership_key.equals(exact.membership_key)
        for metric in METRICS:np.testing.assert_allclose(earlier[metric],exact[metric],atol=1e-5,rtol=0)
        context=source[source.method.isin(mapping)].copy()
        context["method"]=context.method.map(mapping)
        assert context.groupby("method").size().eq(140).all()
        tables.append(context)
    for bank in BANKS:
        base=lab/f"prototype_transfer_20261211/{bank}/accuracy.csv"
        evidence=pd.read_csv(base)
        for m in ("npc_original","weighted_npc_original"):
            d=evidence[KEY+[m]].rename(columns={m:"mlp"}).assign(method=m)
            if m=="npc_original":d["one_nn"]=evidence.one_nn_kept
            tables.append(d)
        existing=lab/f"consensus_probcover_20261211/{bank}/nearest.csv"
        ref=pd.read_csv(existing)
        tables.append(ref[ref.method.eq("pc_calibrated")][KEY+["method","one_nn"]])
        if bank=="imagenet50":
            # Radius calibration and fixed radius produced identical archived selected IDs,
            # verified by order hash on all existing draws of this label-free policy.
            proof=json.loads((lab/"prototype_maxherding_20261211/confirmation/2026121201/imagenet50/manifest.json").read_text())
            assert proof["orders"]["pc_calibrated"]==proof["orders"]["probcover"]
            tables.append(archive[archive.bank.eq(bank)&archive.method.eq("probcover")].assign(method="pc_calibrated"))
        folder=root/bank
        for f in [folder/"reference_nn.csv",folder/"candidate_nn.csv",folder/"npc_native.csv",*sorted((folder/"native").glob("*.csv"))]:
            if f.is_file():
                d=pd.read_csv(f);assert set(d.bank)=={bank};tables.append(d)
    released=root/"released_controls/accuracy.csv"
    if released.exists():tables.append(pd.read_csv(released))
    all_rows=pd.concat(tables,ignore_index=True)
    base_hash=archive[["bank","condition","seed","annotation_sha256"]].drop_duplicates()
    assert not base_hash.duplicated(["bank","condition","seed"]).any()
    certified=all_rows.merge(base_hash,how="left",on=["bank","condition","seed"],suffixes=("","_pinned"),validate="many_to_one")
    assert certified.annotation_sha256.eq(certified.annotation_sha256_pinned).all()
    assert all_rows.seed.eq(0).all() and set(all_rows.budget)<=set(BUDGETS)
    group=all_rows.groupby(KEY+["method"],sort=True)
    for metric,tol in [("mlp",.00001),("one_nn",.040001)]:
        diff=group[metric].max()-group[metric].min()
        if diff.gt(tol).any():raise ValueError(f"Conflicting matched {metric} sources: {diff[diff.gt(tol)]}")
    if group.membership_key.nunique().gt(1).any():raise ValueError("A method/budget has conflicting purchase hashes")
    cols=["method",*KEY,"membership_key",*METRICS]
    out=group[[*METRICS,"membership_key"]].first().reset_index()[cols]
    for m in METRICS:assert out[m].dropna().between(0,100).all()
    return out


def contrast_kind(candidate,ref):
    if ref in ("core_max_u_pc","strongest_paper","expanded_with_direct"):return "strongest_same_classifier"
    if ref in ("npc_original","weighted_npc_original"):return "npc_pipeline_context"
    if ref in PAST:return "previous_acquisition_context"
    if ref=="spectral_direct":return "direct_design_ablation"
    if (candidate,ref) in (("spectral_max","maxherding"),("spectral_pc","probcover")):return "matched_parent"
    return "same_classifier"


def pair(scores):
    blocks=[]
    for metric in METRICS:
        table=scores.pivot(index=KEY,columns="method",values=metric)
        for candidate in ARMS:
            if candidate not in table:continue
            candidate_scores=table[candidate].dropna()
            if candidate_scores.empty:continue
            for ref in [*PAPER,*ALSO,*PAST,"spectral_direct","core_max_u_pc","strongest_paper","expanded_with_direct"]:
                if ref==candidate or (candidate=="spectral_direct" and ref=="expanded_with_direct"):continue
                names={"core_max_u_pc":CORE,"strongest_paper":PAPER,"expanded_with_direct":(*PAPER,"spectral_direct")}.get(ref,(ref,))
                if not set(names)<=set(table):continue
                opts=table.loc[candidate_scores.index,list(names)].dropna()
                if opts.empty:continue
                best=opts.max(axis=1)
                a=candidate_scores.loc[best.index]
                d=pd.DataFrame(dict(candidate_accuracy=a,reference_accuracy=best,winning_reference=opts.idxmax(axis=1),delta_pp=(a-best).round(6))).reset_index()
                blocks.append(d.assign(candidate=candidate,reference=ref,metric=metric,sample="official_test",comparison=contrast_kind(candidate,ref)))
    return pd.concat(blocks,ignore_index=True)[PAIR_COLS] if blocks else pd.DataFrame(columns=PAIR_COLS)


def summarize(paired):
    if paired.empty:return pd.DataFrame(columns=SUMMARY_COLS)
    blocks=[]
    for name,budgets,required in [("native_four",FOUR,3),("100_1400",BUDGETS,12)]:
        d=paired[paired.budget.isin(budgets)]
        if name=="native_four":d=d[d.metric.eq("mlp")]
        s=d.groupby(CONTRAST).delta_pp.agg(budgets="size",wins=lambda a:a.gt(0).sum(),ties=lambda a:a.eq(0).sum(),mean_pp="mean").reset_index()
        s["scope"]=name;s["passed"]=pd.array([pd.NA]*len(s),dtype="boolean")
        complete=s.budgets.eq(len(budgets));s.loc[complete,"passed"]=s.loc[complete,"wins"].ge(required)&s.loc[complete,"mean_pp"].round(6).ge(.5)
        blocks.append(s)
    return pd.concat(blocks,ignore_index=True)[SUMMARY_COLS]


def coverage(scores):
    out=[]
    for bank in BANKS:
        cs=CASES if bank!="imagenet50" else CASES[:-1]
        for c in cs:
            for m in (*ARMS,*PAPER,*ALSO,*PAST):
                g=scores[scores.bank.eq(bank)&scores.condition.eq(c)&scores.method.eq(m)]
                for metric in METRICS:
                    where=sorted(g.loc[g[metric].notna(),"budget"])
                    out.append(dict(bank=bank,condition=c,method=m,metric=metric,expected_budgets=14,available_budgets=len(where),
                        screen_budgets=len(set(where)&set(FOUR)),available=" ".join(map(str,where)),
                        status="complete" if len(where)==14 else "partial" if where else "unmeasured"))
    return pd.DataFrame(out)


def promoted(summary):
    groups=[]
    screen=summary[summary.metric.eq("mlp")&summary.reference.eq("core_max_u_pc")&summary.scope.eq("native_four")]
    for (bank,arm),d in screen.groupby(["bank","candidate"]):
        passed=set(d.loc[d.passed.eq(True),"condition"])
        regimes=[]
        if "clean" in passed:regimes.append("clean")
        for family in ("sym","asym"):
            if len({c for c in passed if c.startswith(family)})>=3:regimes.append(family)
        for cond in regimes:groups.append(dict(bank=bank,candidate=arm,regime=cond))
    return pd.DataFrame(groups,columns=["bank","candidate","regime"])


def promotion_plan(summary, decisions):
    """Plan each applicable follow-up once, after the bank's full four-budget screen."""
    plan = []
    data = summary[(summary.reference=="core_max_u_pc") & (summary.metric=="mlp") & (summary.scope=="native_four")]
    for bank in BANKS:
        valid_cases=list(CASES if bank!="imagenet50" else CASES[:-1])
        bank_grid=data[data.bank.eq(bank)]
        if len(bank_grid)!=len(valid_cases)*len(ARMS) or not bank_grid.budgets.eq(4).all():
            continue
        required={arm:set() for arm in ARMS}
        for row in decisions[decisions.bank.eq(bank)].itertuples():
            selected={"clean"} if row.regime=="clean" else {c for c in valid_cases if c.startswith(row.regime)}
            if bank!="imagenet50":selected.add("cifar100n")
            required[row.candidate].update(selected)
            required["spectral_direct"].update(selected)
        for arm,selected in required.items():
            if selected:
                ix=[i for i,c in enumerate(valid_cases) if c in selected]
                plan.append(dict(bank=bank,candidate=arm,conditions=" ".join(valid_cases[i] for i in ix),
                    array_indices=",".join(map(str,ix)),scope="promoted"))
    return pd.DataFrame(plan,columns=["bank","candidate","conditions","array_indices","scope"])


def run():
    scores=load_scores()
    pairs=pair(scores);summary=summarize(pairs);available=coverage(scores);advance=promoted(summary)
    assert not pairs.duplicated(["bank","candidate","reference","metric","condition","budget","seed","annotation_sha256"]).any()
    for name,d in [("accuracy",scores),("paired",pairs),("summary",summary),("availability",available),("promotion",advance),("promotion_jobs",promotion_plan(summary,advance))]:
        d.to_csv(ROOT/f"{name}.csv",index=False,float_format="%.6f")
    lines=["# Paired graph-variance acquisition results","","The scorecard uses the original 300-epoch MLP and a separate raw cosine 1NN. Core comparisons take the highest score of raw MaxHerding, full-pool U-Herding and fixed ProbCover separately at each budget. A complete expanded comparison additionally requires the released U-Herding, calibrated ProbCover, TypiClust and the direct design arm. The original NPC and Weighted NPC filtered classifiers are individual end-to-end comparisons. CIFAR BYOL also has individual matched comparisons against the earlier additive herding, additive ProbCover, base JS and risk-only acquisitions.",""]
    count=scores[scores.method.isin(ARMS)][list(METRICS)].count()
    lines.append(f"Verified candidate scores currently present: {count.mlp} native MLP and {count.one_nn} raw 1NN. The archive covers both CIFAR-100 feature banks and ImageNet50. CIFAR-100N has its own row per bank, paired on the official fixed labels.")
    if pairs.empty:lines.extend(["","No candidate checkpoint is available for comparison. Accuracy gains and promotion decisions remain unmeasured."])
    if not pairs.empty:
        numeric=summary[(summary.reference=="core_max_u_pc")&(summary.metric=="mlp")&(summary.scope=="native_four")&summary.passed.notna()]
        lines.extend(["","## How often did the weight help?","",
            "Counts below give conditions meeting the stated win and mean-gain thresholds out of all conditions with a complete comparison. Means give equal weight to each checkpoint and each completed condition.","",
            "| Candidate | Original parent, native | Core, native | Six paper policies, native | Core, 1NN |",
            "|---|---:|---:|---:|---:|"])
        complete=summary[summary.passed.notna()]
        def aggregate(arm,reference,metric,scope):
            values=complete[(complete.candidate==arm)&(complete.reference==reference)&(complete.metric==metric)&(complete.scope==scope)]
            if values.empty:return "—"
            return f"{int(values.passed.sum())}/{len(values)} ({values.mean_pp.mean():+.2f} pp)"
        for arm in ARMS:
            parent={"spectral_max":"maxherding","spectral_pc":"probcover"}.get(arm)
            row=[arm,aggregate(arm,parent,"mlp","native_four"),aggregate(arm,"core_max_u_pc","mlp","native_four"),
                aggregate(arm,"strongest_paper","mlp","native_four"),aggregate(arm,"core_max_u_pc","one_nn","100_1400")]
            lines.append("| "+" | ".join(row)+" |")
        lines+=["","### Previous additive weights on CIFAR-100 BYOL","",
            "| Candidate versus its earlier additive version | Native settings passing threshold | Mean native gain | Native strict wins |",
            "|---|---:|---:|---:|"]
        for arm,parent in (("spectral_max","additive_maxherding"),("spectral_pc","additive_probcover")):
            group=complete[(complete.bank=="byol")&(complete.candidate==arm)&(complete.reference==parent)&
                (complete.metric=="mlp")&(complete.scope=="native_four")]
            if not group.empty:
                lines.append(f"| {arm} | {int(group.passed.sum())}/{len(group)} | {group.mean_pp.mean():+.2f} pp | {int(group.wins.sum())}/{int(group.budgets.sum())} |")
        lines.extend(["","## Four native checkpoints by condition","",
            "Each entry is mean accuracy gain in percentage points against the strongest core reference at that budget, followed by strict wins out of four. Blank scopes are awaiting a complete four-budget pair.","",
            "| Bank | Candidate | Clean | Symmetric 20 / 30 / 40 / 50% | Asymmetric 20 / 30 / 40 / 50% | CIFAR-100N |",
            "|---|---|---:|---|---|---:|"])
        for (bank,arm),g in numeric.groupby(["bank","candidate"]):
            g=g.set_index("condition")
            def fmt(c):
                if c not in g.index:return "—"
                row=g.loc[c];return f"{row.mean_pp:+.2f} ({int(row.wins)}/4)"
            lines.append("| "+" | ".join([bank,arm,fmt("clean")," / ".join(fmt("sym"+str(k)) for k in (20,30,40,50)),
                " / ".join(fmt("asym"+str(k)) for k in (20,30,40,50)),fmt("cifar100n")])+" |")
        lines+=["","## Predefined expansions",""]
        if advance.empty:lines.append("No completed native scope has triggered an expansion.")
        else:
            for row in advance.itertuples():lines.append(f"- {row.bank}, {row.candidate}, {row.regime}.")
        lines+=["","Pointwise controls and every method's individual curve are available in paired.csv. The stronger published-panel result requires every paper control. The direct design comparison additionally requires the independently evaluated spectral-only order."]
    lines.extend(["","## Core reference coverage","",
        "| Bank | Conditions | Native reference cells | Raw 1NN reference cells |","|---|---:|---:|---:|"])
    for bank,g in available[available.method.isin(CORE)].groupby("bank"):
        counts=g.groupby("metric").available_budgets.sum()
        lines.append(f"| {bank} | {g.condition.nunique()} | {counts.mlp} | {counts.one_nn} |")
    lines+=["","The pointwise pairs require matching bank, budget, training seed and full annotation hash. The full coverage CSV enumerates all measured and missing checkpoints by arm, reference and metric. Native and 1NN rows use separate gates. The primary four-budget gate is three strict wins and at least +0.50 percentage points. Budgets 100 to 1,400 use a separate fourteen-point summary. No missing checkpoint contributes a loss or a win."]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":run()
