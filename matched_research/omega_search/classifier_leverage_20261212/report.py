"""Pair exact native/cosine outcomes against contemporaneous and fixed eight-method controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
BANKS=("imagenet50","simclr")
METHODS=("hidden_margin","paired_margin","hidden_only","raw_margin")
CORE=["maxherding","uherding","probcover"]
EIGHT=[*CORE,"released_uherding","pc_calibrated","typiclust","npc_original","weighted_npc_original"]
KEY=["bank","condition","budget","seed","annotation_sha256"]
RATES=[20,30,40,50]
REGIMES={"Clean":["clean"],"Symmetric 20–50%":[f"sym{r}" for r in RATES],
         "Asymmetric 20–50%":[f"asym{r}" for r in RATES],"CIFAR-100N":["cifar100n"]}


def membership(rows,known):
    h=hashlib.sha256()
    for values in (rows,known):
        a=np.ascontiguousarray(values,dtype=np.int64)
        h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def audit_orders(mine):
    proofs=[]
    for (bank,case,method),measurements in mine.groupby(["bank","condition","method"]):
        folder=ROOT/bank
        with np.load(folder/"evaluation/orders"/case/f"{method}.npz") as data:
            indices,rows,known=(data[k] for k in ("local","rows","known"))
        assert len(known)==len(np.unique(indices))==len(np.unique(rows))==1400
        assert indices.min()>=0 and indices.max()<(57847 if bank=="imagenet50" else 45000)
        with np.load(folder/"cold.npz") as data:np.testing.assert_array_equal(indices[:100],data["q"])
        for budget,scored in measurements.groupby("budget"):
            assert scored.membership_key.eq(membership(rows[:budget],known[:budget])).all()
        cert=folder/"certificates"/f"{case}_{method}.json"
        if not cert.exists():continue
        trace=json.loads(cert.read_text())
        assert trace["local_order_sha256"]==hashlib.sha256(np.ascontiguousarray(indices).tobytes()).hexdigest()
        assert measurements.annotation_sha256.eq(trace["annotation_sha256"]).all()
        path=trace["rounds"]
        assert len(path)==14 and [r["input"] for r in path]==list(range(0,1400,100))
        proofs.append(dict(bank=bank,condition=case,method=method,verified_rounds=len(path),
            ordered_batches_equal_to_archive=sum(r["ordered_match_to_archive"] for r in path),
            whole_order_equal_to_archive=trace["full_archived_order_equal"],
            archived_model_reuses=sum(r["archived_classifier"] for r in path),
            fallbacks=sum(r.get("fallback",False) for r in path),native_and_1nn_memberships_checked=len(measurements)))
    if proofs:pd.DataFrame(proofs).to_csv(ROOT/"order_audit.csv",index=False)


def read():
    paper=pd.read_csv(ROOT.parent/"graph_variance_weight_20261211/accuracy.csv")
    paper=paper[paper.bank.isin(BANKS)&paper.method.isin(EIGHT)]
    assert not paper.duplicated(KEY+["method"]).any()
    assert paper.seed.eq(0).all()
    ref=paper.melt(id_vars=KEY+["method"],value_vars=["mlp","one_nn"],var_name="metric",value_name="accuracy").dropna()
    measured=[]
    for bank in BANKS:
        for subfolder,metric in (("native","mlp"),("nearest","one_nn")):
            for p in sorted((ROOT/bank/subfolder).glob("*.csv")):
                x=pd.read_csv(p)
                assert x.method.nunique()==1 and x.method.iat[0] in METHODS
                assert x.seed.eq(0).all() and x.bank.eq(bank).all() and x.test_count.eq(2500 if bank=="imagenet50" else 10000).all()
                assert x[metric].between(0,100).all()
                x=x[KEY+["method","membership_key",metric]].rename(columns={metric:"accuracy"})
                x["metric"]=metric
                measured.append(x)
    if not measured:return ref,pd.DataFrame()
    mine=pd.concat(measured,ignore_index=True)
    assert not mine.duplicated(KEY+["method","metric"]).any()
    memberships=mine.pivot_table(index=KEY+["method"],values="membership_key",aggfunc="nunique")
    assert memberships.membership_key.eq(1).all()
    for _,group in mine.groupby(KEY+["method","metric"]):
        assert len(group)==1
    assert len(mine.merge(ref[ref.method.eq("released_uherding")][KEY+["metric"]],on=KEY+["metric"],validate="many_to_one"))==len(mine)
    return ref,mine


def calculate(paper,mine):
    if mine.empty:return pd.DataFrame()
    cells=pd.concat([paper,mine],ignore_index=True).pivot(index=KEY+["metric"],columns="method",values="accuracy")
    contrasts=[]
    for method in METHODS:
        if method not in cells:continue
        controls={n:[n] for n in EIGHT}
        controls["best_core"]=CORE
        controls["best_eight"]=EIGHT
        if method=="hidden_margin":
            controls.update({n:[n] for n in ("paired_margin","hidden_only","raw_margin")})
        for name,refs in controls.items():
            if not all(r in cells for r in refs):continue
            x=cells[[method,*refs]].dropna()
            if x.empty:continue
            strongest=x[refs].max(axis=1)
            contrasts.append(pd.DataFrame(dict(method=method,reference=name,candidate_accuracy=x[method],
                reference_accuracy=strongest,winning_reference=x[refs].idxmax(axis=1),
                delta_pp=(x[method]-strongest).round(6))).reset_index())
    return pd.concat(contrasts,ignore_index=True) if contrasts else pd.DataFrame()


def summarize(pairs):
    regs=[];decisions=[]
    for bank in BANKS:
        for name,group in REGIMES.items():
            if name=="CIFAR-100N" and bank=="imagenet50":continue
            fixed=pairs[(pairs.bank==bank)&pairs.condition.isin(group)]
            for sample,duration in (("all",14),("after100",13),("four",4)):
                if sample=="after100":sc=fixed[fixed.budget>100]
                elif sample=="four":sc=fixed[fixed.budget.isin([100,400,800,1400])]
                else:sc=fixed
                for (m,ref,metric),q in sc.groupby(["method","reference","metric"]):
                    regs.append(dict(bank=bank,regime=name,scope=sample,method=m,reference=ref,metric=metric,count=len(q),
                        expected=duration*len(group),wins=int(q.delta_pp.gt(0).sum()),ties=int(q.delta_pp.eq(0).sum()),
                        mean_pp=q.delta_pp.mean()))
            for case in group:
                single=fixed[(fixed.method=="hidden_margin")&(fixed.metric=="mlp")&(fixed.condition==case)&(fixed.budget>100)]
                g=single.groupby("reference").delta_pp.agg(n="size",wins=lambda s:(s>0).sum(),gain="mean")
                needed=["paired_margin","best_eight","hidden_only","raw_margin"]
                ready=set(needed).issubset(g.index) and g.reindex(needed).n.eq(13).all()
                passed=None
                if ready:
                    passed=bool((g.loc[["paired_margin","best_eight"],"wins"]>=7).all()
                          and (g.loc[["paired_margin","best_eight"],"gain"]>=.5).all()
                          and g.loc[["hidden_only","raw_margin"],"gain"].gt(0).all())
                decisions.append(dict(bank=bank,regime=name,condition=case,complete=bool(ready),passes=passed))
    return pd.DataFrame(regs),pd.DataFrame(decisions)


def report():
    paper,mine=read()
    receipt=[]
    for bank in BANKS:
        for path in sorted((ROOT/bank).glob("*.id")):
            receipt.append(dict(bank=bank,stage=path.stem,job_id=path.read_text().strip()))
    if receipt:pd.DataFrame(receipt).to_csv(ROOT/"jobs.csv",index=False)
    if mine.empty:
        reference=paper[(paper.bank=="imagenet50")&paper.condition.str.startswith("sym")&paper.metric.eq("mlp")]
        table=reference.pivot(index=KEY,columns="method",values="accuracy")[EIGHT].dropna()
        advantage=(table.released_uherding-table.drop(columns="released_uherding").max(axis=1)).round(6)
        assert len(advantage)==56
        notes=["# Classifier leverage in released U-Herding","",
            "The primary ImageNet50 BYOL and CIFAR-100 SimCLR trajectories are scheduled. No candidate accuracy has been measured in the synced output yet.","",
            f"The released U-Herding parent is the strongest of the eight original references at {int(advantage.gt(0).sum())}/{len(advantage)} ImageNet50 symmetric-noise checkpoints. Its mean against the strongest of the other seven is {advantage.mean():+.3f} percentage points."]
        geometry=ROOT/"imagenet50/weight_geometry.csv"
        if geometry.exists():
            data=pd.read_csv(geometry)
            s=data[(data.condition=="sym50")&(data.input_labels==100)&(data.geometry=="hidden")].iloc[0]
            notes+=["",f"On the archived original ImageNet50 model at 100 labels and 50% symmetric noise, the proposed hidden-feature weights redistributed {100*s.redistributed_mass:.1f}% of total target mass and retained {100*s.top_decile_overlap:.1f}% of the original highest-weight decile across {s['sample']:,} sampled targets. This measures the change in weights. Test accuracy comes from the new trajectories. [Geometry on all four original histories](imagenet50/weight_geometry.csv)"]
        notes+=["","[Protocol and formulas](PROTOCOL.md) · [Scheduler receipts](jobs.csv) · [Run and sync information](HANDOFF.md)"]
        (ROOT/"RESULTS.md").write_text("\n".join(notes)+"\n")
        print("Paper controls verified; candidate evaluation pending.")
        return
    audit_orders(mine)
    mine.to_csv(ROOT/"accuracy.csv",index=False,float_format="%.6f")
    paired=calculate(paper,mine)
    paired.to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    regs,gates=summarize(paired)
    regs.to_csv(ROOT/"regimes.csv",index=False,float_format="%.6f")
    gates.to_csv(ROOT/"decisions.csv",index=False)
    scopes=[]
    for row in gates.itertuples():
        block=mine[(mine.bank==row.bank)&(mine.condition==row.condition)]
        for method in METHODS:
            entry=dict(bank=row.bank,condition=row.condition,method=method)
            for metric in ("mlp","one_nn"):
                measured=set(block[(block.method==method)&(block.metric==metric)].budget)
                assert measured.issubset(range(100,1401,100))
                entry[metric+"_scores"]=len(measured)
                entry[metric+"_missing_budgets"]=" ".join(str(b) for b in range(100,1401,100) if b not in measured)
            scopes.append(entry)
    coverage=pd.DataFrame(scopes)
    coverage.to_csv(ROOT/"coverage.csv",index=False)
    notes=["# Classifier leverage in released U-Herding","",
       "This study changes the original target ambiguity to ambiguity times leverage in the existing MLP's hidden features. The contemporary released margin, hidden-leverage-only and raw-feature margin-times-leverage arms have their own matched trajectories. Full pool size, original candidate subsampling and adaptive bandwidth distinguish this reference from the fixed-bandwidth full-pool U variant.","",
       f"Measured {len(mine)} of 2,128 planned method, metric, budget and setting cells. The table uses only complete native 200–1,400-label scopes and reports strict wins / paired cells and mean gain in points. The eight-control comparison requires all eight references in every matched cell.","",
       "| Dataset and regime | vs released margin rerun | vs published eight | vs hidden leverage | vs raw-feature product |","|---|---:|---:|---:|---:|"]
    for bank in BANKS:
        for name in REGIMES:
            if name=="CIFAR-100N" and bank=="imagenet50":continue
            row=regs[(regs.bank==bank)&(regs.regime==name)&(regs["scope"]=="after100")&(regs.method=="hidden_margin")&(regs.metric=="mlp")]
            if row.empty:continue
            def cell(ref):
                value=row[row.reference==ref]
                if value.empty or value.iloc[0]["count"]!=value.iloc[0]["expected"]:return "pending"
                v=value.iloc[0]
                return f"{v['wins']}/{v['count']}, {v.mean_pp:+.2f}"
            notes.append("| "+" | ".join([f"{bank}, {name}",*(cell(r) for r in ("paired_margin","best_eight","hidden_only","raw_margin"))])+" |")
    notes.extend(["","A condition qualifies after 13 budgets if the hidden-feature product wins at least seven and gains at least +0.50 points against both the contemporaneous release and the strongest of eight, with a positive average against each ablation. A synthetic family requires three qualifying rates. The completed condition counts follow.",""])
    for (bank,name),group in gates.groupby(["bank","regime"],sort=False):
        done=group[group.complete]
        if len(done):notes.append(f"- {bank}, {name}: {int(done.passes.sum())}/{len(done)} completed conditions qualified ({len(group)} planned).")
    notes+=["","## Measured coverage","",
            "The counts below include all four methods. A condition is complete for a decision only when the 13 post-initial MLP budgets are paired against both references and both ablations.","",
            "| Bank | Native MLP scores | Cosine 1NN scores | Complete conditions |",
            "|---|---:|---:|---:|"]
    for bank in BANKS:
        rows=coverage[coverage.bank.eq(bank)]
        active=gates[gates.bank.eq(bank)]
        total=14*len(rows)
        notes.append(f"| {bank} | {rows.mlp_scores.sum()}/{total} | {rows.one_nn_scores.sum()}/{total} | {active.complete.sum()}/{len(active)} |")
    notes+=["","[Protocol and formulas](PROTOCOL.md) · [Every measured difference](paired.csv) · [All budget scopes](regimes.csv) · [Per-condition decision](decisions.csv) · [Missing budgets by arm](coverage.csv) · [Scheduler receipts](jobs.csv)"]
    (ROOT/"RESULTS.md").write_text("\n".join(notes)+"\n")
    print(notes[4])


if __name__=="__main__":report()
