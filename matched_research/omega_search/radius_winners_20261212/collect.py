"""Score the stored histories and merge only identical fit memberships and annotations."""
import json
import sys

import numpy as np
import pandas as pd

from acquire_winners import ROOT, SCREEN, METHODS, digest, source
from report import nearest
sys.path.insert(0,str(ROOT.parent))
from paired_acquisition_scores import KEY, CORE, PAPERS, write

CHECK=[100,400,800,1400]
JOIN=KEY+["method","membership_key","test_count"]


def score(bank):
    out=ROOT/bank
    train, _, _, eligible, labels, test, truth = source.validated(bank)
    audit=json.loads((out/"order_audit.json").read_text())
    meta=source.metadata(bank)
    assert audit["eligible_sha256"]==meta["eligible_sha256"]
    assert audit["clean_test_tuned"]
    reference=pd.read_csv(SCREEN/bank/"accuracy.csv")
    reference=reference[reference.radius.eq(audit["radius"])]
    nn=nearest()
    results=[]
    for method in METHODS:
        receipt=audit["arms"][method]
        with np.load(out/"orders"/(method+".npz")) as z:
            ids,rows=z["local"],z["rows"]
        np.testing.assert_array_equal(rows,eligible[ids])
        assert len(set(ids))==len(rows)==receipt["unit_replay"]==1400 and ids.min()>=0
        if "trace" in receipt:
            assert len(receipt["trace"])==14 and not any(t["fallback"] for t in receipt["trace"])
        assert digest(rows)==receipt["order_sha256"]
        if method=="unit_tuned":
            baseline=ids
        np.testing.assert_array_equal(ids[:100],baseline[:100])
        pred=nn(train,test,ids)
        for step,b in enumerate(range(100,1401,100)):
            assert np.isin(pred[step],ids[:b]).all()
            for c,y in labels.items():
                results.append(dict(bank=bank,method=method,radius=audit["radius"],condition=c,
                    budget=b,seed=0,annotation_sha256=meta["annotations"][c][1],test_count=len(truth),
                    membership_key=source.membership(rows[:b],y[ids[:b]]),one_nn=100*np.mean(y[pred[step]]==truth)))
    frame=pd.DataFrame(results)
    unit=frame[frame.method.eq("unit_tuned")]
    replay=unit.merge(reference,on=KEY+["membership_key","test_count"],validate="one_to_one")
    assert len(unit)==len(reference)==len(replay)
    np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,rtol=0,atol=1e-5)
    write(frame,out/"local_nn.csv")
    return frame


def reuse_simclr(frame,refs):
    folder=ROOT/"simclr"
    sources={"unit_tuned":(refs,"probcover"),"shared_tuned":(pd.read_csv(source.SHARED/"accuracy.csv"),"shared_pc"),
             "delegate_tuned":(pd.read_csv(source.HERE/"accuracy.csv"),"delegate_pc")}
    (folder/"native").mkdir(exist_ok=True)
    for method,(old,previous) in sources.items():
        base=old[old.bank.eq("simclr") & old.method.eq(previous)].copy()
        base["method"]=method
        base["test_count"]=10000
        rows=frame[frame.method.eq(method)]
        paired=rows.merge(base[JOIN+["one_nn","mlp"]],on=JOIN,validate="one_to_one")
        assert len(paired)==len(base)==len(rows)
        np.testing.assert_allclose(paired.one_nn_x,paired.one_nn_y,atol=1e-5,rtol=0)
        staged=sorted((folder/"reused_native").glob("*_delegate_pc.csv"))
        if method=="delegate_tuned" and staged:
            extra=pd.concat([pd.read_csv(f) for f in staged],ignore_index=True)
            assert set(extra.method)=={previous}
            extra["method"]=method
            combined=paired.merge(extra[JOIN+["mlp"]],on=JOIN,how="left",validate="one_to_one",suffixes=("","_remote"))
            assert combined.mlp_remote.count()==len(extra)
            both=combined.dropna(subset=["mlp","mlp_remote"])
            np.testing.assert_allclose(both.mlp,both.mlp_remote,atol=1e-5,rtol=0)
            combined["mlp"]=combined.mlp.fillna(combined.mlp_remote)
            paired=combined
        native=paired[JOIN+["mlp"]].dropna().copy()
        native["provenance"]="reused identical SimCLR order and annotations from "+previous
        for condition,group in native.groupby("condition"):
            write(group.sort_values("budget"),folder/"native"/f"{condition}_{method}.csv")


def collect(bank,refs):
    out=ROOT/bank
    frame=score(bank)
    if bank=="simclr":
        reuse_simclr(frame,refs)
    if (out/"candidate_nn.csv").exists():
        remote=pd.read_csv(out/"candidate_nn.csv")
        replay=frame.merge(remote,on=JOIN,validate="one_to_one")
        assert len(frame)==len(remote)==len(replay)
        if not np.allclose(replay.one_nn_x,replay.one_nn_y,rtol=0,atol=1e-5):
            certificate=json.loads((out/"prediction_check.json").read_text())
            assert certificate["local_sha256"]==source.digest(out/"local_nn.csv")
            assert certificate["remote_sha256"]==source.digest(out/"candidate_nn.csv")
            eps=certificate["feature_dimension"]*np.finfo(np.float32).eps/2
            assert certificate["max_cosine_gap"]<2*eps/(1-eps) and certificate["paired"]==len(frame)
        frame=replay.drop(columns="one_nn_x").rename(columns={"one_nn_y":"one_nn"})
    files=sorted((out/"native").glob("*.csv"))
    if files:
        native=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        assert native.mlp.between(0,100).all()
        frame=frame.merge(native[JOIN+["mlp"]],on=JOIN,how="left",validate="one_to_one")
        assert frame.mlp.count()==len(native)
    else:
        frame["mlp"]=np.nan
    return frame


def compare(data,refs):
    keys=KEY+["radius","method"]
    pairs=[]
    for metric in ("one_nn","mlp"):
        scored=data if metric=="one_nn" else data[data.budget.isin(CHECK)]
        base=refs[refs.method.isin(PAPERS)].pivot(index=KEY,columns="method",values=metric)
        tuned=scored[scored.method.eq("unit_tuned")].set_index(KEY)[metric]
        base["unit_tuned"]=tuned
        base["best_three"]=base[CORE].max(axis=1,skipna=False)
        base["best_five"]=base[[*CORE,"pc_calibrated","unit_tuned"]].max(axis=1,skipna=False)
        base["best_nine"]=base[[*PAPERS,"unit_tuned"]].max(axis=1,skipna=False)
        panel=scored[keys+[metric]].merge(base.reset_index(),on=KEY,validate="many_to_one")
        assert len(panel)==len(scored)
        for ref in ("unit_tuned","probcover","pc_calibrated","best_three","best_five","best_nine"):
            valid=panel.dropna(subset=[metric,ref])
            part=valid[valid.method.ne("unit_tuned")] if ref in ("unit_tuned","best_five","best_nine") else valid
            delta=(part[metric]-part[ref]).round(6)
            pairs.append(part[keys].assign(reference=ref,metric=metric,accuracy=part[metric],
                                            reference_accuracy=part[ref],delta_pp=delta))
    return pd.concat(pairs,ignore_index=True)


def full_plain(data,refs):
    """Separate dashboard results from the matched four-budget weight screen."""
    raw=data[data.method.eq("unit_tuned")].dropna(subset=["mlp"])
    controls=refs[refs.method.isin(PAPERS)].pivot(index=KEY,columns="method",values="mlp")
    controls["best_three"]=controls[CORE].max(axis=1,skipna=False)
    controls["best_eight"]=controls[PAPERS].max(axis=1,skipna=False)
    panel=raw.merge(controls.reset_index(),on=KEY,validate="one_to_one")
    assert len(panel)==len(raw)
    stats={"cells":("budget","size"),"mean_mlp":("mlp","mean")}
    for ref in ("probcover","pc_calibrated","best_three","best_eight"):
        assert panel[ref].notna().all()
        col="gain_vs_"+ref+"_pp"
        panel[col]=(panel.mlp-panel[ref]).round(6)
        stats[col]=(col,"mean")
        stats["wins_vs_"+ref]=(col,lambda s:(s>0).sum())
        stats["ties_vs_"+ref]=(col,lambda s:(s==0).sum())
    write(panel.sort_values(KEY),ROOT/"plain_mlp.csv")
    summary=panel.groupby(["bank","radius","condition"]).agg(**stats).reset_index()
    summary["complete"]=summary.cells.eq(14)
    write(summary,ROOT/"plain_conditions.csv")


def main():
    refs=pd.read_csv(source.ARCHIVE/"accuracy.csv")
    data=pd.concat([collect(b,refs) for b in ("byol","simclr","imagenet50")],ignore_index=True)
    assert len(data)==1218 and not data.duplicated(KEY+["method"]).any()
    first=data[data.budget.eq(100)].groupby(KEY)
    assert first.membership_key.nunique().eq(1).all() and first.one_nn.nunique().eq(1).all()
    assert first.mlp.nunique().le(1).all()
    full_plain(data,refs)
    pairs=compare(data,refs)
    pairs["regime"]=pairs.condition.str.replace(r"^(a?sym)\d+$",r"\1",regex=True)
    write(data,ROOT/"accuracy.csv")
    write(pairs,ROOT/"paired.csv")
    for field in ("condition","regime"):
        groups=["bank","radius","method","reference","metric",field]
        summary=pairs.groupby(groups).delta_pp.agg(cells="size",wins=lambda s:(s>0).sum(),
            ties=lambda s:(s==0).sum(),mean_pp="mean").reset_index()
        write(summary,ROOT/(field+"s.csv"))
    print(summary.query("reference=='unit_tuned' and regime=='clean'").round(3).to_string(index=False))
    print("MLP screens",data[data.budget.isin(CHECK)].groupby(["bank","method"]).mlp.count().to_dict())
    print("Plain ProbCover MLP across all budgets",data[data.method.eq("unit_tuned")].groupby("bank").mlp.count().to_dict())


if __name__=="__main__":
    main()
