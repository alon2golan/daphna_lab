"""Paired accuracy on the frozen screen and the ten newly evaluated budgets."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent/"imagenet50"
SEARCH=ROOT.parents[2]
sys.path.insert(0,str(SEARCH))
from paired_acquisition_scores import CORE, KEY, PAPERS, write

CASES=("sym20","sym30","sym40","sym50")
ARM="point_conf"
PARENT="paired_margin"
SCREEN=(100,400,800,1400)
BUDGETS=tuple(range(100,1401,100))
REFS={PARENT:[PARENT],"best_three":CORE,"best_eight":PAPERS}


def history(case,method):
    file=case+"_"+method
    initial=pd.read_csv(ORIGINAL/"native"/(file+".csv"))
    assert sorted(initial.budget)==list(SCREEN)
    path=ROOT/"imagenet50/native"/(file+".csv")
    x=pd.read_csv(path) if path.is_file() else initial
    assert x.budget.is_unique and set(x.budget)<=set(BUDGETS)
    assert x.test_count.eq(2500).all() and x.seed.eq(0).all() and x.mlp.between(0,100).all()
    assert x.method.eq(method).all() and x.bank.eq("imagenet50").all() and x.condition.eq(case).all()
    pd.testing.assert_frame_equal(x[x.budget.isin(SCREEN)].reset_index(drop=True),initial)
    cert=json.loads((ORIGINAL/"certificates"/(file+".json")).read_text())
    assert x.annotation_sha256.eq(cert["annotation_sha256"]).all()
    assert len(cert["rounds"])==14 and all(r["device"]=="NVIDIA A10" for r in cert["rounds"])
    with np.load(ORIGINAL/"evaluation/orders"/case/(method+".npz"),allow_pickle=False) as f:
        assert hashlib.sha256(f["local"].tobytes()).hexdigest()==cert["local_order_sha256"]
        rows,known=f["rows"],f["known"]
    assert len(np.unique(rows))==len(known)==1400
    for r in x.itertuples():
        digest=hashlib.sha256()
        for a in (rows[:r.budget],known[:r.budget]):
            v=np.ascontiguousarray(a,dtype=np.int64)
            digest.update(str(v.shape).encode())
            digest.update(v.tobytes())
        assert digest.hexdigest()==r.membership_key
    return x


def evaluate():
    measured=pd.concat([history(c,m) for c in CASES for m in (PARENT,ARM)],ignore_index=True)
    cold=measured[measured.budget.eq(100)].groupby("condition")
    assert cold.membership_key.nunique().eq(1).all() and cold.mlp.nunique().eq(1).all()
    x=measured.pivot(index=KEY,columns="method",values="mlp")
    external=pd.read_csv(SEARCH/"graph_variance_weight_20261211/accuracy.csv")
    external=external[external.bank.eq("imagenet50")&external.condition.isin(CASES)&external.method.isin(PAPERS)]
    original=external.pivot(index=KEY,columns="method",values="mlp")[PAPERS]
    assert len(original)==56 and original.notna().all().all() and x.index.isin(original.index).all()
    paired=original.join(x).dropna(subset=[PARENT,ARM])
    result=[]
    for ref,members in REFS.items():
        best=paired[members].max(axis=1)
        result.append(pd.DataFrame(dict(candidate_accuracy=paired[ARM],reference_accuracy=best,
            delta_pp=(paired[ARM]-best).round(6),winning_reference=paired[members].idxmax(axis=1)
            )).reset_index().assign(candidate=ARM,reference=ref,metric="mlp"))
    pairs=pd.concat(result,ignore_index=True)
    pairs["scope"]=np.where(pairs.budget.isin(SCREEN),"screen","additional")
    summaries=[]
    for (ref,scope),expected in [((r,k),n) for r in REFS for k,n in (("screen",4),("additional",10),("all",14))]:
        group=pairs[pairs.reference.eq(ref)]
        if scope!="all":
            group=group[group.scope.eq(scope)]
        for case in (*CASES,"all"):
            d=(group if case=="all" else group[group.condition.eq(case)]).delta_pp
            summaries.append(dict(reference=ref,scope=scope,condition=case,cells=len(d),
                expected=expected*(4 if case=="all" else 1),wins=d.gt(0).sum(),ties=d.eq(0).sum(),mean_pp=d.mean()))
    summary=pd.DataFrame(summaries)
    write(measured,ROOT/"accuracy.csv")
    write(pairs,ROOT/"paired.csv")
    write(summary,ROOT/"summary.csv")
    n=len(paired)-16
    lines=["# ImageNet50 BYOL · point confidence vs released U-Herding","",
        f"{n}/40 additional native MLP comparisons complete. The original four budgets motivated this follow-up. Only the ten additional budgets per rate test whether that early pattern persists. The same noise draws and images are reused.","",
        "Each entry gives strict wins over paired cells and mean accuracy change in percentage points. A pending entry lacks one or more required pairs.","",
        "| Budgets | Symmetric noise | vs live margin | vs core three | vs all eight |",
        "|---|---|---:|---:|---:|"]
    for scope in ("additional","screen","all"):
        for case in (*CASES,"all"):
            items=[]
            for r in REFS:
                v=summary[(summary.scope==scope)&(summary.condition==case)&(summary.reference==r)].iloc[0]
                items.append(f"{v.wins}/{v.cells}, {v.mean_pp:+.2f}" if v.cells==v.expected else f"pending ({v.cells}/{v.expected})")
            label=case[3:]+"%" if case!="all" else "20–50%"
            lines.append("| "+" | ".join((scope,label,*items))+" |")
    lines+=["","The live margin rerun uses the same A10 hardware and evaluator as point confidence. The eight published controls retain their archived U-Herding history. The core contains MaxHerding, full-pool U-Herding and ProbCover. The wider panel adds released U-Herding, calibrated ProbCover, TypiClust and original NPC and weighted NPC.","",
        "[Frozen design](PROTOCOL.md) · [Every pair](paired.csv) · [Totals and ties](summary.csv) · [Native measurements](accuracy.csv)"]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print(lines[2])


if __name__=="__main__":
    evaluate()
