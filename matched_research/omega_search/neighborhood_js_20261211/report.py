"""Keep the frozen NPC-inclusive safeguard and separately report the requested primary controls."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
SOURCE=Path("/cs/labs/daphna/tomn/projects/imagenet50_covsplit_20261208")
PRIMARY=("maxherding","uherding","probcover","pc_calibrated")
NPC=PRIMARY+("npc",)
ALL=NPC+("weighted_npc",)
C=("clean","sym20","sym30","sym40","sym50")
B=(100,400,800,1400)


def write(name,rows):
    with (ROOT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report():
    with (ROOT/"paired.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert {(r["condition"],int(r["budget"])) for r in rows} == {(c,b) for c in C for b in B} and len(rows)==20
    with (SOURCE/"accuracy.csv").open() as f:
        archived={(r["condition"],int(r["budget"]),r["method"]):r for r in csv.DictReader(f)}
    cal=SOURCE.parent/"covherding_balanced_coverage_20261211/imagenet50/accuracy.csv"
    with cal.open() as f:
        archived.update({(r["condition"],int(r["budget"]),r["method"]):r for r in csv.DictReader(f) if r["method"]=="pc_calibrated"})
    scores=[]
    pairs=[]
    for row in rows:
        c,b=row["condition"],int(row["budget"])
        refs={m:archived[c,b,m] for m in ALL}
        for m,ref in refs.items():
            assert row["annotation_sha256"]==ref["annotation_sha256"] and row["seed"]==ref["seed"]=="0"
            for head in ("mlp","one_nn"):
                val,base=float(row[head]),float(ref[head])
                pairs.append(dict(condition=c,budget=b,head=head,reference=m,candidate=val,
                                  reference_score=base,gain_pp=round(val-base,8)))
        for label,methods in (("primary_four",PRIMARY),("plus_npc",NPC)):
            for head in ("mlp","one_nn"):
                best=max(methods,key=lambda m:float(refs[m][head]))
                gain=round(float(row[head])-float(refs[best][head]),8)
                if label=="plus_npc" and head=="mlp":
                    assert abs(gain-float(row["gain_vs_best"]))<1.e-7
                scores.append(dict(condition=c,budget=b,head=head,comparison=label,best=best,gain_pp=gain))
    summary=[]
    decisions={}
    for group in ("primary_four","plus_npc"):
        passes={}
        for c in C:
            for head in ("mlp","one_nn"):
                gains=[x["gain_pp"] for x in scores if (x["comparison"],x["condition"],x["head"])==(group,c,head)]
                assert len(gains)==4
                wins=sum(v>0 for v in gains)
                gain=round(mean(gains),8)
                qualifies=wins>=3 and gain>=.50
                if head=="mlp":
                    passes[c]=qualifies
                summary.append(dict(comparison=group,condition=c,head=head,wins=wins,ties=sum(v==0 for v in gains),
                                    budgets=4,mean_gain_pp=gain,passes=qualifies if head=="mlp" else ""))
        decisions[group]=dict(passes=passes,advance=passes["clean"] or sum(passes[c] for c in C[1:])>=3)
    assert decisions["plus_npc"]==json.loads((ROOT/"gate.json").read_text())
    write("individual_pairs.csv",pairs)
    write("control_comparisons.csv",scores)
    write("summary.csv",summary)
    (ROOT/"decisions.json").write_text(json.dumps(decisions,indent=2)+"\n")


if __name__=="__main__":
    report()
