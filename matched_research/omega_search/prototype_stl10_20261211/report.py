"""Gate each seed separately on the complete predeclared reference panel."""
import csv
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict
import argparse

ROOT=Path(__file__).resolve().parent
METHODS=("maxherding","probcover","pc_calibrated","typiclust","uherding","released_uherding")
FIRST=(100,400,800,1400)


def write(name,rows):
    with (ROOT/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)


def run(stage):
    nested=defaultdict(dict)
    for path in [*(ROOT/"readouts").glob("*.csv"),*(ROOT/"authors_readouts").glob("*.csv")]:
        if path.parent.name=="readouts" and path.name.startswith(("heads_","maxherding_")):continue
        with path.open() as f:
            for r in csv.DictReader(f):
                k=(r["condition"],int(r["noise_draw"]),int(r["budget"]),r["annotation_sha256"])
                assert r["method"] not in nested[k]
                nested[k][r["method"]]=float(r["accuracy"])
    pc=json.loads((ROOT/"calibration.json").read_text())["terminated"]
    rows=[];groups=defaultdict(list)
    for (case,draw,b,h),acc in sorted(nested.items()):
        if stage=="screen" and b not in FIRST:continue
        required=["simple",*[m+"_"+v for m in METHODS if m not in pc or b<=pc[m]["last_legal"] for v in ("native","one_nn")]]
        assert set(required+["global","local"])<=set(acc),(case,draw,b,set(required)-set(acc))
        best=max(required,key=acc.get)
        d=round(acc["local"]-acc[best],6)
        groups[(case,draw)].append((b,d))
        for m in [*required,"global","best_available"]:
            ref=best if m=="best_available" else m
            rows.append(dict(bank="stl10",condition=case,noise_draw=draw,budget=b,annotation_sha256=h,
                             candidate="local",reference=m,winning_reference=ref,candidate_accuracy=acc["local"],
                             reference_accuracy=acc[ref],delta_pp=round(acc["local"]-acc[ref],6)))
    assert len(groups)==9
    sums=[]
    for (c,s),values in sorted(groups.items()):
        for which,bs,minimum in [("screen",FIRST,3),("all",tuple(range(100,1401,100)),12)]:
            if stage=="screen" and which!="screen":continue
            v=[x for b,x in values if b in bs]
            if len(v)!=len(bs):continue
            wins=sum(x>0 for x in v);gain=mean(v)
            sums.append(dict(condition=c,noise_draw=s,scope=which,budgets=len(v),wins=wins,mean_pp=round(gain,6),passes=wins>=minimum and gain>=.5))
    assert sum(r["scope"]=="screen" for r in sums)==9
    enabled=[]
    for c in ("clean","sym20","sym30","sym40","sym50"):
        v=[r["passes"] for r in sums if r["scope"]=="screen" and r["condition"]==c]
        if all(v):enabled.append(c)
    if stage=="screen":
        (ROOT/"gate.json").write_text(json.dumps({"promote":enabled},indent=2))
    write(stage+"_paired.csv",rows)
    write(stage+"_summary.csv",sums)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["screen","all"]);run(p.parse_args().stage)
