"""Pair all 14 budget checkpoints and gate against all six frozen controls jointly."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
REFS=("maxherding","uherding","probcover","pc_calibrated","npc","weighted_npc")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def controls(bank):
    ref=read(ROOT.parent/"adaptive_coverage/split_20261208/exports"/bank/"accuracy.csv")
    ref.extend(r for r in read(ROOT.parent/"consensus_probcover_20261211"/bank/"nearest.csv") if r["bank"]==bank and r["method"]=="pc_calibrated")
    cases={"clean","sym20","sym30","sym40","sym50","cifar100n"}
    cols=("method","condition","budget","seed","annotation_sha256","one_nn")
    return [{k:r[k] for k in cols} for r in ref if r["method"] in REFS and r["condition"] in cases and int(r["budget"])<=1400]


def report(bank):
    folder=ROOT/bank
    archive=folder/"controls.csv"
    ref=read(archive) if archive.exists() else controls(bank)
    key=lambda r:(r["condition"],int(r["budget"]),int(r["seed"]),r["annotation_sha256"])
    accuracy=defaultdict(dict)
    for r in ref:
        if r["method"] in REFS:
            cell=accuracy[key(r)]
            assert r["method"] not in cell
            cell[r["method"]]=float(r["one_nn"])
    cases={"clean","sym20","sym30","sym40","sym50"}
    if bank!="imagenet50":
        cases.add("cifar100n")
    for arm in ("residual_metric","global_metric"):
        selected=set()
        for r in read(folder/(arm+".csv")):
            k=key(r)
            if r["method"]=="pc_calibrated":
                assert abs(float(r["one_nn"])-accuracy[k]["pc_calibrated"])<1e-6
            else:
                assert r["method"]==arm and arm not in accuracy[k] and k[2]==0
                selected.add((k[0],k[1]))
                accuracy[k][arm]=float(r["one_nn"])
        assert selected=={(c,b) for c in cases for b in range(100,1401,100)}
    paired=[]
    summary=[]
    for case in sorted(cases):
        block=[]
        for k,x in sorted(accuracy.items()):
            c,b,s,h=k
            if c!=case or "residual_metric" not in x:
                continue
            strongest=max(REFS,key=x.get)
            delta=x["residual_metric"]-x[strongest]
            row=dict(bank=bank,condition=c,budget=b,seed=s,annotation_sha256=h,**x,
                     strongest=strongest,gain=round(delta,6),gain_vs_global=round(x["residual_metric"]-x["global_metric"],6))
            block.append(row)
        assert len(block)==14
        wins=sum(r["gain"]>0 for r in block)
        avg=mean(r["gain"] for r in block)
        summary.append(dict(bank=bank,condition=case,wins=wins,mean_gain=round(avg,6),passes=wins>=12 and avg>=.5,
                            wins_vs_global=sum(r["gain_vs_global"]>0 for r in block),
                            mean_vs_global=round(mean(r["gain_vs_global"] for r in block),6)))
        paired.extend(block)
    passed={r["condition"] for r in summary if r["passes"]}
    for r in summary:
        r["advance_native"]="clean" in passed or len(passed&{"sym20","sym30","sym40","sym50"})>=3
    save(folder/"paired.csv",paired)
    save(folder/"summary.csv",summary)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("bank")
    parser.add_argument("--stage-controls",type=Path)
    args=parser.parse_args()
    if args.stage_controls:
        save(args.stage_controls,controls(args.bank))
    else:
        report(args.bank)
