"""Paired checkpoints with parent, direct V-opt, and available original controls."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from nearest import ROOT,save

ARMS={"gv_probcover":"probcover","gv_maxherding":"maxherding","direct_vopt":"maxherding"}


def report():
    measured=defaultdict(dict)
    for f in ("nearest.csv","native.csv"):
        path=ROOT/f
        if not path.exists():continue
        with path.open() as fh:
            for r in csv.DictReader(fh):
                k=(r["metric"],r["condition"],int(r["draw"]),int(r["budget"]),r["annotation_sha256"])
                assert r["method"] not in measured[k]
                measured[k][r["method"]]=float(r["accuracy"])
    paired=[]
    for (metric,c,s,b,h),a in sorted(measured.items()):
        refs=[m for m in ("maxherding","probcover","uherding") if m in a]
        for arm,parent in ARMS.items():
            if arm not in a or parent not in a:continue
            for ref,m in [(parent,parent),*[(name,name) for name in refs if name!=parent],
                          *(([("direct_vopt","direct_vopt")] if "direct_vopt" in a and arm!="direct_vopt" else [])),
                          ("best_available",max(refs,key=a.get))]:
                paired.append(dict(metric=metric,condition=c,draw=s,budget=b,annotation_sha256=h,method=arm,reference=ref,
                    actual_reference=m,candidate_accuracy=a[arm],reference_accuracy=a[m],delta_pp=round(a[arm]-a[m],6),
                    available_original_controls="|".join(refs)))
    summary=defaultdict(list)
    for r in paired:summary[(r["metric"],r["condition"],r["draw"],r["method"],r["reference"],r["available_original_controls"])].append(r["delta_pp"])
    sums=[]
    for (metric,c,s,arm,ref,avail),ds in sorted(summary.items()):
        sums.append(dict(metric=metric,condition=c,draw=s,method=arm,reference=ref,available_original_controls=avail,
                         measured_budgets=len(ds),wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds),mean_pp=round(mean(ds),6)))
    if paired:save(ROOT/"paired.csv",paired);save(ROOT/"summary.csv",sums)


if __name__=="__main__":report()
