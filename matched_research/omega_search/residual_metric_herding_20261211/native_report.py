"""Verify paired ImageNet native deltas and all 20 independent 1NN cross-checks."""
from report import ROOT,REFS,read,save
from statistics import mean

folder=ROOT/"imagenet50"
ref=read(ROOT.parent/"adaptive_coverage/split_20261208/exports/imagenet50/accuracy.csv")
ref.extend(r for r in read(ROOT.parent/"balanced_coverage_20261211/pilot_accuracy.csv") if r["bank"]=="imagenet50" and r["method"]=="pc_calibrated")
key=lambda r:(r["condition"],int(r["budget"]),r["annotation_sha256"],int(r["seed"]))
matched={(key(r),r["method"]):float(r["mlp"]) for r in ref if r["method"] in REFS}
nn={key(r):float(r["residual_metric"]) for r in read(folder/"paired.csv")}
paired=[]
for r in read(folder/"accuracy.csv"):
    k=key(r); assert abs(nn[k]-float(r["one_nn"]))<1e-6
    controls={method:matched[k,method] for method in REFS}
    best=max(controls,key=controls.get)
    paired.append(dict(**r,**controls,strongest=best,gain=round(float(r["mlp"])-controls[best],6)))
assert len(paired)==20
save(folder/"native_paired.csv",paired)
summary=[]
for c in sorted(set(r["condition"] for r in paired)):
    ds=[r["gain"] for r in paired if r["condition"]==c];assert len(ds)==4
    summary.append(dict(condition=c,wins=sum(v>0 for v in ds),mean_pp=round(mean(ds),6),promising=sum(v>0 for v in ds)>=3 and mean(ds)>=.5))
save(folder/"native_summary.csv",summary)
print(summary)
