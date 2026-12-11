"""Decompose the original improvement into the matched-degree and remaining geometry contrasts."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EARLIER=ROOT.parent/"consensus_probcover_20261211"


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def summarize(bank, metric):
    if metric=="1nn":
        paired=read(ROOT/bank/"paired_nearest.csv")
        original=read(EARLIER/bank/"nearest.csv")
        prior={(r["condition"],int(r["budget"]),r["annotation_sha256"]):float(r["one_nn"]) for r in original if r["method"]=="pc_calibrated"}
        sk,ck="smooth","degree_control"
    else:
        paired=read(ROOT/bank/"paired_native.csv")
        original=read(ROOT.parent/"balanced_coverage_20261211"/"pilot_accuracy.csv")
        prior={(r["condition"],int(r["budget"]),r["annotation_sha256"]):float(r["mlp"]) for r in original if r["method"]=="pc_calibrated" and r["bank"]==bank}
        sk,ck="smooth_mlp","degree_control_mlp"
    for c in sorted({r["condition"] for r in paired}):
        group=[r for r in paired if r["condition"]==c]
        gain_total=[]; gain_degree=[];gain_geometry=[]
        for r in group:
            baseline=prior[c,int(r["budget"]),r["annotation_sha256"]]
            s,d=float(r[sk]),float(r[ck])
            gain_total.append(s-baseline);gain_degree.append(d-baseline);gain_geometry.append(s-d)
        n=len(group)
        assert n==(14 if metric=="1nn" else 4)
        yield dict(bank=bank,metric=metric,condition=c,budgets=n,
                   mean_smooth_vs_calibrated=sum(gain_total)/n,mean_matched_degree_vs_calibrated=sum(gain_degree)/n,
                   mean_smooth_vs_matched_degree=sum(gain_geometry)/n,wins_smooth_vs_matched_degree=sum(g>1e-9 for g in gain_geometry))


if __name__=="__main__":
    rows=[]
    for bank in ("byol","simclr","imagenet50"):
        for metric,f in (("1nn","paired_nearest.csv"),("mlp","paired_native.csv")):
            if (ROOT/bank/f).is_file(): rows.extend(summarize(bank,metric))
    if rows:
        with (ROOT/"decomposition.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader();w.writerows(rows)
