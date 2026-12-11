"""Export dashboard-compatible paired deltas and structural class-support counts."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
PAPER=("maxherding","uherding","probcover","pc_calibrated","released_uherding","typiclust","npc_original","weighted_npc_original","simple","one_nn_kept")
KEY=["bank","condition","budget","seed","annotation_sha256"]
CANDIDATE="one_rejected_mean"


def run():
    src=ROOT.parent/"prototype_transfer_20261211"
    archived=pd.read_csv(src/"paired.csv")
    ref=archived[(archived.candidate=="local")&archived.reference.isin(PAPER)].pivot(index=KEY,columns="reference",values="reference_accuracy")
    extra=ROOT.parent/"prototype_paper_controls_20261211/accuracy.csv"
    if extra.is_file():
        data=pd.read_csv(extra)
        for name in PAPER:
            rows=data[data.method==name].set_index(KEY)
            if rows.empty:continue
            assert rows.index.is_unique
            if name not in ref:ref[name]=rows.mlp
            else:
                both=ref[name].dropna().index.intersection(rows.index)
                assert (ref.loc[both,name]-rows.loc[both,"mlp"]).abs().le(1e-5).all()
                ref[name]=ref[name].combine_first(rows.mlp)
    parts=[]
    for bank in ("byol","simclr","imagenet50"):
        file=ROOT/bank/"accuracy.csv"
        if not file.is_file():continue
        a=pd.read_csv(file).set_index(KEY)
        assert a.index.is_unique
        b=ref.reindex(a.index)
        assert b[["maxherding","uherding","probcover","npc_original","weighted_npc_original"]].notna().all().all()
        controls={name:(b[name].dropna(),"end_to_end") for name in b}
        controls.update({name:(a[name],"same_observations") for name in ("local_kept","all_observations","fallback_only")})
        controls["best_available"]=(b.max(axis=1),"strongest_available")
        including=b.join(a[["local_kept","all_observations","fallback_only"]])
        controls["best_including_matched"]=(including.max(axis=1),"strongest_including_matched")
        for name,(score,kind) in controls.items():
            if score.empty:continue
            arm=a[CANDIDATE].reindex(score.index)
            actual=(b.idxmax(axis=1) if name=="best_available" else
                    including.idxmax(axis=1) if name=="best_including_matched" else name)
            parts.append(pd.DataFrame(dict(candidate_accuracy=arm,reference_accuracy=score,winning_reference=actual,
                    delta_pp=(arm-score).round(6))).join(
                        a[["kept","represented_kept","represented_all","restored_classes","test_count"]]).reset_index().assign(candidate=CANDIDATE,reference=name,comparison=kind))
    paired=pd.concat(parts,ignore_index=True)
    columns=["bank","candidate","reference","comparison","condition","budget","seed","annotation_sha256","candidate_accuracy","reference_accuracy","winning_reference","delta_pp","kept","represented_kept","represented_all","restored_classes","test_count"]
    paired[columns].to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    scans=[]
    for scope,s in [("100_1400",paired),("100_400",paired[paired.budget<=400])]:
        counts=s.groupby(["bank","candidate","reference","comparison","condition"]).delta_pp.agg(budgets="size",wins=lambda v:(v>0).sum(),ties=lambda v:(v==0).sum(),mean_pp="mean").reset_index()
        counts["scope"]=scope
        counts["passed"]=pd.array([pd.NA]*len(counts),dtype="boolean")
        full=counts.budgets==14
        counts.loc[full,"passed"]=(counts.loc[full,"wins"]>=12)&(counts.loc[full,"mean_pp"].round(6)>=.5)
        scans.append(counts)
    pd.concat(scans,ignore_index=True).to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__=="__main__":run()
