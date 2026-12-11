"""Pair only equal noise vectors and budgets; keep identical-classifier comparisons separate."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
KEY=["condition","budget","seed","annotation_sha256"]


def report():
    paper=pd.read_csv(ROOT.parent/"prototype_paper_controls_20261211/accuracy.csv")
    parts=[]
    for bank in ["byol","simclr","imagenet50"]:
        common=pd.read_csv(ROOT.parent/f"prototype_common_head_20261211/{bank}/accuracy.csv")
        original=pd.read_csv(ROOT.parent/f"adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv")
        native=original[original.method.isin(["maxherding","uherding","probcover","npc","weighted_npc"])]
        extra=paper[paper.bank.eq(bank)]
        for head in ("local","mlp","one_nn"):
            paths=list((ROOT/bank).glob("scores/*_local.csv" if head=="local" else "trajectories/*/accuracy.csv"))
            if not paths:continue
            raw=pd.concat(pd.read_csv(p) for p in paths).set_index(KEY)
            assert raw.index.is_unique
            candidate=raw[head]
            if head=="local":
                ctrls=common.pivot(index=KEY,columns="method",values="accuracy")
                peer=common[common.method.eq("maxherding") & common.budget.eq(100)].set_index(KEY)
                repeated=raw[raw.index.get_level_values("budget")==100]
                assert repeated.membership_key.eq(peer.loc[repeated.index,"membership_key"]).all()
                assert (candidate.loc[repeated.index]-peer.loc[repeated.index,"accuracy"]).abs().max()<1e-6
            else:
                data=pd.concat([native,extra]) if head=="mlp" else native
                ctrls=data.pivot(index=KEY,columns="method",values=head)
            ctrls=ctrls.reindex(candidate.index);assert ctrls.notna().all().all()
            cases={m:ctrls[[m]] for m in ctrls}
            cases["strongest"]=ctrls
            for ref,group in cases.items():
                best=group.max(axis=1)
                parts.append(pd.DataFrame(dict(candidate_accuracy=candidate,reference_accuracy=best,
                                                delta_pp=(candidate-best).round(6),winning_reference=group.idxmax(axis=1)))
                             .reset_index().assign(bank=bank,head=head,reference=ref))
    out=pd.concat(parts,ignore_index=True)
    out.to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    summary=out.groupby(["bank","head","reference","condition"]).delta_pp.agg(
        budgets="size",wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp="mean").reset_index()
    summary.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    report()
