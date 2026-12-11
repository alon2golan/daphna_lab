"""Compare ordinary and weighted NPC prototypes with each budget's complete measured panel."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
TRANS=ROOT.parent
STUDIES=TRANS.parent
KEY=["bank","draw","condition","budget","seed","annotation_sha256"]


def report():
    original=pd.read_csv(TRANS/"confirmation/paired.csv").assign(draw=0)
    original=original[original["sample"].eq("official_test") & original.reference.eq("best_across_acquisitions")]
    image=pd.read_csv(TRANS/"paired.csv").assign(draw=0)
    image=image[image.bank.eq("imagenet50") & image.candidate.eq("local") & image.reference.eq("best_available")].assign(candidate="npc_local")
    original=pd.concat([original,image])
    graph=pd.read_csv(STUDIES/"prototype_diffusion_control_20261211/paired.csv")
    graph=graph[graph.reference.eq("best_including_diffusion") & graph.bank.ne("stl10")].set_index(KEY)
    native=pd.read_csv(STUDIES/"prototype_maxherding_20261211/confirmation/availability.csv")
    native=native.set_index(KEY[:3])
    frames=[]
    def join(raw):
        data=raw.set_index(KEY)
        data=data.join(graph[["reference_accuracy","winning_reference"]],how="inner",rsuffix="_graph")
        use=data.reference_accuracy_graph.gt(data.reference_accuracy) | data.reference_accuracy.isna()
        data.loc[use,"reference_accuracy"]=data.loc[use,"reference_accuracy_graph"]
        data.loc[use,"winning_reference"]=data.loc[use,"winning_reference_graph"]
        data["delta_pp"]=(data.candidate_accuracy-data.reference_accuracy).round(6)
        data["reference"]="best_including_diffusion"
        data=data.reset_index()
        fresh=data.draw.ne(0)
        data["native_complete"]=True
        if fresh.any():
            flags=native.reset_index()
            flags["complete"]=flags.get("all_full_native_panel",flags.all_declared_native & (~flags.bank.eq("imagenet50") | flags.image_npc_complete))
            idx=pd.MultiIndex.from_frame(data.loc[fresh,KEY[:3]])
            data.loc[fresh,"native_complete"]=flags.set_index(KEY[:3]).complete.reindex(idx).to_numpy()
        frames.append(data[[*KEY,"candidate","reference","candidate_accuracy","winning_reference","reference_accuracy","delta_pp","native_complete"]])
    for _,group in original.groupby("candidate"):
        join(group)
    raw=pd.concat([pd.read_csv(p) for p in (STUDIES/"prototype_fresh_draws_20261211").glob("20*/*/accuracy.csv")])
    scores=raw.pivot(index=KEY,columns="acquisition",values=["local","simple","npc_linear"])
    ref=scores[["simple","npc_linear"]].copy();ref.columns=[m+"_"+r for r,m in ref.columns]
    for method in ("npc","weighted_npc","min_npc_weighted"):
        cand=scores["local"].min(axis=1,skipna=False) if method=="min_npc_weighted" else scores["local"][method]
        join(pd.DataFrame(dict(candidate_accuracy=cand,candidate=method if method=="min_npc_weighted" else method+"_local",
                               reference_accuracy=ref.max(axis=1),winning_reference=ref.idxmax(axis=1))).reset_index())
    extra=[]
    for p in (STUDIES/"prototype_fresh_imagenet_npc_20261211/exports").glob("20*/*.csv"):
        block=pd.read_csv(p)
        if "local" in block:extra.append(block)
    if extra:
        image=pd.concat(extra).pivot(index=KEY,columns="method",values=["local","mlp"])
        ctrl=image["mlp"]
        for m in ctrl:
            block=pd.DataFrame(dict(candidate_accuracy=image["local"][m],candidate=m.replace("_original","_local"),
                                    reference_accuracy=ctrl.max(axis=1),winning_reference=ctrl.idxmax(axis=1))).dropna()
            join(block.reset_index())
    result=pd.concat(frames,ignore_index=True).dropna(subset=["candidate_accuracy"])
    assert not result.duplicated(KEY+["candidate"]).any()
    result.to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    sums=result.groupby(["bank","draw","candidate","condition"]).agg(
        budgets=("budget","size"),wins=("delta_pp",lambda x:x.gt(0).sum()),mean_pp=("delta_pp","mean"),
        complete=("native_complete","all")).reset_index()
    sums.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    report()
