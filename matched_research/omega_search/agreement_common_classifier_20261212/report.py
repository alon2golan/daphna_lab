"""Distinguish gains from acquisition under a fixed head from end-to-end system gains."""
from pathlib import Path
import sys

import pandas as pd

R=Path(__file__).resolve().parent
L=R.parent
sys.path.insert(0,str(L))
from paired_acquisition_scores import CORE,PAPERS,write

KEY=["bank","draw","condition","budget","seed","annotation_sha256"]
SIX=[*CORE,"released_uherding","pc_calibrated","typiclust"]
ARMS=("agreement_pc","agreement_max")


def native():
    original=pd.read_csv(L/"graph_variance_weight_20261211/accuracy.csv").assign(draw=0)
    case=L/"prototype_maxherding_20261211/confirmation"
    raw=[original,pd.read_csv(case/"native.csv"),pd.read_csv(case/"typiclust_native.csv"),
         pd.read_csv(L/"prototype_paper_controls_20261211/fresh_accuracy.csv")]
    for f in (L/"prototype_fresh_draws_20261211").glob("20*/*/accuracy.csv"):
        x=pd.read_csv(f)
        raw.append(x.rename(columns={"npc_linear":"mlp"}).assign(method=x.acquisition+"_original"))
    raw.extend(pd.read_csv(f) for f in (L/"prototype_fresh_imagenet_npc_20261211/exports").glob("*/*.csv"))
    all_native=pd.concat(raw,ignore_index=True)
    p=all_native[all_native.method.isin(PAPERS)].pivot(index=KEY,columns="method",values="mlp")
    return p[PAPERS]


def extra():
    metric_cols=["reference_accuracy","winning_reference"]
    diff=pd.read_csv(L/"prototype_diffusion_control_20261211/paired.csv")
    original=pd.read_csv(L/"prototype_asymmetric_20261211/overview.csv").assign(draw=0)
    both=pd.concat([diff[diff.reference.eq("best_including_diffusion")],
                    original[original.reference.eq("complete_external")]],ignore_index=True)
    graph=both.sort_values("reference_accuracy").drop_duplicates(KEY, keep="last").set_index(KEY)[metric_cols]
    cs=pd.read_csv(L/"prototype_prior_diffusion_20261212/original/paired.csv").assign(draw=0)
    cs=cs[cs.reference.eq("full_external") & cs.candidate.eq("global_prior")].set_index(KEY)[metric_cols]
    return graph,cs


def report():
    files=sorted(R.glob("*/*/*.csv"))
    if not files: return
    data=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert not data.duplicated(KEY+["method"]).any() and data.seed.eq(0).all()
    assert data.groupby(KEY).method.nunique().eq(8).all()
    baseline=pd.concat([pd.read_csv(f) for f in (L/"prototype_common_head_20261211").glob("*/accuracy.csv")],
                       ignore_index=True).assign(draw=0)
    replay=data.merge(baseline[KEY+["method","membership_key","accuracy"]],on=KEY+["method"],
                      suffixes=("","_archive"), validate="one_to_one")
    assert (replay.membership_key==replay.membership_key_archive).all()
    assert (replay.local-replay.accuracy).abs().lt(1e-5).all()
    papers=native()
    native_names={s:"native_"+s for s in PAPERS}
    graph,cs=extra()
    output=[]
    for head in ("local","global"):
        panel=data.pivot(index=KEY,columns="method",values=head)
        panel=panel.join(papers.rename(columns=native_names)).join(graph.reference_accuracy.rename("external_peak"))
        panel=panel.join(cs.reference_accuracy.rename("cs_panel"))
        for arm in ARMS:
            component={**{m:[m] for m in SIX},"best_three_shared":CORE,"best_six_shared":SIX,
                       "best_native_eight":list(native_names.values()),
                       "best_with_graph":[*SIX,*native_names.values(),"external_peak"],
                       "best_with_cs":[*SIX,*native_names.values(),"external_peak","cs_panel"]}
            for ref,methods in component.items():
                x=panel[[arm,*methods]].dropna()
                if not len(x): continue
                best=x[methods].max(axis=1)
                winner=x[methods].idxmax(axis=1)
                use=winner.eq("external_peak")
                winner.loc[use]=graph.winning_reference.reindex(winner.index[use])
                use=winner.eq("cs_panel")
                winner.loc[use]=cs.winning_reference.reindex(winner.index[use])
                output.append(pd.DataFrame(dict(candidate_accuracy=x[arm],reference_accuracy=best,
                    delta_pp=(x[arm]-best).round(6),winning_reference=winner)).reset_index().assign(
                    candidate=arm,reference=ref,metric=head))
    pairs=pd.concat(output,ignore_index=True)
    write(pairs, R/"paired.csv")
    summary=pairs.assign(regime=pairs.condition.str.replace(r"^(a?sym)\d+$",r"\1",regex=True)).groupby(
        ["bank","draw","regime","metric","candidate","reference"]).delta_pp.agg(
        cells="size",wins=lambda x:(x>0).sum(),mean_pp="mean").reset_index()
    write(summary,R/"summary.csv")
    print(len(data),"acquisition checkpoints,",len(replay),"original local-classifier checks, largest replay difference",
          round((replay.local-replay.accuracy).abs().max(),6))


if __name__=="__main__":
    report()
