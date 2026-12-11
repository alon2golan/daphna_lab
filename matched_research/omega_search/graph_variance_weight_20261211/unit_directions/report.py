"""Pair portable observations on the exact budget, draw, annotations, metric and test set."""
import argparse
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
BANKS=("local_simclr","portable_stl")
CORE=["maxherding","uherding","probcover"]
KEY=["condition","draw","seed","budget","metric","annotation_sha256","test_count"]
ALIASES={"gv_maxherding":"spectral_max","gv_probcover":"spectral_pc","direct_vopt":"spectral_direct"}
FILES=("accuracy.csv","nearest.csv","native.csv","u_nearest.csv","u_native.csv")


def load(folder):
    files=[folder/k for k in FILES if (folder/k).exists()]
    data=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    data["method"]=data.method.replace(ALIASES)
    assert not data.duplicated(KEY+["method"]).any()
    return data


def report(bank,complete):
    folder=HERE/bank; ref=load(HERE.parent/bank);cand=load(folder)
    assert cand.method.isin(("spherical_max","spherical_pc")).all()
    assert cand.annotation_sha256.str.len().eq(64).all() and cand.seed.eq(0).all()
    full=pd.concat([ref,cand],ignore_index=True)
    assert not full.duplicated(KEY+['method']).any()
    cells=full.pivot(index=KEY,columns='method',values='accuracy')
    expected={"mlp":4,"one_nn":14}
    sets=18 if bank=="local_simclr" else 9
    if complete:
        for m in ("spherical_max","spherical_pc"):
            for h,n in expected.items():
                assert len(cand[(cand.method==m)&(cand.metric==h)])==n*sets
    portions=[]
    for method,parent,previous in (("spherical_max","maxherding","spectral_max"),("spherical_pc","probcover","spectral_pc")):
        for name,targets in [("matched_parent",[parent]),("old_graph_weight",[previous]),("direct_design",["spectral_direct"]),
                            ("core_max_u_pc",CORE),*[(m,[m]) for m in CORE]]:
            if any(m not in cells for m in [method,*targets]): continue
            measured=cells[[method,*targets]].dropna()
            best=measured[targets].max(axis=1)
            portion=pd.DataFrame(dict(candidate=method,reference=name,winning_reference=measured[targets].idxmax(axis=1),
                           candidate_accuracy=measured[method],reference_accuracy=best,
                           delta_pp=(measured[method]-best).round(6))).reset_index()
            portions.append(portion)
    pairs=pd.concat(portions,ignore_index=True)
    pairs.to_csv(folder/'paired.csv',index=False,float_format='%.6f')
    summary=pairs.groupby(['candidate','reference','condition','draw','metric']).delta_pp.agg(
        budgets='size',wins=lambda a:a.gt(0).sum(),ties=lambda a:a.eq(0).sum(),mean_pp='mean').reset_index()
    summary['complete']=summary.budgets.eq(summary.metric.map(expected))
    summary['native_pass']=summary.complete & summary.metric.eq('mlp') & summary.wins.ge(3) & summary.mean_pp.ge(.5-1e-9)
    summary.to_csv(folder/'summary.csv',index=False,float_format='%.6f')
    print(bank,len(cand),'candidate rows;',len(pairs),'matched comparisons;',summary.query("reference=='core_max_u_pc' and native_pass").shape[0],'verified native positive condition/draws')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true');a=p.parse_args()
    for b in BANKS:report(b,a.complete)
