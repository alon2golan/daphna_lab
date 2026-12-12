"""Compare fresh draws only with native results measured on the identical observations."""
from pathlib import Path
import pandas as pd
from report import CORE, PAPERS, ROOT

KEY=['bank','draw','condition','budget','seed','annotation_sha256']
LIB=ROOT.parent
PREVIOUS=LIB/'prototype_maxherding_20261211/confirmation'


def report():
    files=sorted((ROOT/'confirmation').glob('20*/*/native/*.csv'))
    if not files:
        return
    candidate=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert set(candidate.method)=={'agreement_pc'} and set(candidate.bank)<={'byol','simclr'}
    assert candidate.seed.eq(0).all() and candidate.test_count.eq(10000).all()
    assert candidate.membership_key.str.fullmatch('[a-f0-9]{64}').all() and not candidate.duplicated(KEY).any()
    assert candidate.budget.isin([200,400,800,1400]).all() and candidate.condition.isin(['sym20','sym30','sym40','sym50']).all()
    fixed=pd.read_csv(PREVIOUS/'native.csv')
    typi=pd.read_csv(PREVIOUS/'typiclust_native.csv')
    paper=pd.read_csv(LIB/'prototype_paper_controls_20261211/fresh_accuracy.csv')
    npc_dir=LIB/'prototype_fresh_draws_20261211'
    npc=pd.concat(pd.read_csv(p) for p in sorted(npc_dir.glob('20*/*/accuracy.csv')))
    npc['method']=npc.acquisition+'_original'
    npc=npc.rename(columns={'npc_linear':'mlp','retained_1nn':'one_nn'})
    controls=pd.concat([fixed,typi,paper,npc],ignore_index=True)
    controls=controls[controls.method.isin(PAPERS)&controls.bank.isin(candidate.bank.unique())]
    assert not controls.duplicated(KEY+['method']).any()
    frames=[]
    for metric in ['mlp','one_nn']:
        mat=controls.pivot(index=KEY,columns='method',values=metric)
        obs=candidate.set_index(KEY)[metric]
        assert obs.index.isin(mat.index).all() and obs.between(0,100).all()
        mat=mat.reindex(obs.index)
        for ref,methods in {**{s:[s] for s in PAPERS},'best_three':CORE,'best_eight':PAPERS}.items():
            available=mat[methods].dropna()
            if available.empty:continue
            rows=available.max(axis=1).rename('reference_accuracy').to_frame()
            rows['candidate_accuracy']=obs.loc[rows.index]
            rows['winning_reference']=available.idxmax(axis=1)
            rows['delta_pp']=(rows.candidate_accuracy-rows.reference_accuracy).round(6)
            frames.append(rows.reset_index().assign(metric=metric,candidate='agreement_pc',reference=ref))
    paired=pd.concat(frames,ignore_index=True)
    def write(frame,name):
        path=ROOT/'confirmation'/name
        pending=path.with_suffix('.pending');frame.to_csv(pending,index=False,float_format='%.6f');pending.replace(path)
    write(paired,'paired.csv')
    summary=paired.groupby(['bank','draw','metric','reference','condition']).delta_pp.agg(
        cells='size',wins=lambda x:(x>0).sum(),mean_pp='mean').reset_index()
    write(summary,'summary.csv')
    print('Independent native confirmation',len(candidate),'/ 64; paired cells',len(paired))


if __name__=='__main__':
    report()
