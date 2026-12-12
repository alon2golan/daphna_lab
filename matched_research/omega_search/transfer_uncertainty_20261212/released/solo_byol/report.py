"""Compare actual independent BYOL outcomes only to methods fitted on this same extraction."""
import hashlib,json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent;LIB=ROOT.parents[2]
KEY=['condition','draw','seed','budget','annotation_sha256','metric'];CHECK=[100,400,800,1400]
CORE=['maxherding','uherding','probcover'];PANEL=[*CORE,'paired_margin','pc_calibrated','typiclust','npc_original','weighted_npc_original']
REGIMES={'clean':['clean'],'symmetric':[f'sym{r}' for r in [20,30,40,50]],'asymmetric':[f'asym{r}' for r in [20,30,40,50]],'human':['cifar100n']}


def mem(ids,ys):
    hd=hashlib.sha256()
    for a in [ids,ys]:
        a=np.ascontiguousarray(a,dtype=np.int64);hd.update(str(a.shape).encode());hd.update(a.tobytes())
    return hd.hexdigest()


def main():
    measures=[];ipts=Path('/private/tmp/local-bank-recovery-20261212/byol');cold=np.load('/private/tmp/released-transfer-cpu-20261212/cold.npy');rowmap=np.load(ipts/'eligible_rows.npy')
    for f in sorted((ROOT/'metrics').glob('*/*/*.json')):
        x=json.loads(f.read_text());case,arm,b=f.parts[-3],f.parts[-2],int(f.stem)
        assert (x['condition'],x['method'],x['budget'],x['seed'],x['test_count'])==(case,arm,b,0,10000)
        with np.load(ROOT/'rounds'/case/arm/(f.stem+'.npz')) as h:
            ids,y=h['local'],h['known'];np.testing.assert_array_equal(ids[:100],cold);np.testing.assert_array_equal(h['rows'],rowmap[ids]);assert len(np.unique(ids))==b
            np.testing.assert_array_equal(y,np.load(ipts/f'observed_{case}_{x["draw"]}.npy',mmap_mode='r')[rowmap[ids]])
        assert x['membership_key']==mem(rowmap[ids],y)
        if b>100:
            meta=json.loads((ROOT/'rounds'/case/arm/(f.stem+'.json')).read_text());assert meta['full_eligible_posteriors']==45000 and meta['after']==b
        for metric in ('one_nn','mlp'):
            if metric in x:measures.append({k:v for k,v in x.items() if k not in ('one_nn','mlp')}|dict(metric=metric,accuracy=x[metric]))
    if not measures:return
    mine=pd.DataFrame(measures);mine.to_csv(ROOT/'accuracy.csv',index=False,float_format='%.6f')
    base=LIB/'local_bank_recovery_20261212/byol_references';files=list((base/'cells').glob('*.csv'))
    if (base/'accuracy.csv').exists():files.insert(0,base/'accuracy.csv')
    refs=pd.concat([pd.read_csv(p) for p in files],ignore_index=True);assert refs.bank.eq('byol').all() and refs.seed.eq(0).all() and refs.test_count.eq(10000).all()
    refs=refs.drop_duplicates(KEY+['method'],keep='last');cs=pd.concat([mine,refs],ignore_index=True).pivot(index=KEY,columns='method',values='accuracy');results=[]
    groups={m:[m] for m in ['paired_margin','point_conf','neighbor_conf',*CORE,'typiclust','pc_calibrated','npc_original','weighted_npc_original']}
    groups.update(best_three=CORE,best_six=[*CORE,'paired_margin','pc_calibrated','typiclust'],best_eight=PANEL)
    for label,rs in groups.items():
        if 'transfer_tv' not in cs or any(r not in cs for r in rs):continue
        t=cs[['transfer_tv',*rs]].dropna();ref=t[rs].max(axis=1)
        if len(t):results.append(pd.DataFrame(dict(candidate='transfer_tv',reference=label,accuracy=t.transfer_tv,reference_accuracy=ref,strongest=t[rs].idxmax(axis=1),delta_pp=(t.transfer_tv-ref).round(6))).reset_index())
    if not results:return
    paired=pd.concat(results);paired.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f');summary=[]
    for reg,conditions in REGIMES.items():
        for scope,bs in [('four',CHECK),('all',list(range(100,1401,100)))]:
            for (ref,metric),g in paired[paired.condition.isin(conditions)&paired.budget.isin(bs)].groupby(['reference','metric']):
                summary.append(dict(regime=reg,scope=scope,reference=ref,metric=metric,cells=len(g),expected=len(bs)*len(conditions),wins=int((g.delta_pp>0).sum()),ties=int((g.delta_pp==0).sum()),gain_pp=g.delta_pp.mean()))
    summ=pd.DataFrame(summary);summ.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    notes=['# Independent solo-learn CIFAR-100 BYOL','',
        f"Four independently acquired methods have {int(mine.metric.eq('mlp').sum())}/160 four-budget native MLP and {int(mine.metric.eq('one_nn').sum())}/560 raw 1NN outcomes on this feature extraction. Each candidate comparison in the table requires every budget and condition of its row. The strongest three methods are recomputed at each checkpoint from the separately measured MaxHerding, full-pool U-Herding and ProbCover. [Protocol](PROTOCOL.md) · [Local source replay](literal_replay.json) · [Full 35,000-candidate replay](full_cold_replay.json).",'',
        '| Native MLP, four budgets | vs released U margin | vs point confidence | vs neighbor confidence | vs strongest three | vs strongest eight |','|---|---:|---:|---:|---:|---:|']
    for regime in REGIMES:
        g=summ[(summ.regime==regime)&(summ.scope=='four')&(summ.metric=='mlp')]
        def detail(ref):
            f=g[g.reference==ref]
            if len(f)!=1 or int(f.iloc[0].cells)!=int(f.iloc[0].expected):return 'pending'
            v=f.iloc[0];return f"{int(v.wins)}/{int(v.cells)}, {v.gain_pp:+.2f} pp"
        notes.append('| '+' | '.join([regime,*(detail(k) for k in ['paired_margin','point_conf','neighbor_conf','best_three','best_eight'])])+' |')
    notes+=['','The full panel additionally requires original NPC and weighted NPC, released TypiClust and calibrated-radius ProbCover. [Per-cell differences](paired.csv) · [Measured candidate scores](accuracy.csv) · [Training-only mechanism check, separate from test outcomes](DIAGNOSTIC.md).']
    (ROOT/'RESULTS.md').write_text('\n'.join(notes)+'\n')
    print('Verified case-method cells:',mine.metric.value_counts().to_dict(),flush=True)

if __name__=='__main__':main()
