"""Audit the pre-score lock and reconstruct each matched test prediction."""
import sys
import pandas as pd
import numpy as np
from pool_radius import RULES,NAMES,HERE,FIXED,inputs,pilot,sha
from noise_report import controls,KEY

def run(b,tag='pool_radius',names=NAMES,orders='pool_radius',score_file='pool_scores'):
    locks=pd.read_csv(HERE/f'{tag}_lock.csv')
    lock=locks[locks.bank.eq(b)].set_index(['geometry','method'])
    assert len(locks)==len(FIXED)*3*len(names) and len(lock)==3*len(names)
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    paths=np.load(HERE/f'{orders}_{b}.npz')
    scores=pd.read_csv(HERE/f'scale_scores_{b}.csv')
    rows=[]
    for geom in names:
        radius=lock.loc[(geom,'binary')].radius
        if pd.notna(radius):
            prev=scores[scores.radius.eq(round(1000*radius))].set_index(['method','condition','budget'])
        elif geom.startswith('average') or tag in {'discount','immediate','density'}:
            size=3 if not geom.startswith('average') else int(geom[-1])
            frozen=pd.read_csv(HERE/f'average_{b}.csv')
            prev=frozen[frozen.method.isin([f'ball{size}_plain',f'ball{size}_directed'])].copy()
            prev.method=prev.method.map({f'ball{size}_plain':'plain',f'ball{size}_directed':'cold_source'})
            prev=prev.set_index(['method','condition','budget'])
        for m in RULES:
            ids=paths[geom+'_'+m]
            assert sha(ids)==lock.loc[geom,m].digest
            assert len(ids)==len(np.unique(ids))==2000 and 0<=ids.min() and ids.max()<len(x)
            base=paths[geom+('_directed' if m=='scalar' else '_binary')]
            sim=test@x[ids].T
            for n in range(100,2001,100):
                selected=ids[:n]
                used=selected[sim[:,:n].argmax(axis=1)]
                change=len(np.setdiff1d(selected,base[:n]))
                for c,v in y.items():
                    key=pilot.membership(eligible[selected],v[selected])
                    score=100*np.mean(v[used]==truth)
                    if geom not in ('neighbors','volume') and m!='scalar':
                        ref=prev.loc['plain' if m=='binary' else 'cold_source',c,n]
                        assert key==ref.membership_key and ann[c][1]==ref.annotation_sha256
                        np.testing.assert_allclose(score,ref.one_nn,atol=1e-6)
                    rows.append(dict(bank=b,condition=c,budget=n,geometry=geom,method=m,seed=0,
                                     membership_key=key,annotation_sha256=ann[c][1],one_nn=score,changed=change))
    pd.DataFrame(rows).to_csv(HERE/f'{score_file}_{b}.csv',index=False,float_format='%.7f')
    print(b,'paired',len(rows),flush=True)

def summarize(tag,raw,geometries):
    refs=controls()
    extra=pd.read_csv(HERE/'direction_papers.csv').pivot(index=KEY,columns='method',values='one_nn')
    refs=refs.merge(extra,on=KEY,how='left',validate='one_to_one')
    refs['extended']=refs[['combined','typiclust','pc_calibrated']].max(axis=1)
    idx=KEY+['geometry','method']
    assert len(raw)==980*len(geometries)*3 and not raw.duplicated(idx).any()
    assert raw.seed.eq(0).all() and raw.one_nn.between(0,100).all()
    assert raw.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert raw.membership_key.str.fullmatch('[a-f0-9]{64}').all()
    assert set(raw.method)==set(RULES) and set(raw.geometry)==set(geometries)
    anchor=pd.read_csv(HERE/'direction_anchor_raw.csv').query('method=="directed"')
    pairs=raw.merge(anchor[KEY+['annotation_sha256','seed']],on=KEY+['annotation_sha256','seed'],validate='many_to_one')
    assert len(raw)==len(pairs)
    stats=[]
    for name,group in raw.groupby('geometry'):
        a=group.pivot(index=KEY,columns='method',values='one_nn')
        assert len(a)==980 and a.notna().all().all()
        agree=group[group.budget.eq(100)&group.method.isin(['directed','scalar'])]
        if tag in {'immediate','moved','density'}:
            assert agree.groupby(KEY).membership_key.nunique().eq(2).all()
        else:
            assert agree.groupby(KEY).membership_key.nunique().eq(1).all()
        t=refs.drop(columns=['binary']).merge(a,on=KEY,validate='one_to_one')
        assert len(t)==980
        t['matched3']=t[['binary','best3']].max(axis=1,skipna=False)
        t['strong']=t[['extended','binary']].max(axis=1,skipna=False)
        for (b,c),v in t.groupby(KEY[:2]):
            for top in [1400,2000]:
                d=v[v.budget.le(top)]
                assert len(d)==top//100
                for ref in ['binary','directed','maxherding','uherding','best3','matched3']+(['all','npc','strong'] if top==1400 else []):
                    change=(d.scalar-d[ref]).round(6)
                    assert change.notna().all()
                    stats.append(dict(bank=b,condition=c,geometry=name,end_budget=top,reference=ref,
                                 wins=change.gt(0).sum(),ties=change.eq(0).sum(),mean_pp=change.mean(),min_pp=change.min()))
    s=pd.DataFrame(stats)
    raw.to_csv(HERE/f'{tag}_raw.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/f'{tag}_summary.csv',index=False,float_format='%.7f')
    clean=s[(s.condition=='clean')&(s.end_budget==1400)].copy()
    clean['display']=[f'{i}/{j:+.2f}' for i,j in zip(clean.wins,clean.mean_pp)]
    print(clean[clean.reference.isin(['matched3','binary','directed','strong'])].pivot(
        index=['geometry','reference'],columns='bank',values='display').to_string())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':
            raw=pd.concat([pd.read_csv(HERE/f'pool_scores_{bank}.csv') for bank in FIXED],ignore_index=True)
            summarize('pool_radius',raw,NAMES)
        else:run(b)
