"""Re-evaluate the frozen seven ProbCover orders on each locked annotation draw."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import pilot
from unseen import annotated, digest_array
from controls.collect import LEAD, METHODS, KEY
from grid_validation import radii

HERE = pilot.HERE
BANKS = ['byol','simclr','imagenet50']
ORIGINAL = dict(byol=650,simclr=650,imagenet50=850)
FINE = dict(byol=600,simclr=650,imagenet50=825)
DRAWS = list(map(str,range(2026121511,2026121516)))
CASES = [kind+str(r) for kind in ['sym','asym'] for r in (20,30,40,50)]


def frozen(name):
    return pd.read_csv(HERE/(name+'.csv'),dtype={'draw':str})


def vectors(b,eligible,obs,locked):
    meta=pilot.metadata(b)['annotations']
    clean=np.load(pilot.local(Path(meta['clean'][0])))
    np.testing.assert_array_equal(clean[eligible],obs['clean'])
    if b!='imagenet50':
        assert 'cifar100n' in obs and len(clean)==50000
    for c in CASES:
        np.testing.assert_array_equal(annotated(b,clean,c,0)[eligible],obs[c])
    pairs={(d,c) for d in DRAWS for c in CASES}
    if b!='imagenet50':pairs.add(('fixed','cifar100n'))
    assert set(zip(locked.draw,locked.condition))==pairs
    for (d,c),part in locked.groupby(['draw','condition']):
        if d=='fixed':
            v=obs[c]
            sha=meta[c][1]
        else:
            v=annotated(b,clean,c,int(d))
            sha=digest_array(v)
            v=v[eligible]
        assert part.annotation_sha256.eq(sha).all() and part.seed.eq(0).all()
        yield d,c,sha,v


def run(b):
    x,_,_,eligible,obs,test,truth=pilot.validated(b)
    x,test=pilot.unit(x),pilot.unit(test)
    locked=frozen('locked_scores').query("bank==@b")
    draws=list(vectors(b,eligible,obs,locked))
    rows=[]
    with np.load(HERE/f'scale_{b}.npz') as paths:
        for r in radii(b):
            a=paths[f'plain_{r}']
            assert len(np.unique(a))==len(a)==2000 and a.min()>=0 and a.max()<len(x)
            sim=test@x[a].T
            for n in range(100,2001,100):
                sel=a[:n]
                nn=sel[sim[:,:n].argmax(axis=1)]
                for d,c,sha,v in draws:
                    rows.append(dict(bank=b,draw=d,condition=c,budget=n,radius=r,seed=0,
                                 annotation_sha256=sha,membership_key=pilot.membership(eligible[sel],v[sel]),
                                 one_nn=100*np.mean(v[nn]==truth)))
    result=pd.DataFrame(rows)
    refs={'probcover':ORIGINAL[b]}
    if b=='byol':refs['control060']=600
    for name,r in refs.items():
        t=result[result.radius.eq(r)].merge(locked[locked.method.eq(name)],
            on=KEY+['seed','membership_key','annotation_sha256'],validate='one_to_one')
        assert len(t)==20*len(draws)
        np.testing.assert_allclose(t.one_nn_x,t.one_nn_y,rtol=0,atol=1.e-6)
    print(b,len(draws),len(result),'verified')
    result.to_csv(HERE/f'radius_repeats_{b}.csv',index=False,float_format='%.7f')


def match(asym=False):
    scores=pd.concat([frozen('radius_repeats_'+b) for b in BANKS])
    assert len(scores)==122*20*7 and scores.seed.eq(0).all() and scores.one_nn.between(0,100).all()
    assert scores.groupby(KEY).radius.nunique().eq(7).all()
    locked=frozen('locked_scores')
    controls=frozen('locked_u_scores')
    if asym:
        extra=frozen('asym_u_scores')
        assert extra.condition.str.startswith('asym').all()
        controls=pd.concat([controls,extra])
    allrows=pd.concat([locked,controls])
    assert pd.concat([allrows,scores]).groupby(KEY[:3]).annotation_sha256.nunique().eq(1).all()
    data=allrows.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    data=data[data.budget.le(1400)].copy()
    assert len(data)==122*14 and not data[['maxherding','probcover',LEAD]].isna().any().any()
    full=~data.condition.str.startswith('asym')|asym
    assert data.loc[full,list(METHODS)].notna().all().all()
    assert data.loc[~full,list(METHODS)].isna().all().all()
    fixed=scores[scores.radius.eq(scores.bank.map(FINE))][KEY+['one_nn']].rename(columns={'one_nn':'fine'})
    data=data.merge(fixed,on=KEY,validate='one_to_one')
    wide=scores.pivot(index=KEY,columns='radius',values='one_nn')
    best=wide.max(axis=1).rename('best7').reset_index()
    data=data.merge(best,on=KEY,validate='one_to_one')
    assert len(data)==122*14
    data['n_u']=data[list(METHODS)].notna().sum(axis=1)
    data['original']=data[['probcover','maxherding',*METHODS]].max(axis=1)
    data['tuned']=data[['original','fine']].max(axis=1)
    data['adversarial']=data[['tuned','best7']].max(axis=1)
    return data


def report(data):
    rows=[]
    for (b,c),part in data.groupby(['bank','condition']):
        assert len(part)==(14 if c=='cifar100n' else 70)
        assert part.n_u.nunique()==1
        for ref in ['original','tuned','adversarial','fine','maxherding','probcover',*METHODS]:
            if part[ref].isna().all():continue
            d=part[LEAD]-part[ref]
            a=d.groupby(part.budget).mean().round(6)
            draws=d.groupby(part.draw).mean()
            rows.append(dict(bank=b,condition=c,reference=ref,n_u=part.n_u.iloc[0],
                         wins=(a>0).sum(),ties=(a==0).sum(),mean_pp=a.mean(),n_draws=len(draws),
                         positive_draws=(draws>0).sum(),min_draw=draws.min(),max_draw=draws.max()))
    frame=pd.DataFrame(rows)
    check=frame[frame.reference.eq('original')].merge(frozen('locked_u').query("reference=='with_published'"),
                        on=['bank','condition'],validate='one_to_one')
    assert len(check)==14
    for m in ['wins','ties','mean_pp']:
        np.testing.assert_allclose(check[m+'_x'],check[m+'_y'],atol=1.e-6,rtol=0)
    print(frame.query('reference=="tuned"').round(3).to_string(index=False))
    data.to_csv(HERE/'radius_repeats_paired.csv',index=False,float_format='%.7f')
    frame.to_csv(HERE/'radius_repeats_summary.csv',index=False,float_format='%.7f')


if __name__=='__main__':
    if sys.argv[1]=='report':report(match('--asym' in sys.argv))
    else:run(sys.argv[1])
