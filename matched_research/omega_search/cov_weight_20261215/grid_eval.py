"""Evaluate fixed grids, exposing a separate sensitivity study from the original scorecard."""
import sys
import hashlib
import pandas as pd
import numpy as np
from grid_validation import HERE,BANKS,RULES,radii,RADII
from links import inputs
from transfer_table import EXTRA
from peer_grid import baseline
from pilot import membership

def choices():
    trials=pd.concat([pd.read_csv(HERE/f'scale_lock_{b}.csv') for b in BANKS])
    assert len(trials)==105 and trials.groupby(['bank','rule']).chosen.sum().eq(1).all()
    for (b,m),p in trials.groupby(['bank','rule']):
        assert sorted(p.radius)==list(radii(b))
        assert p[p.chosen].radius.item()==p[p.correct.eq(p.correct.max())].radius.min()
    return trials

def lock():
    t=choices().sort_values(['bank','rule','radius'])
    t.to_csv(HERE/'scale_validation.csv',float_format='%.8f',index=False)
    print(t[t.chosen].pivot(index='bank',columns='rule',values='radius').to_string())
    print(hashlib.sha256((HERE/'scale_validation.csv').read_bytes()).hexdigest())

def run(b):
    pins=pd.read_csv(HERE/'scale_validation.csv')
    pd.testing.assert_frame_equal(pins,choices().sort_values(['bank','rule','radius']).reset_index(drop=True))
    x,test,truth,e,y,g,old,near,z,annotations=inputs(b)
    s=np.load(HERE/f'scale_{b}.npz')
    ref=baseline().query('bank==@b').set_index(['condition','budget'])
    rows=[]
    for radius in radii(b):
        for m in RULES:
            ids=s[f'{m}_{radius}']
            assert len(np.unique(ids))==len(ids)==2000 and ids.max()<len(x) and ids.min()>=0
            sim=test @ x[ids].T
            for n in range(100,2001,100):
                selected=ids[:n]
                forecast=selected[sim[:,:n].argmax(1)]
                for c,observed in y.items():
                    score=100*np.mean(observed[forecast]==truth)
                    if radius==round(1000*RADII.get(b,.65)):
                        assert abs(ref.loc[(c,n),m]-score)<.00001
                    rows.append(dict(bank=b,method=m,condition=c,radius=radius,seed=0,budget=n,
                                    annotation_sha256=annotations[c][1],membership_key=membership(e[selected],observed[selected]),
                                    one_nn=score))
        print(b,radius,'evaluated',flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'scale_scores_{b}.csv',index=False,float_format='%.7f')

def report():
    df=pd.concat([pd.read_csv(HERE/f'scale_scores_{b}.csv') for b in BANKS])
    assert len(df)==980*21 and df.seed.eq(0).all() and df.one_nn.between(0,100).all()
    assert df.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    t=choices()
    picks=t[t.chosen].set_index(['bank','rule']).radius
    q=baseline()
    grids=[]
    stats=[]
    for b in BANKS:
        this=df[df.bank.eq(b)]
        src='transfer' if b in EXTRA else 'coherence'
        verified=pd.read_csv(HERE/f'{src}_{b}.csv')
        keys=['bank','condition','seed','annotation_sha256','budget']
        fixed=this[this.radius.eq(round(1000*RADII.get(b,.65))) & this.method.eq('cold_source')]
        replay=fixed.merge(verified[verified.method.eq('cold_source')],on=keys+['membership_key'],validate='one_to_one')
        assert len(replay)==len(fixed)==(180 if b=='imagenet50' else 200)
        t1=this.pivot(index=['condition','budget'],columns=['method','radius'],values='one_nn')
        controls=q[q.bank.eq(b)].set_index(['condition','budget'])
        pc=t1['plain',picks[b,'plain']]
        output=pd.DataFrame(dict(plain=pc))
        for m in RULES[1:]:
            r=picks[b,m]
            same=t1['plain',r]
            gain=t1[m,r]
            output[m]=gain
            output['matched_'+m]=same
            output['historical_'+m]=controls[m]
            refs={'paired':same,'tuned':pc,'original':controls[m]}
            for label in ('best3','all','combined'):
                refs[label]=pd.concat([controls[label],pc,same],axis=1).max(axis=1,skipna=False)
            for reference,base in refs.items():
                x=(gain-base).round(6)
                for c,v in x[x.index.get_level_values(1)<=1400].groupby(level=0):
                    assert len(v)==14 and not v.isna().any()
                    stats.append(dict(bank=b,condition=c,method=m,reference=reference,radius=r,
                                      wins=v.gt(0).sum(),ties=v.eq(0).sum(),mean_pp=v.mean()))
        grids.append(output.assign(bank=b).reset_index())
    combined=pd.concat(grids)
    assert len(combined)==980 and combined.notna().all().all()
    combined.to_csv(HERE/'scale_grid.csv',index=False,float_format='%.7f')
    summary=pd.DataFrame(stats)
    summary.to_csv(HERE/'scale_summary.csv',index=False,float_format='%.7f')
    clean=summary[summary.condition.eq('clean')].copy()
    clean['pair']=[f'{n}/{x:+.2f}' for n,x in zip(clean.wins,clean.mean_pp)]
    print(clean.pivot(index=['bank','method','radius'],columns='reference',values='pair').to_string())

if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='lock':lock()
        elif arg=='report':report()
        else:run(arg)
