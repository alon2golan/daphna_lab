"""Replace support from spectral coordinates with support computed from the same ball graph."""
import sys
import numpy as np
import pandas as pd
from direction import HERE,inputs,integer,transition,support,weighted,evaluate,lazy
from direction_anchor import RADII
from noise_report import KEY,controls

RULES=['local_count','local_average','local_total']
def target(g,p):
    col=np.asarray(p.sum(axis=0)).ravel()
    assert col.min()>0
    def compute(_,ids,rule):
        n=np.bincount(g[ids].indices,minlength=g.shape[1])
        if rule=='local_count':return 1/(1+n)
        u=p.T@n
        if rule=='local_average':return 1/(1+u/col)
        assert rule=='local_total'
        return 1/(1+u)
    return compute

def run(b):
    x,test,truth,eligible,y,g,_,near,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    p=transition(support(near,False))
    k=integer(g@p)
    k.sum_duplicates()
    prior=np.load(HERE/f'direction_parts_{b}.npz')
    parent=prior['split']
    np.testing.assert_array_equal(lazy(k,np.array([],int),2000),parent)
    paths={'split':parent,'split_scalar':prior['split_scalar']}
    for m in RULES:
        paths[m]=weighted(k,None,m,parent[:100],weight_fn=target(g,p))
        print(b,m,'completed',flush=True)
    evaluate('direction_local',b,paths,{m:'split' for m in paths},x,test,truth,eligible,y,ann,radii=RADII)

def report():
    q=controls()
    ref=pd.read_csv(HERE/'direction_parts_raw.csv')
    all_rows=[]
    for b in RADII:
        d=pd.read_csv(HERE/f'direction_local_{b}.csv')
        assert len(d)==(900 if b=='imagenet50' else 1000)
        assert d.radius.eq(RADII[b]/1000).all() and d.seed.eq(0).all() and d.one_nn.between(0,100).all()
        assert d.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
        assert set(d.method)=={'split','split_scalar',*RULES}
        paths=np.load(HERE/f'direction_local_{b}.npz')
        for m in RULES:
            a=paths[m]
            assert len(a)==len(np.unique(a))==2000 and a.min()>=0 and a.max()<(57847 if b=='imagenet50' else 45000)
            np.testing.assert_array_equal(a[:100],paths['split'][:100])
        all_rows.append(d)
    raw=pd.concat(all_rows,ignore_index=True)
    test=raw.merge(ref,on=KEY+['method','membership_key','seed','annotation_sha256'],validate='one_to_one')
    assert len(test)==1960
    np.testing.assert_allclose(test.one_nn_x,test.one_nn_y,atol=1e-6)
    wide=raw.pivot(index=KEY,columns='method',values='one_nn')
    f=q.merge(wide,on=KEY,validate='one_to_one')
    assert len(f)==980 and wide.notna().all().all()
    raw.to_csv(HERE/'direction_local_raw.csv',index=False,float_format='%.7f')
    a=f[f.condition.eq('clean')&f.budget.le(1400)]
    for m in ['split','split_scalar',*RULES]:
        d=(a[m]-a.best3).round(6)
        print(m,int((d>0).sum()),round(d.mean(),2),d.groupby(a.bank).mean().round(2).to_dict())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b)
