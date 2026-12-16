"""Does the scalar weight transfer to the original parents and the intermediate kernels?"""
import sys
import json
import numpy as np
import pandas as pd
from direction import HERE,inputs,pilot,lazy,weighted,transition,support,agree,integer,demand,evaluate
from direction_anchor import RADII
from transfer_cpu import orders
import max_weight

PAIR={'pc_scalar':'pc','agreement_scalar':'agreement','split_scalar':'split','mh_scalar':'mh'}
def gaussian(b,z):
    cache=max_weight.CACHE/b
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    parent=orders(b,'clean','maxherding')[:2000]
    z=z.astype(np.float64,copy=False)
    for rule in ('unit','scalar'):
        engine=max_weight.Continuation(cache)
        ids=np.load(cache/'first.npy')
        np.testing.assert_array_equal(ids,parent[:100])
        for _ in range(19):
            w=np.ones(len(z)) if rule=='unit' else np.rint(100000*demand(z,ids,rule))/100000
            batch,gains=engine.query(w,100)
            assert gains.min()>0
            ids=np.r_[ids,batch]
        if rule=='unit':np.testing.assert_array_equal(ids,parent)
        yield ('mh' if rule=='unit' else 'mh_scalar'),ids

def ball(g,near,z):
    yield 'pc',g.astype(np.int32)
    yield 'agreement',integer(agree(g,z))
    yield 'split',integer(g@transition(support(near,False)))

def run(b):
    x,test,truth,eligible,y,g,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g.sort_indices()
    base=np.load(HERE/f'scale_{b}.npz')[f'plain_{RADII[b]}']
    source=np.load(HERE/f"{'transfer' if b in ['barlow','moco'] else 'coherence'}_{b}.npz")
    paths={}
    for p,k in ball(g,near,z):
        k.sum_duplicates()
        a=lazy(k,np.array([],int),2000)
        if p=='pc':np.testing.assert_array_equal(a,base)
        if p=='split':np.testing.assert_array_equal(a,source['cold_spread'])
        paths[p]=a
        paths[p+'_scalar']=weighted(k,z,'scalar',a[:100])
        print(b,p,'verified',flush=True)
    if b in max_weight.HASHES:paths.update(gaussian(b,z))
    evaluate('direction_parts',b,paths,PAIR,x,test,truth,eligible,y,ann,radii=RADII)
    print(b,'checked',flush=True)

def report():
    from noise_report import controls,KEY
    ref=controls()
    basis=pd.read_csv(HERE/'direction_anchor_raw.csv')
    raw=[]
    for b,r in RADII.items():
        part=pd.read_csv(HERE/f'direction_parts_{b}.csv')
        paths=np.load(HERE/f'direction_parts_{b}.npz')
        arms=[k for k,v in PAIR.items() if v!='mh' or b in max_weight.HASHES]
        assert set(part.method)==set(arms)|{PAIR[k] for k in arms}
        assert len(part)==(180 if b=='imagenet50' else 200)*len(arms)*2
        assert part.seed.eq(0).all() and part.radius.eq(r/1000).all() and part.one_nn.between(0,100).all()
        assert part.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
        for m in arms:
            a,p=paths[m],paths[PAIR[m]]
            np.testing.assert_array_equal(a[:100],p[:100])
            assert len(a)==len(np.unique(a))==len(p)==len(np.unique(p))==2000
            for n,t in part[part.method.eq(m)].groupby('budget'):
                assert t.changed.eq(len(np.setdiff1d(a[:n],p[:n]))).all()
        raw.append(part)
    data=pd.concat(raw,ignore_index=True)
    assert len(data)==7040
    joined=data.merge(basis,on=KEY+['method','seed','membership_key','annotation_sha256'],validate='one_to_one')
    assert len(joined)==980
    np.testing.assert_allclose(joined.one_nn_x,joined.one_nn_y,atol=1e-6)
    q=ref.merge(data.pivot(index=KEY,columns='method',values='one_nn'),on=KEY,validate='one_to_one')
    np.testing.assert_allclose(q.split,q.cold_spread,atol=1e-6)
    ok=q.bank.isin(max_weight.HASHES)
    np.testing.assert_allclose(q.mh[ok],q.maxherding[ok],atol=1e-6)
    data.to_csv(HERE/'direction_parts_raw.csv',index=False,float_format='%.7f')
    for m,p in PAIR.items():
        x=q[(q.condition=='clean')&q.budget.le(1400)&q[m].notna()]
        for k in [p,'best3']:
            d=(x[m]-x[k]).round(6)
            print(m,k,int((d>0).sum()),len(d),round(d.mean(),3),d.groupby(x.bank).mean().round(2).to_dict())

if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='report':report()
        else:run(arg)
