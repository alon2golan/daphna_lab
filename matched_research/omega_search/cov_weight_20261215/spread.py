"""Mass redistribution on ProbCover balls. One order per geometric rule."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent

NAMES=('spread','direct','sqrt','equal','cap')
RADII={'byol':.60,'simclr':.65,'imagenet50':.85}
def kernels(g,h):
    p=h.T.tocsr().astype(np.float32)
    p.data/=np.repeat(np.asarray(p.sum(1)).ravel(),np.diff(p.indptr))
    w=np.asarray(p.sum(0)).ravel()
    assert w.min()>0
    k=(g @ p).tocsr()
    for name in NAMES:
        a=k+g if name=='direct' else k.copy()
        if name=='sqrt':a.data/=np.sqrt(w[a.indices])
        if name=='equal':a.data/=w[a.indices]
        if name=='cap':a.data=np.minimum(a.data,1.)
        a.data=np.rint(a.data*100000).astype(np.int32)
        yield name,a

def bank_graph(bank,g):
    from scipy.sparse import load_npz
    from pilot import digest, CACHE, R85
    if bank=='simclr':return g
    f=CACHE/f'radius_screen_20261212/{bank}/pc_r{round(100*RADII[bank]):03d}/graph.npz'
    assert digest(f)==(R85 if bank=='imagenet50' else
        '3849fad68e9cd96323dcf6a87aed76df0d17450bd1536b45fbceaea5433f3e00')
    return load_npz(f).tocsr().astype(bool)

def run(bank):
    import pilot, fraction
    from pilot import BASE,unit
    x,near,g,eligible,labels,test,truth=pilot.validated(bank)
    meta=pilot.metadata(bank)
    g=bank_graph(bank,g)
    g.sort_indices()
    assert (g!=g.T).nnz==0 and g.diagonal().all()
    parent=pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000)
    radius=RADII[bank]
    archived=BASE/'radius_screen_20261212'/bank
    pinned=np.load(archived/f'orders/pc_r{round(100*radius):03d}.npz')['local']
    np.testing.assert_array_equal(parent[:1400],pinned)
    baseline=pd.read_csv(archived/'accuracy.csv').query('radius==@radius')
    rows=[]
    orders={'plain':parent}
    h,_=fraction.support(g,near)
    for m,k in kernels(g,h):
        a=fraction.lazy(k,parent[:100],2000)
        assert len(np.unique(a))==2000
        np.testing.assert_array_equal(a[:100],parent[:100])
        if m=='spread' and bank!='byol':
            np.testing.assert_array_equal(a,np.load(HERE/bank/'orders/clean/pc_fraction_conserve.npz')['local'])
        orders[m]=a
        print(bank,m,'selected',flush=True)
    full=np.load(pilot.local(pilot.CASE[bank][1]),mmap_mode='r')
    val=np.setdiff1d(np.arange(len(full)),eligible)
    clean=np.load(pilot.local(Path(meta['annotations']['clean'][0])))
    query=unit(np.vstack([full[val],test]))
    ytrue=np.r_[clean[val],truth]
    x=unit(x)
    for name,hist in orders.items():
        sim=query @ x[hist].T
        closest={b:sim[:,:b].argmax(1) for b in range(100,2001,100)}
        for c,y in labels.items():
            result=pilot.evaluate(name,bank,c,meta,eligible,y,hist,parent,x,query,ytrue,len(val),closest)
            if name=='plain':
                r=baseline[baseline.condition==c].sort_values('budget')
                assert len(r)==14
                np.testing.assert_array_equal(result.membership_key[:14],r.membership_key)
                np.testing.assert_array_equal(result.annotation_sha256[:14],r.annotation_sha256)
                np.testing.assert_allclose(result.one_nn[:14],r.one_nn,atol=.041)
            rows.append(result.assign(radius=radius))
        print(bank,name,'verified',flush=True)
    np.savez_compressed(HERE/f'spread_{bank}.npz',**orders)
    pd.concat(rows).to_csv(HERE/f'spread_{bank}.csv',index=False,float_format='%.7f')

def collect():
    sys.path.insert(0,str(HERE.parents[2]))
    from vast_herding_dashboard_20261120 import covherding as cov
    out=[]
    for b in RADII:
        scores=pd.read_csv(HERE/f'spread_{b}.csv')
        ref=cov.encoder_results(b,.85 if b=='imagenet50' else .65)
        ref=ref[ref.method.isin(['probcover','maxherding','uherding','npc'])]
        pub=cov.released_scores(b).assign(method='published')
        combined=pd.concat([scores,ref,pub],ignore_index=True)
        assert combined.seed.eq(0).all() and combined.groupby('condition').annotation_sha256.nunique().eq(1).all()
        t=combined.pivot(index=['condition','budget'],columns='method',values='one_nn')
        assert t.loc[t.index.get_level_values('budget')<=1400].notna().all().all() and t.shape==(20*(9+(b!='imagenet50')),11)
        t['strongest']=t[['plain','probcover','maxherding','uherding','published']].max(axis=1,skipna=False)
        t['all']=t[['strongest','npc']].max(axis=1,skipna=False)
        if b!='byol':np.testing.assert_allclose(t.plain,t.probcover,atol=.041)
        dynamics=pd.read_csv(HERE/f'shortfall_{b}.csv')
        actual=pd.read_csv(HERE/f'nearest_{b}.csv')
        binary=actual[actual.method.eq('nearest_plain')]
        actual=actual[~actual.method.eq('nearest_plain')]
        checks=pd.concat([pd.read_csv(HERE/f'{name}_{b}.csv') for name in ('walk','remaining','spectral','coherence','popularity','reach_weight','competition')]+[dynamics,actual])
        keys=['bank','radius','condition','budget','seed','annotation_sha256']
        plain=scores[scores.method=='plain']
        verify=plain.merge(binary,on=keys+['membership_key'],validate='one_to_one')
        assert len(verify)==len(binary)==len(plain)
        np.testing.assert_allclose(verify.one_nn_x,verify.one_nn_y,atol=1e-5)
        for method in ('walk','rival','stop','remaining','binary','pc_attainable','pc_possible','mh_attainable','mh_possible',
                       'nearest_spread','nearest_equal','nearest_direct','graph_agreement','graph_no_self','graph_coverage','graph_inside',
                       'cold_source','cold_spread','cold_equal','source','target','nearest_source','nearest_target','coherent',
                       'pc_incoming_ball','pc_incoming_local','mh_incoming_ball','mh_incoming_local',
                       'shared_incoming_ball','shared_incoming_local',
                       'pc_reach_count','pc_reach_once','mh_reach_count','mh_reach_once',
                       'pc_compete_share','pc_compete_miss','pc_compete_hit',
                       'mh_compete_share','mh_compete_miss','mh_compete_hit'):
            candidate=checks[checks.method==method]
            joined=plain.merge(candidate,on=keys,validate='one_to_one')
            assert len(joined)==len(candidate)==(20*(1+(b!='imagenet50')) if method in ('walk','rival') else len(plain))
            first=joined[joined.budget==100]
            if method.startswith('mh_'):
                parent=ref[ref.method.eq('maxherding')&ref.budget.eq(100)]
                assert len(parent)==len(first)
                assert first.set_index('condition').membership_key_y.sort_index().equals(parent.set_index('condition').membership_key.sort_index())
            elif not method.startswith('cold_') and '_incoming_' not in method:
                assert first.membership_key_x.eq(first.membership_key_y).all()
            t[method]=candidate.set_index(['condition','budget']).one_nn
        out.append(t.reset_index().assign(bank=b,radius=RADII[b]))
    d=pd.concat(out)
    d.to_csv(HERE/'spread.csv',index=False,float_format='%.6f')
    x=d.query('condition=="clean" & budget<=1400')
    for ref in ['plain','strongest','all']:
        a=x[['spread','pc_attainable','pc_possible','mh_attainable','mh_possible']].sub(x[ref],axis=0).round(5)
        print(ref,pd.concat([a.gt(0).groupby(x.bank).sum(),a.groupby(x.bank).mean().round(2)]))
if __name__=='__main__':
    if sys.argv[1]=='report':collect()
    else:run(sys.argv[1])
