"""Pair the 1NN result with the previously optimized clean 1NN control at .60 on BYOL."""
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

import pilot
from pilot import HERE,BASE,unit,digest,membership,order
from fresh_inputs import CACHE,DRAWS,locations
from unseen import annotated,digest_array,DRAWS as UNUSED


def run():
    bank='byol'
    x,near,_,eligible,labels,test,truth=pilot.validated(bank)
    x,test=unit(x),unit(test)
    graph=pilot.CACHE/'radius_screen_20261212/byol/pc_r060/graph.npz'
    assert digest(graph)=='3849fad68e9cd96323dcf6a87aed76df0d17450bd1536b45fbceaea5433f3e00'
    g=load_npz(graph).tocsr().astype(bool)
    g.sort_indices()
    with np.load(BASE/'radius_screen_20261212/byol/orders/pc_r060.npz') as z:
        fixed=z['local']
        np.testing.assert_array_equal(eligible[fixed],z['rows'])
    mask=np.zeros(len(x),bool)
    ids=pilot.pick(g,mask,np.ones(len(x),np.int64),2000)
    np.testing.assert_array_equal(ids[:1400],fixed)
    ref=pd.read_csv(BASE/'radius_screen_20261212/byol/accuracy.csv').query('radius==0.60')
    meta=pilot.metadata(bank)
    clean=np.load(pilot.local(meta['annotations']['clean'][0]))
    def cases():
        for c in labels:yield 0,c,labels[c],meta['annotations'][c][1]
        for d in DRAWS:
            for c in ('sym20','sym30','sym40','sym50'):
                f=CACHE/locations(d,bank,c)[0]
                yield d,c,np.load(f)[eligible],digest(f)
        for d in UNUSED:
            for c in labels:
                if c.startswith(('sym','asym')):
                    y=annotated(bank,clean,c,d)
                    yield d,c,y[eligible],digest_array(y)
    rows=[]
    orders={}
    for draw,c,y,sha in cases():
        arms={'control060':ids}
        modified=order('pc_every_decay',x,x,near,g,y,ids)
        np.testing.assert_array_equal(ids[:100],modified[:100])
        arms['discount060']=modified
        orders[f'{draw}/{c}']=modified.astype(np.int32)
        for name,h in arms.items():
            sim=test@x[h[:1400]].T
            for b in range(100,1401,100):
                key=membership(eligible[h[:b]],y[h[:b]])
                acc=100*np.mean(y[h[sim[:,:b].argmax(1)]]==truth)
                if not draw and name=='control060':
                    r=ref[(ref.budget==b)&(ref.condition==c)].iloc[0]
                    assert r.membership_key==key and r.annotation_sha256==sha
                    np.testing.assert_allclose(acc,r.one_nn,atol=.041)
                rows.append(dict(bank=bank,method=name,condition=c,draw=draw,annotation_sha256=sha,
                                 budget=b,membership_key=key,one_nn=acc))
        print(draw,c,flush=True)
    np.savez_compressed(HERE/'radius_orders.npz',**orders)
    pd.DataFrame(rows).to_csv(HERE/'radius_scores.csv',index=False,float_format='%.6f')


def compare():
    r=pd.read_csv(HERE/'radius_scores.csv')
    out=[]
    for f,draws in [('discount',DRAWS),('unseen',UNUSED)]:
        a=pd.read_csv(HERE/f'{f}_scores.csv',dtype={'draw':str})
        a=a.query('bank=="byol" and budget<=1400 and condition!="cifar100n"').copy()
        a['draw']=a.draw.astype(int)
        b=pd.concat([a,r[r.draw.isin(draws)]])
        assert b.groupby(['draw','condition']).annotation_sha256.nunique().eq(1).all()
        t=b.pivot(index=['condition','draw','budget'],columns='method',values='one_nn')
        assert t.notna().all().all()
        controls=['maxherding','probcover','control060']
        if f=='discount':controls+=['uherding','released_uherding']
        t['strongest']=t[controls].max(axis=1,skipna=False)
        for m in ['pc_every_decay','discount060']:
            if m not in t:continue
            for ref in ['control060','probcover','strongest']:
                gain=t[m].sub(t[ref]).groupby(level=[0,2]).mean().round(5)
                rows=gain.reset_index(name='gain')
                out.append(rows.assign(win=rows.gain.gt(0), tie=rows.gain.eq(0)).groupby('condition').agg(
                    wins=('win','sum'),ties=('tie','sum'),mean_pp=('gain','mean')).reset_index().assign(
                    method=m,reference=ref,study=f))
    table=pd.concat(out)
    table.to_csv(HERE/'radius_compare.csv',index=False,float_format='%.5f')
    print(table[table.reference.eq('strongest')].round(2).to_string(index=False))


if __name__=='__main__':
    run()
    compare()
