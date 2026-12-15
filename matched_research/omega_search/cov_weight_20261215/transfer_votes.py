"""Frozen transfer of the local vote methods to two other CIFAR-100 encoders."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from nearest import CACHE,build,greedy
import pilot, fraction
from bank import checked,local,metadata,P,HUMAN_SHA
from pilot import HERE,BASE,digest,membership
from spectral_basis import graph_basis
from coherence import versions

ROOT=CACHE/'transfer'
PINS={'barlow':('dbd9248206dc68127ec7eb0665fc6d1c4c7e7d5fd09f93d98be62154465f3846',
                '49652980b0960d5da52ff107dd58607c8735caa89c86831c12e14c23c6e7b621',
                '22a6e2b7e96facd512fdfc5e7d500593262341098a70cfb0961f41a4f5dccce2'),
      'moco':('77da9a219ef15bb11aba801bfed38a06971e83a204ca383bd07702216be9771b',
              '42ca2353b3203126eba93526ce2042df762eb73884e032a88731533957c84419',
              '9f4a4e85b1c7c44d997fb281f417dc09ba282b7236ad06ea3e88643aa88f0cd4')}
NAMES=['nearest_spread','cold_source','spread','cold_spread','source','nearest_source']
REFS=['probcover','maxherding','uherding','npc']

def load(bank):
    directory=ROOT/bank
    a,b,c=PINS[bank]
    full=checked(directory/'train.npy',a)
    test=checked(directory/'test.npy',b)
    labels=np.load(directory/'train_targets.npy',allow_pickle=False)
    truth=np.load(directory/'test_targets.npy',allow_pickle=False)
    meta=metadata('byol')
    official=local(P/'cifar100n_expansion_20261129/inputs')
    assert meta['annotations']['cifar100n'][1]==HUMAN_SHA
    obs={key:checked(local(Path(p)),h) for key,(p,h) in meta['annotations'].items()}
    assert labels.shape==obs['cifar100n'].shape==(50000,) and truth.shape==(10000,)
    assert len(full)==50000 and len(test)==10000 and full.shape[1]==test.shape[1]
    np.testing.assert_array_equal(labels,np.load(official/'clean.npy',allow_pickle=False))
    np.testing.assert_array_equal(labels,obs['clean'])
    canonical=checked(local(pilot.CASE['byol'][0]/'test_targets.npy'),meta['test_targets_sha256'])
    np.testing.assert_array_equal(truth,canonical)
    eligible=checked(local(Path(meta['source'])/'inputs/eligible.npy'),meta['eligible_sha256'])
    assert len(np.unique(eligible))==len(eligible)==45000
    assert digest(directory/'radius.npz')==c
    g=load_npz(directory/'radius.npz').tocsr().astype(bool)
    g.sort_indices()
    assert g.shape==(45000,45000) and g.diagonal().all() and (g!=g.T).nnz==0
    return pilot.unit(full[eligible]),pilot.unit(test),truth,eligible,{key:y[eligible] for key,y in obs.items()},g

def peers(x):
    n=len(x)
    answer=np.empty((n,13),np.int32)
    for start in range(0,n,256):
        sim=x[start:start+256]@x.T
        ii=np.arange(len(sim))
        sim[ii,ii+start]=-np.inf
        last=np.partition(sim,n-13,axis=1)[:,n-13]
        for j in range(len(sim)):
            above=np.flatnonzero(sim[j]>last[j])
            tied=np.flatnonzero(sim[j]==last[j])
            ids=np.r_[above,tied[:13-len(above)]]
            answer[start+j]=ids[np.lexsort((ids,-sim[j,ids]))]
    return answer

def references(bank):
    src=BASE/'adaptive_coverage/split_20261208/exports'/bank/'accuracy.csv'
    df=pd.read_csv(src)
    npc=pd.read_csv(BASE/'classifier_grid_20261212/npc/accuracy.csv')
    npc=npc[npc.bank.eq(bank)]
    assert len(npc)==200 and npc.method.eq('npc').all() and npc.fitted_count.between(1,npc.budget).all()
    d=pd.concat([df[df.method.isin(REFS[:3])],npc[df.columns]],ignore_index=True)
    meta=metadata('byol')
    assert len(d)==800 and d.seed.eq(0).all() and d.one_nn.notna().all()
    assert set(d.condition)==set(meta['annotations'])
    assert not d.duplicated(['method','condition','budget']).any()
    for c,part in d.groupby('condition'):
        assert part.annotation_sha256.eq(meta['annotations'][c][1]).all()
    return d

def run(bank):
    x,query,truth,eligible,obs,g=load(bank)
    meta=metadata('byol')
    controls=references(bank)
    pc=controls[controls.method=='probcover']
    ids=pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000)
    def evaluate(name,h):
        assert len(np.unique(h))==len(h)==2000
        assert np.all((h>=0)&(h<len(x)))
        sim=query@x[h].T
        rows=[]
        for b in range(100,2001,100):
            sel=h[:b]
            pos=sel[sim[:,:b].argmax(1)]
            for c,y in obs.items():
                rows.append(dict(method=name,bank=bank,condition=c,radius=.65,seed=0,budget=b,
                             annotation_sha256=meta['annotations'][c][1],membership_key=membership(eligible[sel],y[sel]),
                             changed=len(np.setdiff1d(sel,ids[:b])),one_nn=100*np.mean(y[pos]==truth)))
        return pd.DataFrame(rows)
    original=evaluate('probcover',ids)
    verified=original.merge(pc,on=['method','budget','seed','membership_key','annotation_sha256','condition'],validate='one_to_one')
    assert len(verified)==len(pc)==200
    print(bank,x.shape,'max replay delta',abs(verified.one_nn_x-verified.one_nn_y).max(),flush=True)
    np.testing.assert_allclose(verified.one_nn_x,verified.one_nn_y,atol=.00001)
    near=peers(x)
    print(bank,'13 neighbors verified',flush=True)
    z,vals,r=graph_basis(near,100)
    e=build(x,ids[:100])
    print(bank,'eligible edges',len(e[1]),flush=True)
    h,_=fraction.support(g,near)
    orders={'probcover':ids}
    for m,k in versions(g,h,z):
        if m not in ('spread','source'):continue
        orders[m]=fraction.lazy(k,ids[:100],2000)
        orders['cold_'+m]=fraction.lazy(k,np.array([],int),2000)
        orders['nearest_'+m]=greedy(k,e,ids[:100],2000)[0]
        print(bank,m,'done',flush=True)
        if m=='source':break
    assert set(orders)==set(NAMES+['probcover'])
    out=pd.concat([original]+[evaluate(m,orders[m]) for m in NAMES])
    assert out[(out.budget==100)&~out.method.str.startswith('cold_')].changed.eq(0).all()
    np.savez_compressed(HERE/f'transfer_{bank}.npz',**orders,values=vals,residual=r)
    out.to_csv(HERE/f'transfer_{bank}.csv',index=False,float_format='%.7f')
    t=pd.concat([out[out.method!='probcover'],controls])
    t=t[t.condition.eq('clean')&t.budget.le(1400)].pivot(index='budget',columns='method',values='one_nn')
    for ref in [REFS[:3],REFS]:
        diff=t[NAMES].sub(t[ref].max(axis=1,skipna=False),axis=0).round(6)
        print(bank,ref,pd.concat([diff.gt(0).sum(),diff.mean().round(2)],axis=1),flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)
