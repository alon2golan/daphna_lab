"""Additional original TypiClust trajectories and the 95%-purity ProbCover control."""
from pathlib import Path
import pandas as pd
import numpy as np
from direction import HERE,inputs,pilot
from noise_report import KEY,controls
from direction_cpu import STEPS

CACHE=Path('/private/tmp/cov-weight-paper-20261216')
PINS={('byol','pc_calibrated'):'4cebe1919ef172cff318a09d744f85ce5e8cc8f2e558e487cf01064c26413efc',
      ('simclr','typiclust'):'17e8b18d12111c55f287032f51efccfbc4fef4ba12c69115314c277fb79a6b5e',
      ('simclr','pc_calibrated'):'df17650ef7e891a033063427c38ea4dd1a31e5dd2ea8eea474f3d0a05a995a82',
      ('imagenet50','typiclust'):'1b1859f4c5557dbeb0bbcfc62866c9dfee97dd974048abf5ddd8f7055861e5bc',
      ('imagenet50','pc_calibrated'):'1bc04abcfe1d364e8f0920869d79d98710780749fbc7e3ec47365e9495ae554c'}
LABELS=['pc_calibrated','typiclust']
IDX=KEY+['method','seed','annotation_sha256','membership_key']

def calculate():
    byol=pd.read_csv(HERE.parent/'adaptive_coverage/partition/published_typiclust/one_nn.csv')
    byol=byol[byol.budget.isin(STEPS)].assign(bank='byol')
    raw=[byol[IDX+['one_nn']]]
    record={}
    for b in ('byol','simclr','imagenet50'):
        x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        if b=='byol':
            for c,v in y.items():
                part=byol[byol.condition.eq(c)]
                assert len(part)==14 and part.seed.eq(0).all() and part.annotation_sha256.eq(ann[c][1]).all()
        for m in LABELS:
            if (b,m) not in PINS:continue
            f=CACHE/b/'orders/clean'/f'{m}.npz'
            assert pilot.digest(f)==PINS[b,m]
            stored=np.load(f)
            ids=stored['local'][:1400]
            assert len(ids)==len(np.unique(ids))==1400 and ids.min()>=0 and ids.max()<len(x)
            np.testing.assert_array_equal(eligible[ids],stored['rows'][:1400])
            np.testing.assert_array_equal(y['clean'][ids],stored['known'][:1400])
            record[b+'_'+m]=ids
            similarity=test@x[ids].T
            rows=[]
            for n in STEPS:
                sel=ids[:n]
                pred=sel[similarity[:,:n].argmax(axis=1)]
                for c,v in y.items():
                    rows.append(dict(bank=b,method=m,condition=c,seed=0,budget=n,one_nn=100*np.mean(v[pred]==truth),
                                     membership_key=pilot.membership(eligible[sel],v[sel]),annotation_sha256=ann[c][1]))
            raw.append(pd.DataFrame(rows))
    t=pd.concat(raw,ignore_index=True)
    assert len(t)==812 and not t.duplicated(KEY+['method']).any() and t.one_nn.between(0,100).all()
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    paper=pd.read_csv(HERE.parent/'prototype_paper_controls_20261211/accuracy.csv')
    paper=paper[paper.method.isin(LABELS)]
    assert len(t.merge(paper,on=IDX,validate='one_to_one'))==len(paper)==476
    old=pd.read_csv(HERE.parent/'balanced_coverage_20261211/pilot_accuracy.csv')
    old=old[old.method.eq('pc_calibrated')&old.budget.isin(STEPS)]
    check=t.merge(old,on=IDX,validate='one_to_one')
    assert len(check)==len(old)
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-5)
    np.savez_compressed(HERE/'direction_paper_orders.npz',**record)
    t.to_csv(HERE/'direction_papers.csv',index=False,float_format='%.7f')
    f=pd.read_csv(HERE/'direction_anchor_raw.csv')
    w=t.pivot(index=KEY,columns='method',values='one_nn')
    q=controls().merge(w,on=KEY,validate='one_to_one').merge(
        f[f.method.eq('directed_scalar')][KEY+['one_nn']],on=KEY,validate='one_to_one')
    assert len(q)==406
    for b,d in q[q.condition.eq('clean')].groupby('bank'):
        print(b,len(d), {m:round(float((d.one_nn-d[m]).mean()),2) for m in LABELS})
        delta=(d.one_nn-d[[*LABELS,'combined']].max(axis=1,skipna=False)).round(6)
        print('vs. extended envelope',int((delta>0).sum()),round(delta.mean(),3))

if __name__=='__main__':calculate()
