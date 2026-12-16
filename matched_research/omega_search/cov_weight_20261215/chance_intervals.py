"""Recompute the reference winner in each stratified test-image resample."""
import numpy as np
import pandas as pd
from consensus_cpu import published
from direction_interval import original,ref_frame,correct
from cover_chance_score import HERE,inputs,orders,cases,KEY,BANKS,validation,comparisons


def intervals(choices,truth,count=2000):
    # First two rows are the candidate and its direct parent. The rest are controls.
    z=np.asarray(choices,dtype='f')
    _,steps,n=z.shape
    flat=np.ascontiguousarray(z.reshape(-1,n).T)
    original_best=z[2:].sum(2).argmax(0)
    rng=np.random.default_rng(161209)
    classes=[np.flatnonzero(truth==c) for c in np.unique(truth)]
    size=len(classes[0])
    assert all(len(g)==size for g in classes)
    index=np.asarray(classes)
    data=[]
    for _ in range(count//100):
        w=rng.multinomial(size,np.full(size,1/size),size=(100,len(index))).astype('f')
        mass=np.empty((100,n),'f')
        mass[:,index]=w
        total=(mass@flat).reshape(100,len(z),steps).astype('d')
        best=total[:,2:].max(axis=1)
        fixed=total[:,2+original_best,np.arange(steps)]
        data.append(np.column_stack([(total[:,0]-v).mean(axis=1)*100/n for v in
                                     (fixed,best,total[:,1])]))
    return np.percentile(np.vstack(data),[2.5,97.5],axis=0).T


def run(b,comparison=None):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    val,valid_truth=validation(b,eligible)
    if comparison is None:
        t=pd.read_csv(HERE/'cover_chance_trials.csv').query("kernel=='shared'")
        base=orders(b)
        methods=['poisson','positive']
        paths={m:base['shared_'+m] for m in methods}
    else:
        t,paths,methods=comparison
        assert len(methods)==2
    master=comparisons()
    ref=ref_frame(b).assign(bank=b)
    direct=pd.read_csv(HERE/'direction_raw.csv')
    anchor=pd.read_csv(HERE/'direction_anchor_raw.csv')
    rel=pd.read_csv(HERE/'consensus_trials.csv')
    rows=[]
    for c in cases(b):
        tests=[]
        validations=[]
        def add(ids,d,m):
            r=d[d.bank.eq(b)&d.method.eq(m)&d.condition.eq(c)&d.budget.le(1400)]
            assert len(r)==14 and r.annotation_sha256.eq(ann[c][1]).all()
            tests.append(correct(b,eligible,x,test,y[c],truth,ids,r.set_index('budget')))
            s=val@x[ids[:1400]].T
            acc=[np.mean(y[c][ids[s[:,:n].argmax(1)]]==valid_truth) for n in range(100,1401,100)]
            validations.append(acc)
        for m in methods:
            add(paths[c,m] if (c,m) in paths else paths[m],t,m)
        for m in ['maxherding','uherding','probcover']:
            add(original(b,c,m,eligible),ref,m)
        add(published(b,c,eligible,y[c]),rel,'published')
        add(np.load(HERE/f'direction_{b}.npz')['pc'],direct,'pc')
        if b=='imagenet50':
            add(np.load(HERE/f'direction_anchor_{b}.npz')['pc'],anchor,'pc')
        scores=np.array(tests).mean(axis=2)
        valid=np.array(validations)
        g=master[master.bank.eq(b)&master.condition.eq(c)&master.budget.le(1400)].sort_values('budget')
        best=scores[2:].max(axis=0)
        np.testing.assert_allclose(100*best,g.originals,atol=1e-6)
        ci=intervals(tests,truth)
        for i,r in enumerate(['originals','reselected',methods[1]]):
            refscore=scores[1] if i==2 else best
            vscore=valid[1] if i==2 else valid[2:].max(axis=0)
            rows.append(dict(bank=b,condition=c,reference=r,draws=2000,test=len(truth),validation=len(valid_truth),
                             wins=(scores[0]>refscore).sum(),gain=100*(scores[0]-refscore).mean(),lower=ci[i,0],upper=ci[i,1],
                             valid_wins=(valid[0]>vscore).sum(),valid_gain=100*(valid[0]-vscore).mean()))
        print(b,c,'verified',flush=True)
    return rows


if __name__=='__main__':
    table=pd.DataFrame([r for b in BANKS for r in run(b)])
    assert len(table)==15
    table.to_csv(HERE/'chance_intervals.csv',index=False,float_format='%.7f')
    print(table[table.condition.eq('clean')].round(3).to_string(index=False))
