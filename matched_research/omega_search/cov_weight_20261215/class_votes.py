"""A replacement for the scalar discount using only the annotations already observed."""
import sys
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from immediate import HERE,FIXED,inputs,kernels,radii,build,mean_ball,RADII,weighted,sha
from direction import pilot
from grid_validation import validation
from direction_cpu import cases

RULES=['leading','lead','tail']
PARENTS=['unit','scalar']
VOLUME=['blend','cap']
ALL=PARENTS+RULES
STEPS=range(100,2001,100)
FOCUS=['byol','simclr','imagenet50']

def make_kernel(b,x,frozen,near,z):
    grid=list(radii(b))
    g=mean_ball(build(x,grid),[3,4,5],grid.index(RADII[b])+1,frozen)
    g.data/=3
    return next(kernels(g,near,z))[1]

def weights(top,next_best,total,rule):
    if rule=='leading':return 1/(1+top)
    if rule=='lead':return 1/(1+np.maximum(top-next_best,0))
    if rule=='tail':return (1+np.maximum(total-top,0))/(1+total)
    raise ValueError(rule)

class Votes:
    def __init__(self,ask,volume=None):
        self.ask=ask
        self.volume=volume
        self.counts=None
        self.seen=0
    def __call__(self,z,ids,rule):
        if self.counts is None:
            self.counts=np.zeros((z.shape[1],len(z)),dtype=np.float64)
        addition=ids[self.seen:]
        assert len(addition)>0
        labels=self.ask(addition)
        assert labels.shape==addition.shape and labels.min()>=0 and labels.max()<z.shape[1]
        # Add only new columns. The hidden annotations of all other images stay inaccessible.
        votes=(z[addition]@z.T)**2
        for c,row in zip(labels,votes):
            self.counts[c]+=row
        self.seen=len(ids)
        v=self.counts
        top=v.max(axis=0)
        if rule=='lead':
            total=np.zeros(len(z))
            runner=total.copy()
            best=total.copy()
            for row in v:
                np.maximum(runner,np.minimum(best,row),out=runner)
                np.maximum(best,row,out=best)
        else:
            runner=None
            total=v.sum(axis=0)
        if rule in VOLUME:
            if self.volume is None:
                from direction_density import normalizer
                self.volume=np.maximum(1,normalizer(z))
            if rule=='blend':return 1/(1+total-(total-top)/self.volume)
            return 1/(1+np.minimum(total,self.volume*top))
        return weights(top,runner,total,rule)

def order(k,z,first,observed,rule,limit=2000):
    return weighted(k,z,rule,first,limit=limit,weight_fn=Votes(lambda ids:observed[ids]))

def generate(b,phase='pilot',rules=RULES):
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    archive=np.load(HERE/f'mix_orders_{b}.npz')
    parent=archive['average3_directed']
    scalar=archive['average3_scalar']
    if phase=='pilot':np.testing.assert_array_equal(weighted(k,z,'scalar',parent[:100]),scalar)
    observed=cases(b) if phase in ('pilot','volume') else [c for c in y if c not in cases(b)]
    records=[]
    paths={}
    for c in observed:
        for m in [*PARENTS,*rules]:
            if m=='unit':ids=parent
            elif m=='scalar':ids=scalar
            else:ids=order(k,z,parent[:100],y[c],m)
            assert len(ids)==len(np.unique(ids))==2000 and 0<=ids.min() and ids.max()<len(x)
            np.testing.assert_array_equal(ids[:100],parent[:100])
            paths[c+'_'+m]=ids
            records.append(dict(bank=b,condition=c,method=m,seed=0,annotation_sha256=ann[c][1],order_digest=sha(ids)))
            print(b,c,m,len(np.setdiff1d(ids[:1400],scalar[:1400])),flush=True)
    pd.DataFrame(records).to_csv(HERE/f'cv_{phase}_manifest_{b}.csv',index=False)
    np.savez_compressed(HERE/f'cv_{phase}_{b}.npz',**paths)

def lock(phase='pilot'):
    pins=pd.concat([pd.read_csv(HERE/f'cv_{phase}_manifest_{b}.csv') for b in FIXED],ignore_index=True)
    n=9 if phase in ('pilot','volume') else 40
    assert not pins.duplicated(['bank','condition','method']).any()
    assert len(pins)==n*pins.method.nunique() and pins.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    for b in FIXED:
        bank=pins[pins.bank.eq(b)]
        orders=np.load(HERE/f'cv_{phase}_{b}.npz')
        for r in bank.itertuples():
            assert sha(orders[r.condition+'_'+r.method])==r.order_digest
    out=pins.to_csv(index=False).encode()
    path=HERE/f'cv_{phase}_lock.csv'
    if path.exists():assert path.read_bytes()==out
    else:path.write_bytes(out)
    print(phase,len(pins),hashlib.sha256(out).hexdigest())

def valid(b,phase="pilot"):
    x,_,_,eligible,y,_,_,_,z,ann=inputs(b)
    val,truth=validation(b,eligible)
    archive=np.load(HERE/f'cv_{phase}_{b}.npz')
    pins=pd.read_csv(HERE/f'cv_{phase}_lock.csv')
    out=[]
    for r in pins[pins.bank.eq(b)].itertuples():
        v=y[r.condition]
        ids=archive[r.condition+'_'+r.method]
        assert sha(ids)==r.order_digest and ann[r.condition][1]==r.annotation_sha256
        sim=val@x[ids[:1400]].T
        sums=np.zeros((z.shape[1],x.shape[1]),np.float32)
        for n in range(100,1401,100):
            new=ids[n-100:n]
            np.add.at(sums,v[new],x[new])
            means=pilot.unit(sums)
            pred=val@means.T
            pred[:,np.linalg.norm(means,axis=1)==0]=-np.inf
            owner=ids[sim[:,:n].argmax(1)]
            out.append(dict(bank=b,condition=r.condition,method=r.method,budget=n,
                            one_nn=100*(v[owner]==truth).mean(),prototype=100*(pred.argmax(1)==truth).mean()))
    return out

def report():
    data=pd.DataFrame([row for b in FIXED for row in valid(b)])
    assert len(data)==9*14*len(ALL)
    data.to_csv(HERE/'cv_validation.csv',index=False,float_format='%.7f')
    for metric in ['one_nn','prototype']:
        t=data[data.condition.eq('clean')].pivot(index=['bank','budget'],columns='method',values=metric)
        print(metric,t.sub(t.scalar,axis=0).groupby(level=0).mean().round(3).to_string())
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        elif b=='valid':report()
        else:generate(b)
