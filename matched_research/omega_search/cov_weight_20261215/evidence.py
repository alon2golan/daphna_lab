"""Paired fixed-kernel exploration of top-two vote uncertainty."""
import sys
import hashlib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from class_votes import HERE,inputs,pilot,weighted,sha,cases,make_kernel,FIXED,FOCUS,STEPS,validation

RULES=['count','effective','feature','ridge']
PARENTS=['unit','scalar','leading','lead']
BANKS=FOCUS

def centered(x):
    x=np.asarray(x,dtype=np.float32)
    return np.ascontiguousarray(pilot.unit(x-x.mean(axis=0,dtype=np.float64).astype('f')))

def margin_weight(totals,squares=None):
    # Stable ID ties, with no assumption that the top two classes have positive votes.
    n=totals.shape[1]
    h=np.full(n,-np.inf)
    s=h.copy()
    ih=np.zeros(n,int)
    ib=ih.copy()
    for c,row in enumerate(totals):
        first=row>h
        second=row>s
        np.copyto(ib,c,where=second)
        np.copyto(ib,ih,where=first)
        np.copyto(ih,c,where=first)
        np.maximum(s,np.minimum(h,row),out=s)
        np.maximum(h,row,out=h)
    if squares is None:v=h+s
    else:
        col=np.arange(n)
        v=squares[ih,col]+squares[ib,col]
    assert np.all(v>=0)
    return np.divide(v,v+(h-s)**2,out=np.ones(n),where=v>0)

def projection(x,ids):
    r=x[ids].astype(np.float64)
    gram=r@r.T
    gram.flat[::len(ids)+1]+=1
    return cho_solve(cho_factor(gram,check_finite=False),r,check_finite=False).astype('f')

def signed(x,ids,labels,classes):
    w=projection(x,ids)
    weights=np.empty(len(x))
    grouped=[np.flatnonzero(labels==c) for c in range(classes)]
    for left in range(0,len(x),4096):
        sub=slice(left,left+4096)
        dot=(x[sub]@w.T).T
        votes=np.zeros((classes,dot.shape[1]),float)
        squares=np.zeros_like(votes)
        for c,loc in enumerate(grouped):
            if not len(loc):continue
            part=dot[loc]
            votes[c]=part.sum(axis=0,dtype=float)
            squares[c]=np.sum(np.square(part),axis=0,dtype=float)
        weights[sub]=margin_weight(votes,squares)
    return weights

class Evidence:
    def __init__(self,x,ask):
        self.x=x
        self.ask=ask
        self.ann=np.empty(0,int)
        self.totals=None
        self.square=None
    def __call__(self,z,ids,rule):
        assert rule in RULES
        new=ids[len(self.ann):]
        assert len(new)>0
        c=self.ask(new)
        classes=z.shape[1]
        assert c.shape==new.shape and c.min()>=0 and c.max()<classes
        self.ann=np.r_[self.ann,c]
        if rule=='ridge':return signed(self.x,ids,self.ann,classes)
        if self.totals is None:
            self.totals=np.zeros((classes,len(z)),float)
            if rule!='count':self.square=np.zeros_like(self.totals)
        if rule=='feature':t=np.square(np.maximum(0,self.x[new]@self.x.T).astype(float))
        else:t=(z[new]@z.T)**2
        for label,row in zip(c,t):
            self.totals[label]+=row
            if self.square is not None:self.square[label]+=row*row
        return margin_weight(self.totals,self.square)

def synthetic(phase):
    return phase in ('extra','noisy') or phase.startswith('syn_')

def select(b,phase='pilot',rules=RULES,factory=Evidence,prepare=None,invariant=False):
    x,_,_,_,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    xc=centered(x)
    if prepare is not None:factory=prepare(x,near)
    parent=np.load(HERE/f'cv_pilot_{b}.npz')
    if synthetic(phase):parent=np.load(HERE/f'cv_extra_{b}.npz')
    conditions=cases(b) if not synthetic(phase) else [c for c in y if c not in cases(b)]
    records=[]
    paths={}
    for condition in conditions:
        ref=parent[condition+'_scalar']
        for m in rules:
            if invariant:
                def no_labels(ix):raise ValueError("Label-free selection requested an annotation")
                if condition=='clean':
                    a=weighted(k,z,m,ref[:100],weight_fn=factory(xc,no_labels))
                else:
                    a=paths['clean_'+m]
            else:
                a=weighted(k,z,m,ref[:100],weight_fn=factory(xc,lambda ix:y[condition][ix]))
            assert len(a)==len(np.unique(a))==2000 and a.min()>=0 and a.max()<len(x)
            np.testing.assert_array_equal(a[:100],ref[:100])
            paths[condition+'_'+m]=a
            print(b,condition,m,len(np.setdiff1d(a[:1400],ref[:1400])),flush=True)
            records.append(dict(bank=b,condition=condition,method=m,order_digest=sha(a),
                                annotation_sha256=ann[condition][1],seed=0))
        np.savez_compressed(HERE/f'evidence_{phase}_{b}.npz',**paths)
    pd.DataFrame(records).to_csv(HERE/f'evidence_{phase}_manifest_{b}.csv',index=False)

def lock(phase='pilot',banks=BANKS,rules=RULES):
    pins=pd.concat([pd.read_csv(HERE/f'evidence_{phase}_manifest_{b}.csv') for b in banks],ignore_index=True)
    assert not pins.duplicated(['bank','condition','method']).any()
    assert set(pins.method)==set(rules) and pins.groupby(['bank','condition']).method.nunique().eq(len(rules)).all()
    expected=8*len(banks) if synthetic(phase) else sum(len(cases(b)) for b in banks)
    assert len(pins)==expected*len(rules)
    for b in banks:
        rec=pins[pins.bank.eq(b)]
        ids=np.load(HERE/f'evidence_{phase}_{b}.npz')
        for r in rec.itertuples():assert sha(ids[r.condition+'_'+r.method])==r.order_digest
    out=pins.to_csv(index=False).encode()
    dest=HERE/f'evidence_{phase}_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(pins),hashlib.sha256(out).hexdigest(),flush=True)
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:select(b)
